from __future__ import annotations

import argparse
import copy
import functools
import gc
import json
import os
from pathlib import Path
import sys
import time
import types


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    parser.add_argument("--runtime-root", required=True)
    parser.add_argument("--output-fps", required=True, type=int)
    return parser.parse_args()


def _install_t4_runtime(runtime_root: Path):
    import torch

    sys.path.insert(0, str(runtime_root))
    wan_package = types.ModuleType("wan")
    wan_package.__path__ = [str(runtime_root / "wan")]
    wan_package.__package__ = "wan"
    sys.modules["wan"] = wan_package

    import wan.textimage2video as ti2v
    from wan.configs import WAN_CONFIGS
    from wan.distributed import fsdp
    from wan.modules.model import WanModel
    from wan.modules import t5 as wan_t5

    rank = int(os.environ.get("RANK", "0"))
    original_from_pretrained = WanModel.from_pretrained.__func__

    def load_model_fp16(model_class, pretrained_model_name_or_path, *args, **kwargs):
        kwargs.setdefault("torch_dtype", torch.float16)
        kwargs.setdefault("low_cpu_mem_usage", True)
        if rank != 0:
            model_config = model_class.load_config(
                pretrained_model_name_or_path
            )
            default_dtype = torch.get_default_dtype()
            try:
                torch.set_default_dtype(torch.float16)
                with torch.device("meta"):
                    return model_class.from_config(model_config)
            finally:
                torch.set_default_dtype(default_dtype)
        return original_from_pretrained(
            model_class, pretrained_model_name_or_path, *args, **kwargs
        )

    WanModel.from_pretrained = classmethod(load_model_fp16)

    def initialize_meta_module(module):
        tensors = list(module.parameters(recurse=False))
        tensors.extend(module.buffers(recurse=False))
        if any(tensor.is_meta for tensor in tensors):
            module.to_empty(
                device=torch.device("cuda", torch.cuda.current_device()),
                recurse=False,
            )

    def shard_model_fp16(
        model,
        device_id,
        param_dtype=torch.float16,
        reduce_dtype=torch.float32,
        buffer_dtype=torch.float32,
        process_group=None,
        sharding_strategy=fsdp.ShardingStrategy.FULL_SHARD,
        sync_module_states=True,
        use_lora=False,
        param_init_fn=None,
    ):
        return fsdp.FSDP(
            module=model,
            process_group=process_group,
            sharding_strategy=sharding_strategy,
            auto_wrap_policy=functools.partial(
                fsdp.lambda_auto_wrap_policy,
                lambda_fn=lambda module: module in model.blocks,
            ),
            mixed_precision=fsdp.MixedPrecision(
                param_dtype=param_dtype,
                reduce_dtype=reduce_dtype,
                buffer_dtype=buffer_dtype,
            ),
            device_id=device_id,
            sync_module_states=sync_module_states,
            use_orig_params=use_lora,
            param_init_fn=param_init_fn or initialize_meta_module,
        )

    ti2v.shard_model = shard_model_fp16

    def init_t5_fp16(
        encoder_model,
        text_len,
        dtype=torch.float16,
        device=torch.device("cpu"),
        checkpoint_path=None,
        tokenizer_path=None,
        shard_fn=None,
    ):
        if shard_fn is None:
            raise RuntimeError(
                "Wan2.2 T5 must be initialized with dual-GPU FSDP."
            )
        encoder_model.text_len = text_len
        encoder_model.dtype = dtype
        encoder_model.device = device
        encoder_model.checkpoint_path = checkpoint_path
        encoder_model.tokenizer_path = tokenizer_path
        model = wan_t5.umt5_xxl(
            encoder_only=True,
            return_tokenizer=False,
            dtype=dtype,
            device="meta",
        ).eval().requires_grad_(False)
        if rank == 0:
            print(
                "WAN22 rank 0: memory-mapped T5 checkpoint load begins.",
                flush=True,
            )
            state_dict = torch.load(
                checkpoint_path,
                map_location="cpu",
                mmap=True,
                weights_only=True,
            )
            for name, value in state_dict.items():
                if torch.is_floating_point(value) and value.dtype != dtype:
                    state_dict[name] = value.to(dtype=dtype)
            model.load_state_dict(state_dict, assign=True)
            del state_dict
            gc.collect()
            print(
                "WAN22 rank 0: T5 weights loaded as FP16; distributing "
                "shards.",
                flush=True,
            )
        else:
            print(
                "WAN22 rank 1: T5 initialized on meta; waiting for FP16 "
                "FSDP weights.",
                flush=True,
            )
        encoder_model.model = shard_fn(
            model,
            sync_module_states=True,
            param_init_fn=initialize_meta_module,
        )
        encoder_model.tokenizer = wan_t5.HuggingfaceTokenizer(
            name=tokenizer_path,
            seq_len=text_len,
            clean="whitespace",
        )

    ti2v.T5EncoderModel.__init__ = init_t5_fp16

    original_vae = ti2v.Wan2_2_VAE

    def load_vae_fp16(*args, **kwargs):
        kwargs["dtype"] = torch.float16
        vae = original_vae(*args, **kwargs)
        vae.model.to(dtype=torch.float16)
        return vae

    ti2v.Wan2_2_VAE = load_vae_fp16

    class T4WanTI2V(ti2v.WanTI2V):
        pass

    return torch, WAN_CONFIGS, T4WanTI2V


def main() -> None:
    args = _arguments()
    import torch
    import torch.distributed as dist

    if not torch.cuda.is_available():
        raise RuntimeError("Wan2.2 worker requires CUDA.")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")

    request = json.loads(Path(args.request).read_text(encoding="utf-8"))
    torch, wan_configs, wan_class = _install_t4_runtime(
        Path(args.runtime_root)
    )
    from PIL import Image
    from studio.videogen import VideoGenerator

    config = copy.deepcopy(wan_configs["ti2v-5B"])
    config.param_dtype = torch.float16
    config.t5_dtype = torch.float16
    try:
        generator = wan_class(
            config=config,
            checkpoint_dir=request["model_dir"],
            device_id=local_rank,
            rank=rank,
            t5_fsdp=True,
            dit_fsdp=True,
            use_sp=False,
            t5_cpu=False,
            init_on_cpu=False,
            convert_model_dtype=False,
        )
        width, height = (
            (704, 1280) if request["aspect"] == "9:16" else (1280, 704)
        )
        for scene in request["scenes"]:
            scene_started = time.perf_counter()
            torch.cuda.reset_peak_memory_stats(local_rank)
            with Image.open(scene["image"]) as image_source:
                image = image_source.convert("RGB")
            with torch.inference_mode():
                video = generator.generate(
                    input_prompt=scene["prompt"],
                    img=image,
                    size=(width, height),
                    max_area=width * height,
                    frame_num=request["frame_count"],
                    shift=5.0,
                    sample_solver="unipc",
                    sampling_steps=request["steps"],
                    guide_scale=5.0,
                    seed=scene["seed"],
                    offload_model=False,
                )

            torch.cuda.synchronize(local_rank)
            peak_gib = torch.cuda.max_memory_allocated(local_rank) / 1024**3
            print(
                f"WAN22 GPU DEBUG scene {scene['id']}: cuda:{local_rank} "
                f"peak allocated VRAM {peak_gib:.1f} GiB.",
                flush=True,
            )
            if rank == 0:
                video = video.detach().float().cpu().clamp(-1, 1)
                frames = [
                    Image.fromarray(
                        (((frame.permute(1, 2, 0) + 1) * 127.5)
                         .round()
                         .byte()
                         .contiguous()
                         .numpy())
                    )
                    for frame in video.permute(1, 0, 2, 3)
                ]
                VideoGenerator._save_video(
                    frames,
                    Path(scene["output"]),
                    fps=24,
                    output_fps=args.output_fps,
                )
                print(
                    f"CLIP SUMMARY scene {scene['id']}: Wan2.2 TI2V used "
                    f"the approved keyframe, generated "
                    f"{request['frame_count']} frames at 24 fps with "
                    f"{request['steps']} steps in "
                    f"{time.perf_counter() - scene_started:.1f}s.",
                    flush=True,
                )
            dist.barrier()
            del video
            if rank == 0:
                del frames
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        if "generator" in locals():
            del generator
        gc.collect()
        torch.cuda.empty_cache()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
