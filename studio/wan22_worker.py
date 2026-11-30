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
    parser.add_argument("--single-gpu", action="store_true")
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

    class CachedTextEncoder:
        def __init__(self, *args, **kwargs):
            self.embedding_dir = None
            self.scene_id = None
            self.cached = None

        def set_scene(self, scene_id, embedding_dir):
            self.scene_id = scene_id
            embedding_path = Path(embedding_dir) / f"scene-{scene_id}.pt"
            if not embedding_path.is_file():
                raise FileNotFoundError(
                    f"Cached prompt embeddings missing for scene {scene_id}: "
                    f"{embedding_path}"
                )
            self.cached = torch.load(
                embedding_path,
                map_location="cpu",
                weights_only=True,
            )

        def __call__(self, prompts, device):
            if self.cached is None:
                raise RuntimeError(
                    "Cached prompt embeddings were not loaded for the scene."
                )
            results = []
            for prompt in prompts:
                if prompt == self.cached["prompt"]:
                    value = self.cached["context"]
                elif prompt == self.cached["negative_prompt"]:
                    value = self.cached["context_null"]
                else:
                    raise KeyError(
                        f"No cached Wan2.2 embedding for prompt in scene "
                        f"{self.scene_id}: {prompt!r}"
                    )
                results.append(value.to(device))
            return results

    ti2v.T5EncoderModel = CachedTextEncoder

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
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    torch.cuda.set_device(local_rank)
    if not args.single_gpu:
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
            t5_fsdp=False,
            dit_fsdp=not args.single_gpu,
            use_sp=False,
            t5_cpu=True,
            init_on_cpu=args.single_gpu,
            convert_model_dtype=args.single_gpu,
        )
        width, height = (
            (704, 1280) if request["aspect"] == "9:16" else (1280, 704)
        )
        for scene_index, scene in enumerate(request["scenes"]):
            scene_started = time.perf_counter()
            generator.text_encoder.set_scene(
                scene["id"], request["embedding_dir"]
            )
            torch.cuda.reset_peak_memory_stats(local_rank)
            with Image.open(scene["image"]) as image_source:
                image = image_source.convert("RGB")
            with torch.inference_mode():
                video = generator.generate(
                    input_prompt=scene["prompt"],
                    img=image,
                    size=(width, height),
                    max_area=request["max_area"],
                    frame_num=request["frame_count"],
                    shift=request["shift"],
                    sample_solver="unipc",
                    sampling_steps=request["steps"],
                    guide_scale=5.0,
                    seed=scene["seed"],
                    offload_model=args.single_gpu,
                )

            torch.cuda.synchronize(local_rank)
            if scene_index == 0:
                peak_gib = (
                    torch.cuda.max_memory_allocated(local_rank) / 1024**3
                )
                print(
                    f"WAN22 GPU DEBUG after first scene: cuda:{local_rank} "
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
            if dist.is_initialized():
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
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
