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

    original_from_pretrained = WanModel.from_pretrained.__func__

    def load_model_fp16(model_class, pretrained_model_name_or_path, *args, **kwargs):
        kwargs.setdefault("torch_dtype", torch.float16)
        kwargs.setdefault("low_cpu_mem_usage", True)
        return original_from_pretrained(
            model_class, pretrained_model_name_or_path, *args, **kwargs
        )

    WanModel.from_pretrained = classmethod(load_model_fp16)
    ti2v.shard_model = functools.partial(
        fsdp.shard_model,
        param_dtype=torch.float16,
    )

    original_vae = ti2v.Wan2_2_VAE

    def load_vae_fp16(*args, **kwargs):
        kwargs["dtype"] = torch.float16
        vae = original_vae(*args, **kwargs)
        vae.model.to(dtype=torch.float16)
        return vae

    ti2v.Wan2_2_VAE = load_vae_fp16

    original_torch_load = torch.load

    def load_t5_checkpoint_mmap(file, *args, **kwargs):
        if Path(str(file)).name == "models_t5_umt5-xxl-enc-bf16.pth":
            kwargs.setdefault("mmap", True)
            kwargs.setdefault("weights_only", True)
            try:
                return original_torch_load(file, *args, **kwargs)
            except (RuntimeError, ValueError) as exc:
                print(
                    "NOTE: T5 checkpoint mmap is unavailable; loading "
                    f"normally. Original error: {exc}",
                    flush=True,
                )
                kwargs.pop("mmap", None)
                kwargs.pop("weights_only", None)
        return original_torch_load(file, *args, **kwargs)

    torch.load = load_t5_checkpoint_mmap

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
