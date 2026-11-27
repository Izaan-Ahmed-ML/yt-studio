from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Sequence

from .config import configure_model_cache
from .imagegen import release_gpu_memory


class VideoGenerator:
    model_id = "stabilityai/stable-video-diffusion-img2vid-xt"
    max_frames = 25

    def __init__(self, config: Any, device_id: int = 0):
        self.config = config
        self.device_id = device_id
        self.pipeline = None
        self.log_callback: Callable[[str], None] = print

    def load(self, log_callback: Callable[[str], None] = print) -> None:
        import torch

        self.log_callback = log_callback
        if self.pipeline is not None:
            return
        if not torch.cuda.is_available():
            raise RuntimeError("SVD XT video generation requires a CUDA GPU runtime.")

        cache_root = configure_model_cache()
        device = self.device_id
        if device < 0 or device >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index is unavailable: {device}")
        props = torch.cuda.get_device_properties(device)
        free_gib = shutil.disk_usage(cache_root).free / 1024**3
        self.log_callback(
            f"GPU DEBUG: CUDA is available; {torch.cuda.device_count()} GPUs visible."
        )
        self.log_callback(
            f"GPU DEBUG: cuda:{device} = {props.name}, "
            f"{props.total_memory / 1024**3:.1f} GiB total VRAM."
        )
        self.log_callback(
            f"MODEL DEBUG: Loading {self.model_id}; "
            f"{free_gib:.1f} GiB free in the model cache."
        )

        try:
            from diffusers import StableVideoDiffusionPipeline
        except ImportError as exc:
            raise RuntimeError(
                "Diffusers is missing Stable Video Diffusion support. "
                "Update the notebook dependencies and restart the runtime."
            ) from exc

        try:
            self.pipeline = StableVideoDiffusionPipeline.from_pretrained(
                self.model_id,
                torch_dtype=torch.float16,
                variant="fp16",
                cache_dir=str(cache_root / "hub"),
            )
            self.pipeline.enable_model_cpu_offload(gpu_id=device)
            try:
                self.pipeline.unet.enable_forward_chunking()
            except Exception as exc:
                self.log_callback(
                    "NOTE: Could not enable UNet forward chunking; "
                    f"continuing without it. Original error: {exc}"
                )
        except Exception as exc:
            raise RuntimeError(
                f"Could not load SVD XT from {self.model_id}. Check Kaggle "
                "Internet access and free disk space. Original error: "
                f"{exc}"
            ) from exc

        self.log_callback(
            "GPU DEBUG: SVD XT loaded with CPU offload; generation will use "
            f"cuda:{device}."
        )

    @staticmethod
    def _save_video(
        frames: Sequence[Any],
        output: Path,
        fps: int,
        output_fps: int | None = None,
    ) -> None:
        if not frames:
            raise RuntimeError("SVD XT returned no video frames.")
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("FFmpeg is required to encode the generated clip.")

        output_fps = output_fps or fps
        filters = []
        output_frame_count = len(frames)
        if output_fps > fps:
            filters = [
                "-vf",
                "tpad=stop_mode=clone:"
                f"stop_duration={2 / fps:.6f},"
                f"minterpolate=fps={output_fps}:mi_mode=mci",
            ]
            output_frame_count = math.ceil(
                len(frames) * output_fps / fps
            )

        with tempfile.TemporaryDirectory(
            prefix=f".{output.stem}-frames-",
            dir=str(output.parent),
        ) as frame_dir:
            for index, frame in enumerate(frames):
                frame.save(Path(frame_dir) / f"frame-{index:05d}.png")

            result = subprocess.run(
                [
                    "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel",
                    "error", "-framerate", str(fps), "-i",
                    str(Path(frame_dir) / "frame-%05d.png"),
                    *filters, "-frames:v", str(output_frame_count),
                    "-r", str(output_fps), "-c:v", "libx264",
                    "-preset", "veryfast", "-crf", "20", "-pix_fmt",
                    "yuv420p", "-movflags", "+faststart", str(output),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"FFmpeg could not encode the SVD XT clip "
                    f"(exit {result.returncode}):\n"
                    f"{(result.stderr or result.stdout).strip()}"
                )

    def generate(
        self,
        scene: dict,
        keyframe: Path,
        log_callback: Callable[[str], None] | None = None,
    ) -> Path:
        import torch
        from PIL import Image, ImageOps

        if log_callback is not None:
            self.log_callback = log_callback
        if not keyframe.exists():
            raise FileNotFoundError(f"Scene keyframe not found: {keyframe}")
        if self.pipeline is None:
            self.load(self.log_callback)
        if self.pipeline is None:
            raise RuntimeError("SVD XT pipeline was not initialized.")

        output = (
            self.config.project_root / "clips" / f"scene-{scene['id']:03d}.mp4"
        ).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)

        if self.config.aspect == "9:16":
            frame_size = (576, 1024)
        else:
            frame_size = (1024, 576)
        with Image.open(keyframe) as source:
            image = ImageOps.fit(
                source.convert("RGB"),
                frame_size,
                method=Image.Resampling.LANCZOS,
            )

        frame_count = min(int(self.config.video_frames), self.max_frames)
        device = self.device_id
        torch.cuda.reset_peak_memory_stats(device)
        self.log_callback(
            f"GPU DEBUG: Generating {frame_count} SVD XT frames on cuda:{device}."
        )
        result = self.pipeline(
            image=image,
            num_frames=frame_count,
            num_inference_steps=self.config.video_steps,
            decode_chunk_size=8,
            motion_bucket_id=127,
            noise_aug_strength=0.1,
            generator=torch.Generator(
                device=f"cuda:{device}"
            ).manual_seed(scene["seed"]),
        )
        torch.cuda.synchronize(device)
        self.log_callback(
            "GPU DEBUG: Peak allocated VRAM: "
            f"{torch.cuda.max_memory_allocated(device) / 1024**3:.1f} GiB."
        )
        frames = result.frames[0]
        self._save_video(
            frames,
            output,
            self.config.video_fps,
            output_fps=self.config.fps,
        )
        self.log_callback(f"Saved SVD XT clip: {output}")
        return output

    def unload(self) -> None:
        pipeline = self.pipeline
        self.pipeline = None
        del pipeline
        release_gpu_memory()
