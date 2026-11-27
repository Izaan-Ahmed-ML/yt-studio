from __future__ import annotations

import gc
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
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
            raise RuntimeError("Video generation returned no frames.")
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
                    f"FFmpeg could not encode the video clip "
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
        generation_started = time.perf_counter()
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
        output_frame_count = math.ceil(
            frame_count * self.config.fps / self.config.video_fps
        )
        self.log_callback(
            f"CLIP SUMMARY scene {scene['id']}: SVD XT generated {frame_count} "
            f"frames at {self.config.video_fps} fps; encoded approximately "
            f"{output_frame_count} frames at {self.config.fps} fps "
            f"({output_frame_count / self.config.fps:.2f}s) in "
            f"{time.perf_counter() - generation_started:.1f}s."
        )
        self.log_callback(f"Saved SVD XT clip: {output}")
        return output

    def unload(self) -> None:
        pipeline = self.pipeline
        self.pipeline = None
        del pipeline
        release_gpu_memory()


class WanVideoGenerator:
    model_id = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
    max_frames = 81
    source_fps = 16

    def __init__(self, config: Any):
        self.config = config
        self.pipeline = None
        self.device_count = 0
        self.log_callback: Callable[[str], None] = print

    def _clear_cuda_memory(self) -> None:
        gc.collect()
        import torch

        if torch.cuda.is_available():
            for device_id in range(self.device_count):
                with torch.cuda.device(device_id):
                    torch.cuda.empty_cache()

    @classmethod
    def validate_frame_count(cls, frame_count: int) -> None:
        if (
            frame_count < 5
            or frame_count > cls.max_frames
            or (frame_count - 1) % 4 != 0
        ):
            raise ValueError(
                "Wan2.1 requires 5-81 frames in 4*k+1 format; "
                f"received {frame_count}."
            )

    def load(self, log_callback: Callable[[str], None] = print) -> None:
        import torch

        self.log_callback = log_callback
        if self.pipeline is not None:
            return
        if not torch.cuda.is_available():
            raise RuntimeError("Wan2.1 video generation requires a CUDA GPU runtime.")

        cache_root = configure_model_cache(log_callback)
        try:
            from diffusers import WanPipeline
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise RuntimeError(
                "Wan2.1 dependencies are missing. Run the notebook setup cell. "
                f"Original error: {exc}"
            ) from exc

        self.device_count = torch.cuda.device_count()
        if self.device_count < 1:
            raise RuntimeError("No CUDA devices are available for Wan2.1.")

        max_memory = {}
        for device_id in range(self.device_count):
            props = torch.cuda.get_device_properties(device_id)
            device_budget = max(8, int(props.total_memory / 1024**3) - 2)
            max_memory[device_id] = f"{device_budget}GiB"
            self.log_callback(
                f"GPU DEBUG: cuda:{device_id} = {props.name}, "
                f"{props.total_memory / 1024**3:.1f} GiB total VRAM."
            )

        free_gib = shutil.disk_usage(cache_root).free / 1024**3
        self.log_callback(
            f"MODEL DEBUG: Loading {self.model_id}; "
            f"{free_gib:.1f} GiB free in the model cache."
        )
        try:
            model_path = snapshot_download(
                repo_id=self.model_id,
                cache_dir=str(cache_root / "hub"),
                allow_patterns=[
                    "model_index.json",
                    "scheduler/**",
                    "text_encoder/**",
                    "tokenizer/**",
                    "transformer/**",
                    "vae/**",
                ],
            )
            self.pipeline = WanPipeline.from_pretrained(
                model_path,
                dtype=torch.float16,
                low_cpu_mem_usage=True,
                device_map="balanced",
                max_memory=max_memory,
            )
            self.pipeline.vae.enable_tiling()
            self.pipeline.vae.enable_slicing()
        except Exception as exc:
            self.pipeline = None
            self._clear_cuda_memory()
            raise RuntimeError(
                f"Could not load Wan2.1 from {self.model_id}. Check Kaggle "
                "Internet access, disk space, and GPU memory. "
                f"Original error: {exc}"
            ) from exc

        self.log_callback(
            "GPU DEBUG: Wan2.1 loaded in FP16 with balanced placement; "
            f"device map: {self.pipeline.hf_device_map}."
        )

    def generate(
        self,
        scene: dict,
        log_callback: Callable[[str], None] | None = None,
    ) -> Path:
        if log_callback is not None:
            self.log_callback = log_callback
        frame_count = int(self.config.video_frames)
        self.validate_frame_count(frame_count)

        import torch

        if self.pipeline is None:
            self.load(self.log_callback)
        if self.pipeline is None:
            raise RuntimeError("Wan2.1 pipeline was not initialized.")

        if self.config.aspect == "9:16":
            width, height = 480, 832
        else:
            width, height = 832, 480

        visual_prompt = str(scene.get("prompt", "")).strip()
        scene_text = str(scene.get("text", "")).strip()
        prompt_parts = []
        if visual_prompt:
            prompt_parts.append(visual_prompt)
        if scene_text:
            prompt_parts.append(f"Scene action: {scene_text}")
        prompt = ". ".join(part for part in prompt_parts if part.strip())
        if not prompt:
            raise ValueError(f"Scene {scene.get('id')} has no video prompt or text.")

        output = (
            self.config.project_root / "clips" / f"scene-{scene['id']:03d}.mp4"
        ).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)

        generation_started = time.perf_counter()
        for device_id in range(self.device_count):
            torch.cuda.reset_peak_memory_stats(device_id)
        self.log_callback(
            f"GPU DEBUG: Generating {frame_count} Wan2.1 frames "
            "with balanced GPU placement."
        )
        result = None
        frames = None
        try:
            with torch.inference_mode():
                result = self.pipeline(
                    prompt=prompt,
                    negative_prompt=(
                        "blurry, jittery, static, distorted, low quality, "
                        "subtitles, watermark, logo"
                    ),
                    width=width,
                    height=height,
                    num_frames=frame_count,
                    num_inference_steps=self.config.video_steps,
                    guidance_scale=5.0,
                    generator=torch.Generator(device="cpu").manual_seed(
                        int(scene["seed"])
                    ),
                    output_type="pil",
                )
            frames = result.frames[0]
            if not frames:
                raise RuntimeError("Wan2.1 returned no video frames.")
            VideoGenerator._save_video(
                frames,
                output,
                fps=self.source_fps,
                output_fps=self.config.fps,
            )
            return output
        finally:
            for device_id in range(self.device_count):
                torch.cuda.synchronize(device_id)
                self.log_callback(
                    f"GPU DEBUG: cuda:{device_id} peak allocated VRAM: "
                    f"{torch.cuda.max_memory_allocated(device_id) / 1024**3:.1f} GiB."
                )
            output_frame_count = math.ceil(
                frame_count * self.config.fps / self.source_fps
            )
            self.log_callback(
                f"CLIP SUMMARY scene {scene['id']}: Wan2.1 generated "
                f"{frame_count} frames at {self.source_fps} fps; encoded "
                f"approximately {output_frame_count} frames at "
                f"{self.config.fps} fps "
                f"({output_frame_count / self.config.fps:.2f}s) in "
                f"{time.perf_counter() - generation_started:.1f}s."
            )
            result = None
            frames = None
            self._clear_cuda_memory()

    def unload(self) -> None:
        pipeline = self.pipeline
        self.pipeline = None
        del pipeline
        self._clear_cuda_memory()
