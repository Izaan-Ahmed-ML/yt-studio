from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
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


class Wan22VideoGenerator:
    model_id = "Wan-AI/Wan2.2-TI2V-5B"
    runtime_url = "https://github.com/Wan-Video/Wan2.2.git"
    runtime_commit = "1ea34ff48f87168174e12956e200b1d908b1c5ff"
    max_frames = 121
    source_fps = 24
    minimum_model_cache_gib = 34
    draft_max_area = 832 * 480

    def __init__(self, config: Any):
        self.config = config
        self.model_path: Path | None = None
        self.runtime_path: Path | None = None
        self.log_callback: Callable[[str], None] = print

    @classmethod
    def validate_frame_count(cls, frame_count: int) -> None:
        if (
            frame_count < 5
            or frame_count > cls.max_frames
            or (frame_count - 1) % 4 != 0
        ):
            raise ValueError(
                "Wan2.2 TI2V requires 5-121 frames in 4*k+1 format; "
                f"received {frame_count}."
            )

    @staticmethod
    def _run_git(args: list[str], cwd: Path | None = None) -> None:
        result = subprocess.run(
            ["git", *args],
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()
            raise RuntimeError(
                f"Could not prepare the official Wan2.2 runtime "
                f"(git {args[0]}): {detail}"
            )

    def load(self, log_callback: Callable[[str], None] = print) -> None:
        import torch

        self.log_callback = log_callback
        if self.model_path is not None and self.runtime_path is not None:
            return
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Wan2.2 keyframe animation requires a CUDA GPU runtime."
            )
        if torch.cuda.device_count() < 2:
            raise RuntimeError(
                "Wan2.2 TI2V-5B requires two visible CUDA GPUs for its "
                "experimental dual-GPU FSDP runtime."
            )
        for device_id in range(2):
            props = torch.cuda.get_device_properties(device_id)
            self.log_callback(
                f"GPU DEBUG: Wan2.2 cuda:{device_id} = {props.name}, "
                f"{props.total_memory / 1024**3:.1f} GiB total VRAM."
            )

        cache_root = configure_model_cache(log_callback)
        runtime_path = (
            cache_root
            / "runtime"
            / f"wan22-{self.runtime_commit[:12]}"
        )
        model_cache = Path(
            os.environ.get(
                "STUDIO_WAN22_CACHE",
                str(cache_root / "wan22-ti2v-5b"),
            )
        ).expanduser()
        model_cache.mkdir(parents=True, exist_ok=True)
        free_gib = shutil.disk_usage(model_cache).free / 1024**3
        self.log_callback(
            f"MODEL DEBUG: {self.model_id} is approximately 34.2 GB; "
            f"{free_gib:.1f} GiB free in {model_cache}."
        )
        if free_gib < self.minimum_model_cache_gib:
            raise RuntimeError(
                f"Wan2.2 TI2V-5B needs about 34.2 GB for the selective "
                f"checkpoint download and at least "
                f"{self.minimum_model_cache_gib} GiB free; only "
                f"{free_gib:.1f} GiB is available at {model_cache}. "
                "Set STUDIO_HF_HOME or STUDIO_WAN22_CACHE to a larger "
                "temporary cloud-runtime disk."
            )

        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise RuntimeError(
                "huggingface_hub is required for Wan2.2. Run the notebook "
                f"setup cell and restart the runtime. Original error: {exc}"
            ) from exc

        try:
            runtime_path.parent.mkdir(parents=True, exist_ok=True)
            if not (runtime_path / ".git").is_dir():
                runtime_path.mkdir(parents=True, exist_ok=True)
                self._run_git(["init"], cwd=runtime_path)
                self._run_git(
                    ["remote", "add", "origin", self.runtime_url],
                    cwd=runtime_path,
                )
            self._run_git(
                ["fetch", "--depth", "1", "origin", self.runtime_commit],
                cwd=runtime_path,
            )
            self._run_git(["checkout", "--detach", "FETCH_HEAD"], cwd=runtime_path)
            model_path = snapshot_download(
                repo_id=self.model_id,
                cache_dir=str(model_cache / "hub"),
                allow_patterns=[
                    "config.json",
                    "configuration.json",
                    "diffusion_pytorch_model*.safetensors",
                    "diffusion_pytorch_model.safetensors.index.json",
                    "models_t5_umt5-xxl-enc-bf16.pth",
                    "Wan2.2_VAE.pth",
                    "google/**",
                ],
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not prepare Wan2.2 TI2V-5B from {self.model_id}. "
                "Check Internet access, cache space, and dependency setup. "
                f"Original error: {exc}"
            ) from exc

        self.runtime_path = runtime_path
        self.model_path = Path(model_path)
        self.log_callback(
            "MODEL DEBUG: Official Wan2.2 runtime is ready at "
            f"{self.runtime_path}; selected checkpoint files are cached at "
            f"{self.model_path}."
        )

    def generate_many(
        self,
        scenes: Sequence[dict],
        log_callback: Callable[[str], None] | None = None,
    ) -> list[Path]:
        if log_callback is not None:
            self.log_callback = log_callback
        if not scenes:
            return []
        self.validate_frame_count(int(self.config.video_frames))
        if self.model_path is None or self.runtime_path is None:
            self.load(self.log_callback)
        if self.model_path is None or self.runtime_path is None:
            raise RuntimeError("Wan2.2 TI2V runtime was not initialized.")

        project_root = Path(self.config.project_root)
        output_paths = []
        job_scenes = []
        for scene in scenes:
            scene_id = int(scene["id"])
            keyframe = (
                project_root / "images" / f"scene-{scene_id:03d}.png"
            ).resolve()
            if not keyframe.is_file():
                raise FileNotFoundError(
                    f"Wan2.2 keyframe missing for scene {scene_id}: {keyframe}"
                )
            output = (
                project_root / "clips" / f"scene-{scene_id:03d}.mp4"
            ).resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            visual_prompt = str(scene.get("prompt", "")).strip()
            scene_text = str(scene.get("text", "")).strip()
            prompt = ". ".join(
                part for part in (
                    visual_prompt,
                    f"Scene action: {scene_text}" if scene_text else "",
                ) if part
            )
            if not prompt:
                raise ValueError(
                    f"Scene {scene_id} has no visual prompt or narration text."
                )
            job_scenes.append({
                "id": scene_id,
                "seed": int(scene["seed"]),
                "prompt": prompt,
                "image": str(keyframe),
                "output": str(output),
            })
            output_paths.append(output)

        started = time.perf_counter()
        draft = getattr(self.config, "clip_quality", "standard") == "draft"
        request = {
            "model_dir": str(self.model_path),
            "aspect": self.config.aspect,
            "frame_count": int(self.config.video_frames),
            "steps": (
                max(4, min(8, int(self.config.video_steps) - 1))
                if draft else int(self.config.video_steps)
            ),
            "max_area": self.draft_max_area if draft else 1280 * 704,
            "shift": 3.0 if draft else 5.0,
            "scenes": job_scenes,
        }
        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "1")
        project_path = str(Path(__file__).resolve().parents[1])
        existing_pythonpath = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join(
            value for value in (
                project_path,
                existing_pythonpath,
            ) if value
        )

        try:
            for output in output_paths:
                output.unlink(missing_ok=True)
            with tempfile.TemporaryDirectory(
                prefix="yt-studio-wan22-"
            ) as temp_dir:
                temp_path = Path(temp_dir)
                request_path = temp_path / "request.json"
                embedding_dir = temp_path / "embeddings"
                request["embedding_dir"] = str(embedding_dir)
                request_path.write_text(
                    json.dumps(request), encoding="utf-8"
                )
                common_args = [
                    "--request", str(request_path),
                    "--runtime-root", str(self.runtime_path),
                ]
                encoder_command = [
                    sys.executable,
                    "-m",
                    "studio.wan22_encode",
                    *common_args,
                    "--embedding-dir",
                    str(embedding_dir),
                ]
                self.log_callback(
                    "MODEL DEBUG: Encoding Wan2.2 prompts on cuda:0 in a "
                    "separate process before video generation."
                )
                self._run_worker_command(
                    encoder_command, env, project_path, "text encoder"
                )

                dual_env = env.copy()
                dual_env["PYTORCH_CUDA_ALLOC_CONF"] = (
                    "expandable_segments:True"
                )
                dual_command = [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nnodes=1",
                    "--nproc_per_node=2",
                    "-m",
                    "studio.wan22_worker",
                    *common_args,
                    "--output-fps",
                    str(self.config.fps),
                ]
                try:
                    self._run_worker_command(
                        dual_command, dual_env, project_path, "Wan2.2"
                    )
                except RuntimeError as exc:
                    if not self._is_cuda_oom(str(exc)):
                        raise
                    self.log_callback(
                        "FALLBACK: Wan2.2 dual-GPU run hit CUDA OOM; "
                        "retrying once on cuda:0 with the README low-VRAM "
                        "flags (offload_model=True, "
                        "convert_model_dtype=True, t5_cpu=True)."
                    )
                    for output in output_paths:
                        output.unlink(missing_ok=True)
                    fallback_env = env.copy()
                    fallback_env["PYTORCH_CUDA_ALLOC_CONF"] = (
                        "expandable_segments:True"
                    )
                    fallback_env["CUDA_VISIBLE_DEVICES"] = "0"
                    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
                        fallback_env.pop(name, None)
                    fallback_command = [
                        sys.executable,
                        "-m",
                        "studio.wan22_worker",
                        *common_args,
                        "--output-fps",
                        str(self.config.fps),
                        "--single-gpu",
                    ]
                    self._run_worker_command(
                        fallback_command,
                        fallback_env,
                        project_path,
                        "Wan2.2 single-GPU fallback",
                    )

                missing = [
                    str(path) for path in output_paths if not path.is_file()
                ]
                if missing:
                    raise RuntimeError(
                        "Wan2.2 worker completed without writing clip(s): "
                        + ", ".join(missing)
                    )
        except OSError as exc:
            for output in output_paths:
                output.unlink(missing_ok=True)
            raise RuntimeError(
                "Could not launch the Wan2.2 prompt encoder or worker. "
                "Ensure the notebook is running in Kaggle or Colab with "
                f"PyTorch and CUDA support. Original error: {exc}"
            ) from exc
        except Exception:
            for output in output_paths:
                output.unlink(missing_ok=True)
            raise

        self.log_callback(
            f"CLIP SUMMARY: Wan2.2 generated {len(output_paths)} "
            f"keyframe-conditioned clip(s) in {time.perf_counter() - started:.1f}s."
        )
        return output_paths

    @staticmethod
    def _is_cuda_oom(output: str) -> bool:
        normalized = output.casefold()
        return "cuda oom" in normalized or "outofmemoryerror" in normalized or (
            "out of memory" in normalized and "cuda" in normalized
        )

    @staticmethod
    def _failure_summary(
        output: str,
        phase: str,
        returncode: int,
    ) -> str:
        if Wan22VideoGenerator._is_cuda_oom(output):
            gpu_match = re.search(
                r"(?:cuda:|local_rank\s*[:= ]\s*|rank\s*[:= ]?\s*)(\d+)",
                output,
                re.IGNORECASE,
            )
            gpu = gpu_match.group(1) if gpu_match else "0"
            if phase == "text encoder" or "t5.py" in output.casefold():
                return f"CUDA OOM on GPU{gpu} in text encoder"
            return f"CUDA OOM on GPU{gpu} in Wan2.2 generation"

        root_cause = output.split("Root Cause (first observed failure):")[-1]
        child_failure = re.search(
            r"rank\s*:\s*(\d+).*?exitcode\s*:\s*(-?\d+).*?"
            r"Signal\s+\d+\s+\((SIG[A-Z]+)\)",
            root_cause,
            re.IGNORECASE | re.DOTALL,
        )
        if child_failure:
            rank, child_exit, signal = child_failure.groups()
            return (
                f"Wan2.2 worker rank {rank} terminated with {signal} "
                f"(exit code {child_exit})"
            )
        return f"Wan2.2 {phase} failed (exit code {returncode})"

    @staticmethod
    def _failure_trace(output: str) -> str:
        lines = output.splitlines()
        child_error_index = next(
            (
                index for index, line in enumerate(lines)
                if "torch.distributed.elastic.multiprocessing.errors."
                "ChildFailedError" in line
            ),
            None,
        )
        if child_error_index is None:
            return "\n".join(lines[-30:])

        wrapper_index = next(
            (
                index for index in range(child_error_index - 1, -1, -1)
                if lines[index].strip() == "Traceback (most recent call last):"
            ),
            None,
        )
        if wrapper_index is None:
            return "\n".join(lines[-30:])

        root_index = next(
            (
                index for index, line in enumerate(lines)
                if "Root Cause (first observed failure):" in line
            ),
            None,
        )
        worker_lines = lines[max(0, wrapper_index - 20):wrapper_index]
        root_lines = lines[root_index:][-10:] if root_index is not None else []
        return "\n".join((worker_lines + root_lines)[-30:])

    def _run_worker_command(
        self,
        command: list[str],
        env: dict[str, str],
        project_path: str,
        phase: str,
    ) -> None:
        result = subprocess.run(
            command,
            cwd=project_path,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        output = result.stdout or ""
        if result.returncode != 0:
            trace = self._failure_trace(output)
            summary = self._failure_summary(
                output, phase, result.returncode
            )
            raise RuntimeError(
                f"{summary}\n{trace}".rstrip()
            )
        for line in output.splitlines():
            self.log_callback(line)

    def unload(self) -> None:
        gc.collect()
