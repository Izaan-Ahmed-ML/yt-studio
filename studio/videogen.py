from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Callable

from .config import configure_model_cache


class WanVideoGenerator:
    model_id = "Wan-AI/Wan2.2-TI2V-5B"
    repository_url = "https://github.com/Wan-Video/Wan2.2.git"

    def __init__(self, config: Any):
        self.config = config
        self.cache_root = None
        self.repository_root = None
        self.checkpoint_dir = None
        self.worker_python = None
        self.worker_packages = None
        self.log_callback: Callable[[str], None] = print

    def load(self, log_callback: Callable[[str], None] = print) -> None:
        import torch

        self.log_callback = log_callback
        if not torch.cuda.is_available():
            raise RuntimeError("Wan video generation requires a CUDA GPU runtime.")
        if torch.cuda.device_count() < 2:
            raise RuntimeError(
                "Wan 2.2 5B Kaggle generation is configured for two visible GPUs."
            )

        self.cache_root = configure_model_cache()
        self.repository_root = self.cache_root.parent / "wan22-source"
        self.checkpoint_dir = self.cache_root.parent / "wan22-ti2v-5b"
        self.worker_python = Path(sys.executable)
        self.worker_packages = self.cache_root.parent / "wan22-python-packages"

        self.log_callback(
            f"GPU DEBUG: CUDA is available; {torch.cuda.device_count()} GPUs visible."
        )
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            self.log_callback(
                f"GPU DEBUG: cuda:{index} = {props.name}, "
                f"{props.total_memory / 1024**3:.1f} GiB total VRAM."
            )

        self.log_callback("Downloading/locating the official Wan 2.2 runtime...")
        self._ensure_runtime()
        self.log_callback("Preparing isolated Wan Python dependencies...")
        self._ensure_worker_packages()
        self.log_callback("Downloading/locating Wan 2.2 TI2V-5B weights...")
        self._ensure_model()

    def _ensure_runtime(self) -> None:
        script = self.repository_root / "generate.py"
        if script.exists():
            return

        if shutil.which("git") is None:
            raise RuntimeError("Git is required to download the Wan 2.2 runtime.")

        result = subprocess.run(
            [
                "git", "clone", "--depth", "1",
                self.repository_url, str(self.repository_root),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Could not download Wan 2.2 runtime (exit {result.returncode}):\n"
                f"{(result.stderr or result.stdout).strip()}"
            )

    def _ensure_worker_packages(self) -> None:
        if self.worker_python is None or self.worker_packages is None:
            raise RuntimeError("Wan worker paths were not initialized.")

        marker = self.worker_packages / ".yt-studio-wan-dependencies"
        if marker.exists():
            return

        self.worker_packages.mkdir(parents=True, exist_ok=True)
        packages = [
            "numpy>=1.23.5,<2",
            "diffusers>=0.31",
            "transformers>=4.49.0,<=4.51.3",
            "accelerate>=1.1.1",
            "safetensors",
            "easydict>=1.13",
            "opencv-python-headless<4.12",
            "imageio[ffmpeg]>=2.34",
            "ftfy>=6.2",
            "tqdm",
        ]
        result = subprocess.run(
            [
                str(self.worker_python), "-m", "pip", "install",
                "--disable-pip-version-check",
                "--upgrade",
                "--target", str(self.worker_packages),
                *packages,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Could not prepare Wan dependencies (exit {result.returncode}):\n"
                f"{(result.stderr or result.stdout).strip()}"
            )
        marker.write_text("Wan 2.2 worker dependencies installed\n", encoding="utf-8")

    def _ensure_model(self) -> None:
        from huggingface_hub import snapshot_download

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        available_gib = (
            shutil.disk_usage(self.checkpoint_dir).free / 1024**3
        )
        self.log_callback(
            "HF DEBUG: Xet transfers disabled; "
            f"{available_gib:.1f} GiB free for the Wan checkpoint download."
        )
        try:
            snapshot_download(
                repo_id=self.model_id,
                local_dir=str(self.checkpoint_dir),
                cache_dir=str(self.cache_root / "hub"),
            )
        except Exception as exc:
            raise RuntimeError(
                "Wan checkpoint download failed. Check Kaggle Internet access "
                "and available disk space, then retry; Hugging Face can resume "
                f"partial downloads. Original error: {exc}"
            ) from exc

    def _gpu_activity(self) -> str:
        query = [
            "nvidia-smi",
            "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ]
        result = subprocess.run(
            query,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if result.returncode != 0:
            return f"GPU DEBUG: nvidia-smi failed: {result.stderr.strip()}"
        return "GPU DEBUG (index, name, util %, memory used/total MiB): " + (
            result.stdout.strip().replace("\n", " | ")
        )

    def generate(
        self,
        scene: dict,
        keyframe: Path,
        log_callback: Callable[[str], None] | None = None,
    ) -> Path:
        if log_callback is not None:
            self.log_callback = log_callback
        if not keyframe.exists():
            raise FileNotFoundError(f"Scene keyframe not found: {keyframe}")
        if self.repository_root is None or self.checkpoint_dir is None:
            self.load(self.log_callback)
        if self.checkpoint_dir is None or self.repository_root is None:
            raise RuntimeError("Wan 2.2 runtime was not initialized.")
        if self.worker_python is None or not self.worker_python.exists():
            raise RuntimeError("Wan 2.2 worker Python environment was not initialized.")

        keyframe = keyframe.resolve()
        output = (
            self.config.project_root / "clips" / f"scene-{scene['id']:03d}.mp4"
        ).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)

        if self.config.aspect == "9:16":
            size = "704*1280"
        else:
            size = "1280*704"

        prompt = (
            f"{scene['prompt']}. Animate the scene continuously with natural "
            "subject and environmental movement, subtle cinematic camera motion, "
            "coherent action, and preserve the keyframe's subject and visual style. "
            "No cuts, text, or subtitles."
        )
        command = [
            str(self.worker_python), "-m", "torch.distributed.run",
            "--nproc_per_node=2",
            str(self.repository_root / "generate.py"),
            "--task", "ti2v-5B",
            "--size", size,
            "--ckpt_dir", str(self.checkpoint_dir),
            "--dit_fsdp",
            "--t5_fsdp",
            "--ulysses_size", "2",
            "--convert_model_dtype",
            "--image", str(keyframe),
            "--prompt", prompt,
            "--frame_num", str(self.config.video_frames),
            "--sample_steps", str(self.config.video_steps),
            "--sample_guide_scale", "5.0",
            "--base_seed", str(scene["seed"]),
            "--save_file", str(output),
        ]

        log_path = output.with_suffix(".log")
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = "0,1"
        if self.worker_packages is not None:
            existing_pythonpath = environment.get("PYTHONPATH")
            environment["PYTHONPATH"] = os.pathsep.join(
                path for path in (str(self.worker_packages), existing_pythonpath)
                if path
            )
        self.log_callback(self._gpu_activity())
        self.log_callback(
            f"Wan 2.2 5B I2V: generating {self.config.video_frames} frames "
            f"on cuda:0 and cuda:1. Worker log: {log_path}"
        )

        started = time.monotonic()
        with log_path.open("w", encoding="utf-8") as worker_log:
            process = subprocess.Popen(
                command,
                cwd=str(self.repository_root),
                env=environment,
                stdout=worker_log,
                stderr=subprocess.STDOUT,
            )
            while process.poll() is None:
                time.sleep(8)
                self.log_callback(self._gpu_activity())
            return_code = process.wait()

        elapsed = time.monotonic() - started
        self.log_callback(
            f"Wan worker exited with code {return_code} after {elapsed:.1f}s."
        )
        worker_output = log_path.read_text(encoding="utf-8", errors="replace")
        if return_code != 0:
            tail = "\n".join(worker_output.splitlines()[-40:])
            raise RuntimeError(
                f"Wan 2.2 worker failed with exit code {return_code}.\n"
                f"Full worker log: {log_path}\n{tail}"
            )
        if not output.exists():
            raise RuntimeError(
                f"Wan 2.2 exited successfully but did not create {output}.\n"
                f"Worker log: {log_path}\n"
                f"{worker_output[-4000:]}"
            )
        self.log_callback(self._gpu_activity())
        return output
