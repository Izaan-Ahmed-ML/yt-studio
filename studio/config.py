from dataclasses import dataclass
from pathlib import Path
import os


@dataclass
class StudioConfig:
    project_name: str = "my-first-video"
    look: str = "cinematic documentary"
    aspect: str = "16:9"
    image_model: str = "sdxl"
    width: int = 1280
    height: int = 720
    fps: int = 24
    seed: int = 42
    steps: int = 24
    guidance: float = 7.0
    video_frames: int = 33
    video_steps: int = 20
    video_fps: int = 16

    @property
    def project_root(self) -> Path:
        root = os.environ.get("STUDIO_PROJECT_ROOT", "./projects")
        return Path(root).expanduser() / self.project_name

    def apply_aspect(self) -> None:
        if self.aspect == "9:16":
            self.width, self.height = 720, 1280
        else:
            self.width, self.height = 1280, 720


def configure_model_cache() -> Path:
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    custom_root = os.environ.get("STUDIO_HF_HOME")
    if custom_root:
        cache_root = Path(custom_root).expanduser()
    elif Path("/kaggle/working").is_dir():
        cache_root = Path("/kaggle/working/.cache/huggingface")
    elif Path("/content").is_dir():
        cache_root = Path("/content/.cache/huggingface")
    else:
        cache_root = Path.home() / ".cache" / "huggingface"

    cache_root.mkdir(parents=True, exist_ok=True)
    hub_cache = cache_root / "hub"
    hub_cache.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(cache_root)
    os.environ["HF_HUB_CACHE"] = str(hub_cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_cache)
    os.environ["TRANSFORMERS_CACHE"] = str(hub_cache)
    return cache_root
