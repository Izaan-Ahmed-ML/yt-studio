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
