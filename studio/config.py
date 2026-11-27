from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
from pathlib import PurePosixPath
from typing import BinaryIO
import zipfile


@dataclass
class StudioConfig:
    project_name: str = "my-first-video"
    look: str = "cinematic documentary"
    aspect: str = "16:9"
    image_model: str = "ssd-1b"
    width: int = 1280
    height: int = 720
    fps: int = 24
    seed: int = 42
    steps: int = 24
    guidance: float = 7.0
    video_frames: int = 25
    video_steps: int = 25
    video_fps: int = 7

    @property
    def project_root(self) -> Path:
        root = os.environ.get("STUDIO_PROJECT_ROOT", "./projects")
        return Path(root).expanduser() / self.project_name

    def apply_aspect(self) -> None:
        if self.aspect == "9:16":
            self.width, self.height = 720, 1280
        else:
            self.width, self.height = 1280, 720


def backup_project(
    project_root: Path,
    destination: Path | None = None,
) -> Path:
    project_root = project_root.expanduser().resolve()
    if not project_root.is_dir():
        raise FileNotFoundError(f"Project directory not found: {project_root}")
    if destination is None:
        if Path("/kaggle/working").is_dir():
            destination = Path("/kaggle/working") / f"{project_root.name}-backup.zip"
        else:
            destination = project_root.parent / f"{project_root.name}-backup.zip"
    destination = destination.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in project_root.rglob("*"):
            if path.is_file() and path.resolve() != destination:
                archive.write(path, path.relative_to(project_root))
    return destination


def restore_project(archive_source: Path | BinaryIO, project_root: Path) -> None:
    project_root = project_root.expanduser().resolve()
    project_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_source) as archive:
        members = archive.infolist()
        for member in members:
            member_path = PurePosixPath(member.filename)
            if (
                member_path.is_absolute()
                or ".." in member_path.parts
                or "\\" in member.filename
                or (member.external_attr >> 16) & 0o170000 == 0o120000
            ):
                raise ValueError(f"Unsafe path in project backup: {member.filename}")
            target = (project_root / Path(*member_path.parts)).resolve()
            if os.path.commonpath([str(project_root), str(target)]) != str(project_root):
                raise ValueError(f"Unsafe path in project backup: {member.filename}")
        archive.extractall(project_root)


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
