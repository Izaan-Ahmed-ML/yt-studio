from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
from pathlib import PurePosixPath
import shutil
from typing import BinaryIO, Callable
import warnings
import zipfile


GEMINI_MODEL = "gemini-3.5-flash-lite"
SCENE_MODE_STILL = "still"
SCENE_MODE_IMAGE_TO_VIDEO = "image_to_video"
SCENE_MODE_TEXT_TO_VIDEO = "text_to_video"
SCENE_MODE_WAN_IMAGE_TO_VIDEO = "wan_image_to_video"


@dataclass
class StudioConfig:
    project_name: str = "my-first-video"
    look: str = "cinematic documentary"
    aspect: str = "16:9"
    image_model: str = "ssd-1b"
    video_title: str = ""
    width: int = 1280
    height: int = 720
    fps: int = 24
    seed: int = 42
    steps: int = 24
    guidance: float = 7.0
    video_frames: int = 25
    video_steps: int = 20
    clip_quality: str = "standard"
    video_fps: int = 7
    target_lufs: float = -14.0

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


def configure_model_cache(
    log_callback: Callable[[str], None] | None = None,
) -> Path:
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    custom_root = os.environ.get("STUDIO_HF_HOME")
    cache_warning = None
    if custom_root:
        cache_root = Path(custom_root).expanduser()
    elif Path("/kaggle/working").is_dir():
        kaggle_cache = Path("/kaggle/working/.cache/huggingface")
        tmp_path = Path("/tmp")
        tmp_free = shutil.disk_usage(tmp_path).free
        if tmp_free > 25 * 1024**3:
            cache_root = tmp_path / "hf-cache"
        else:
            cache_root = kaggle_cache
            cache_warning = (
                f"Kaggle /tmp has only {tmp_free / 1024**3:.1f} GiB free; "
                f"using {cache_root} instead of /tmp/hf-cache."
            )
    elif Path("/content").is_dir():
        cache_root = Path("/content/.cache/huggingface")
    else:
        cache_root = Path.home() / ".cache" / "huggingface"

    cache_root.mkdir(parents=True, exist_ok=True)
    hub_cache = cache_root / "hub"
    hub_cache.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(cache_root).free / 1024**3

    os.environ["HF_HOME"] = str(cache_root)
    os.environ["HF_HUB_CACHE"] = str(hub_cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_cache)
    os.environ.pop("TRANSFORMERS_CACHE", None)
    if cache_warning:
        if log_callback is not None:
            log_callback(f"WARNING: {cache_warning}")
        else:
            warnings.warn(cache_warning, RuntimeWarning, stacklevel=2)
    if log_callback is not None:
        log_callback(
            f"MODEL CACHE: Using {cache_root}; {free_gib:.1f} GiB free."
        )
    return cache_root
