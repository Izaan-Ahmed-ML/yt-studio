import shutil
import subprocess
import tempfile
from pathlib import Path
import sys
import os
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from studio.assembly import format_timestamp
from studio.assembly import render_slideshow
from studio.config import StudioConfig, configure_model_cache
from studio.scriptgen import split_scenes
from studio.videogen import WanVideoGenerator


def test_script_split():
    scenes = split_scenes("First scene about a city. It has clear details.\n\nSecond scene begins.")
    assert len(scenes) == 2
    assert scenes[0]["id"] == 1
    test_script = (
        "The night sky has always inspired curiosity. "
        "From Earth, distant stars appear as tiny points of light, yet each one "
        "may be a sun surrounded by worlds. Every discovery brings the universe "
        "a little closer. It reminds us that exploration begins with a simple "
        "question: what lies beyond the horizon?"
    )
    assert len(split_scenes(test_script)) >= 2


def test_timestamp():
    assert format_timestamp(3661.123) == "01:01:01,123"


def test_model_cache_path():
    with tempfile.TemporaryDirectory() as directory:
        expected = Path(directory) / "hf-cache"
        with patch.dict(
            os.environ,
            {"STUDIO_HF_HOME": str(expected)},
            clear=True,
        ):
            cache_root = configure_model_cache()
            assert cache_root == expected
            assert (expected / "hub").is_dir()
            assert os.environ["HF_HUB_DISABLE_XET"] == "1"


def test_wan_dependencies_use_target_directory():
    with tempfile.TemporaryDirectory() as directory:
        generator = WanVideoGenerator(StudioConfig())
        generator.worker_python = Path(sys.executable)
        generator.worker_packages = Path(directory) / "wan22-python-packages"
        completed = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        with patch("studio.videogen.subprocess.run", return_value=completed) as run:
            generator._ensure_worker_packages()
            generator._ensure_worker_packages()

        command = run.call_args.args[0]
        assert "--target" in command
        assert str(generator.worker_packages) in command
        assert "ensurepip" not in command
        assert (generator.worker_packages / ".yt-studio-wan-dependencies").is_file()
        assert run.call_count == 1


def test_ffmpeg():
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        print("SKIP: FFmpeg not installed")
        return
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "test.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", "color=c=blue:s=320x180:d=1",
            "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(output),
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert output.exists()


def test_slideshow_render():
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        print("SKIP: slideshow render; FFmpeg not installed")
        return
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        image = root / "scene-001.png"
        clip = root / "scene-001.mp4"
        voice = root / "voice.wav"
        output = root / "final.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", "color=c=blue:s=320x180:d=1",
            "-frames:v", "1", str(image),
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", "sine=frequency=440:duration=1",
            "-c:a", "pcm_s16le", str(voice),
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", "testsrc=size=320x180:rate=12:duration=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip),
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        config = StudioConfig()
        config.project_name = "smoke"
        config.width = 320
        config.height = 180
        render_slideshow([image], voice, output, config)
        assert output.exists() and output.stat().st_size > 0
        render_slideshow([image], voice, output, config, video_paths={1: clip})
        assert output.exists() and output.stat().st_size > 0


if __name__ == "__main__":
    test_script_split()
    test_timestamp()
    test_model_cache_path()
    test_wan_dependencies_use_target_directory()
    test_ffmpeg()
    test_slideshow_render()
    print("Smoke tests passed")
