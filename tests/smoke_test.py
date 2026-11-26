import shutil
import subprocess
import tempfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from studio.assembly import format_timestamp
from studio.scriptgen import split_scenes


def test_script_split():
    scenes = split_scenes("First scene about a city. It has clear details.\n\nSecond scene begins.")
    assert len(scenes) == 2
    assert scenes[0]["id"] == 1


def test_timestamp():
    assert format_timestamp(3661.123) == "01:01:01,123"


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


if __name__ == "__main__":
    test_script_split()
    test_timestamp()
    test_ffmpeg()
    print("Smoke tests passed")
