import io
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
import sys
import os
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from studio.assembly import (
    allocate_scene_durations,
    clear_scene_outputs,
    format_timestamp,
    load_scene_images,
    render_slideshow,
    split_caption_segments,
    whisper_subtitles,
)
from studio.config import (
    StudioConfig,
    backup_project,
    configure_model_cache,
    restore_project,
)
from studio.imagegen import ImageGenerator, create_thumbnail, release_gpu_memory
from studio.panel import _run_task
from studio.scriptgen import (
    build_prompt,
    rewrite_prompts_with_gemini,
    split_scenes,
)
from studio.videogen import VideoGenerator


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


def test_scene_duration_allocation():
    durations = allocate_scene_durations(
        ["one", "one two three"], total_duration=12
    )
    assert durations == [3, 9]
    minimum_durations = allocate_scene_durations(
        ["one", "one two three four five six seven eight nine"],
        total_duration=10,
    )
    assert minimum_durations == [2, 8]
    assert sum(minimum_durations) == 10
    try:
        allocate_scene_durations(["first", "second"], total_duration=3)
    except ValueError as exc:
        assert "too short" in str(exc)
    else:
        raise AssertionError("Expected a short voice duration to fail.")


def test_caption_splitting_and_srt():
    segment = {
        "start": 2.0,
        "end": 10.0,
        "text": "one two three four five six seven eight nine ten eleven twelve",
    }
    captions = split_caption_segments([segment])
    assert [len(text.split()) for _, _, text in captions] == [7, 5]
    assert captions[0][0] == 2.0
    assert captions[-1][1] == 10.0
    first_duration = captions[0][1] - captions[0][0]
    second_duration = captions[1][1] - captions[1][0]
    assert abs(
        first_duration / second_duration
        - len(captions[0][2]) / len(captions[1][2])
    ) < 0.02

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        voice = root / "voice.wav"
        voice.write_bytes(b"test")
        output = root / "captions.srt"
        fake_model = SimpleNamespace(
            transcribe=lambda *_args, **_kwargs: {"segments": [segment]}
        )
        fake_whisper = SimpleNamespace(load_model=lambda *_args, **_kwargs: fake_model)
        with patch("studio.assembly.configure_model_cache", return_value=root):
            with patch.dict(sys.modules, {"whisper": fake_whisper}):
                whisper_subtitles(voice, output)
        blocks = output.read_text(encoding="utf-8").strip().split("\n\n")
        assert len(blocks) == 2
        assert all("-->" in block for block in blocks)
        assert all(
            len(block.splitlines()[2].split()) <= 7 for block in blocks
        )


def test_manifest_image_order_and_stale_cleanup():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "images").mkdir()
        (root / "clips").mkdir()
        scenes = [
            {"id": 3, "text": "third"},
            {"id": 1, "text": "first"},
        ]
        (root / "scenes.json").write_text(json.dumps(scenes), encoding="utf-8")
        for scene_id in [1, 3]:
            (root / "images" / f"scene-{scene_id:03d}.png").write_bytes(b"image")
            (root / "clips" / f"scene-{scene_id:03d}.mp4").write_bytes(b"clip")
        loaded_scenes, images = load_scene_images(root)
        assert [scene["id"] for scene in loaded_scenes] == [3, 1]
        assert [path.name for path in images] == ["scene-003.png", "scene-001.png"]

        (root / "images" / "scene-003.png").unlink()
        try:
            load_scene_images(root)
        except FileNotFoundError as exc:
            assert "3" in str(exc)
        else:
            raise AssertionError("Missing scene image should fail.")

        clear_scene_outputs(root)
        assert not list((root / "images").glob("scene-*.png"))
        assert not list((root / "clips").glob("scene-*.mp4"))


def test_render_timing_title_and_scene_ids():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        voice = root / "voice-normalized.wav"
        voice.write_bytes(b"voice")
        image_paths = [root / "first.png", root / "second.png"]
        for image in image_paths:
            image.write_bytes(b"image")
        output = root / "final.mp4"
        config = StudioConfig()
        config.width, config.height = 64, 64
        command = []
        with patch("studio.assembly.probe_duration", return_value=12):
            with patch("studio.assembly._run", side_effect=lambda value: command.extend(value)):
                render_slideshow(
                    image_paths,
                    voice,
                    output,
                    config,
                    title="Title",
                    scene_texts=["one", "one two three"],
                    scene_ids=[8, 3],
                    video_paths={3: root / "not-present.mp4"},
                )
        assert "3.000000" in command
        assert "9.000000" in command
        filter_complex = command[command.index("-filter_complex") + 1]
        assert "enable='lt(t,4)'" in filter_complex
        assert "scene_text" not in filter_complex


def test_gemini_prompt_rewrite_and_safe_fallback():
    scenes = [{"id": 1, "text": "A story about a lighthouse.", "prompt": ""}]
    response_body = json.dumps({
        "candidates": [{
            "content": {"parts": [{"text": json.dumps({"prompts": ["A lighthouse at dusk"]})}]}
        }]
    }).encode()

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return response_body

    observed = {}

    def fake_urlopen(request, timeout):
        observed["key"] = request.get_header("X-goog-api-key")
        observed["timeout"] = timeout
        return FakeResponse()

    with patch("studio.scriptgen.urlopen", side_effect=fake_urlopen):
        prompts = rewrite_prompts_with_gemini(
            scenes, "cinematic", "secret-key"
        )
    assert prompts == ["A lighthouse at dusk"]
    assert observed == {"key": "secret-key", "timeout": 30}

    logs = []
    with patch(
        "studio.scriptgen.urlopen",
        side_effect=OSError("failed using secret-key"),
    ):
        fallback = rewrite_prompts_with_gemini(
            scenes, "cinematic", "secret-key", log_callback=logs.append
        )
    assert fallback[0] == build_prompt(scenes[0], "cinematic")
    assert "secret-key" not in logs[0]
    assert "[REDACTED]" in logs[0]


def test_image_settings_and_thumbnail():
    config = StudioConfig()
    generator = ImageGenerator(config)
    assert generator.generation_settings() == (24, 7.0)
    config.image_model = "z-image"
    assert generator.generation_settings() == (9, 0.0)

    with tempfile.TemporaryDirectory() as directory:
        image_path = Path(directory) / "keyframe.png"
        from PIL import Image

        Image.new("RGB", (640, 360), "red").save(image_path)
        thumbnail = create_thumbnail(image_path)
        assert thumbnail.startswith(b"\xff\xd8")
        from PIL import Image

        preview = Image.open(io.BytesIO(thumbnail))
        assert preview.format == "JPEG"
        assert preview.size == (240, 135)


def test_gpu_release_and_task_buttons():
    cuda = SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None)
    torch_module = SimpleNamespace(cuda=cuda)
    with patch.dict(sys.modules, {"torch": torch_module}):
        with patch("studio.imagegen.gc.collect") as collect:
            release_gpu_memory()
            collect.assert_called_once()

    class Button:
        disabled = False

    button = Button()
    errors = []

    def failing_action():
        assert button.disabled
        raise RuntimeError("original failure")

    _run_task(
        failing_action,
        [button],
        errors.append,
    )
    assert not button.disabled
    assert "original failure" in errors[0]

    image_generator = ImageGenerator(StudioConfig())
    image_generator.pipe = object()
    with patch("studio.imagegen.release_gpu_memory") as release:
        image_generator.unload()
    assert image_generator.pipe is None
    release.assert_called_once()

    video_generator = VideoGenerator(StudioConfig())
    video_generator.pipeline = object()
    with patch("studio.videogen.release_gpu_memory") as release:
        video_generator.unload()
    assert video_generator.pipeline is None
    release.assert_called_once()


def test_project_backup_and_restore():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        project = root / "project"
        project.mkdir()
        (project / "scenes.json").write_text("[]", encoding="utf-8")
        archive = backup_project(project, root / "project.zip")
        restored = root / "restored"
        restore_project(archive, restored)
        assert (restored / "scenes.json").read_text(encoding="utf-8") == "[]"

        malicious = io.BytesIO()
        with zipfile.ZipFile(malicious, "w") as archive_file:
            archive_file.writestr("../escaped.txt", "bad")
        malicious.seek(0)
        try:
            restore_project(malicious, root / "unsafe")
        except ValueError as exc:
            assert "Unsafe path" in str(exc)
        else:
            raise AssertionError("Unsafe ZIP path should fail.")
        assert not (root / "escaped.txt").exists()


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
        project_root = Path(directory) / "drive-projects"
        with patch.dict(
            os.environ,
            {"STUDIO_PROJECT_ROOT": str(project_root)},
            clear=True,
        ):
            assert StudioConfig(project_name="drive-test").project_root == (
                project_root / "drive-test"
            )


def test_kaggle_model_cache_selection_and_logging():
    original_is_dir = Path.is_dir
    log_messages = []

    def fake_is_dir(path):
        if path.as_posix().rstrip("/") == "/kaggle/working":
            return True
        if path.as_posix().rstrip("/") == "/content":
            return False
        return original_is_dir(path)

    def fake_disk_usage(path):
        if path.as_posix().rstrip("/") == "/tmp":
            return SimpleNamespace(free=26 * 1024**3)
        return SimpleNamespace(free=8 * 1024**3)

    with patch.dict(os.environ, {}, clear=True):
        with patch("studio.config.Path.is_dir", fake_is_dir):
            with patch("studio.config.Path.mkdir"):
                with patch("studio.config.shutil.disk_usage", fake_disk_usage):
                    cache_root = configure_model_cache(log_messages.append)
    assert cache_root.as_posix() == "/tmp/hf-cache"
    assert any("/tmp/hf-cache" in message for message in log_messages)
    assert any("8.0 GiB free" in message for message in log_messages)

    log_messages.clear()

    def low_tmp_disk_usage(path):
        if path.as_posix().rstrip("/") == "/tmp":
            return SimpleNamespace(free=25 * 1024**3)
        return SimpleNamespace(free=4 * 1024**3)

    with patch.dict(os.environ, {}, clear=True):
        with patch("studio.config.Path.is_dir", fake_is_dir):
            with patch("studio.config.Path.mkdir"):
                with patch(
                    "studio.config.shutil.disk_usage",
                    low_tmp_disk_usage,
                ):
                    cache_root = configure_model_cache(log_messages.append)
    assert cache_root.as_posix() == (
        "/kaggle/working/.cache/huggingface"
    )
    assert any(message.startswith("WARNING:") for message in log_messages)
    assert any("4.0 GiB free" in message for message in log_messages)


def test_svd_pipeline_chunking_is_optional():
    def fail_chunking():
        raise RuntimeError("chunking unavailable")

    class FakePipeline:
        def __init__(self):
            self.unet = SimpleNamespace(enable_forward_chunking=fail_chunking)

        def enable_model_cpu_offload(self):
            pass

    pipeline = FakePipeline()

    class FakeSvdPipeline:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            assert model_id == VideoGenerator.model_id
            assert kwargs["variant"] == "fp16"
            return pipeline

    def fake_device_properties(device):
        assert device == 0
        return SimpleNamespace(name="Test GPU", total_memory=16 * 1024**3)

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            get_device_properties=fake_device_properties,
            device_count=lambda: 1,
        ),
        float16="float16",
    )
    messages = []
    with tempfile.TemporaryDirectory() as directory:
        with patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                "diffusers": SimpleNamespace(
                    StableVideoDiffusionPipeline=FakeSvdPipeline
                ),
            },
        ):
            with patch(
                "studio.videogen.configure_model_cache",
                return_value=Path(directory),
            ):
                with patch(
                    "studio.videogen.shutil.disk_usage",
                    return_value=SimpleNamespace(free=10 * 1024**3),
                ):
                    generator = VideoGenerator(StudioConfig())
                    generator.load(messages.append)
    assert generator.pipeline is pipeline
    assert any(
        message.startswith("NOTE: Could not enable UNet forward chunking")
        and "chunking unavailable" in message
        for message in messages
    )


def test_svd_clip_encoding():
    if shutil.which("ffmpeg") is None:
        print("SKIP: SVD clip encoding; FFmpeg not installed")
        return
    with tempfile.TemporaryDirectory() as directory:
        from PIL import Image

        output = Path(directory) / "svd-test.mp4"
        frames = [
            Image.new("RGB", (64, 64), color=(0, 0, 255)),
            Image.new("RGB", (64, 64), color=(0, 255, 0)),
        ]
        VideoGenerator._save_video(frames, output, fps=7)
        assert output.exists() and output.stat().st_size > 0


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
            "-i", "sine=frequency=440:duration=3",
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
        render_slideshow(
            [image], voice, output, config, scene_texts=["A short scene."]
        )
        assert output.exists() and output.stat().st_size > 0
        render_slideshow(
            [image], voice, output, config, video_paths={1: clip},
            scene_texts=["A short scene."],
        )
        assert output.exists() and output.stat().st_size > 0


if __name__ == "__main__":
    test_script_split()
    test_timestamp()
    test_scene_duration_allocation()
    test_caption_splitting_and_srt()
    test_manifest_image_order_and_stale_cleanup()
    test_render_timing_title_and_scene_ids()
    test_gemini_prompt_rewrite_and_safe_fallback()
    test_image_settings_and_thumbnail()
    test_gpu_release_and_task_buttons()
    test_project_backup_and_restore()
    test_model_cache_path()
    test_svd_clip_encoding()
    test_ffmpeg()
    test_slideshow_render()
    print("Smoke tests passed")
