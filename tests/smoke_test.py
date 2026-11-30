import io
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
import sys
import os
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from studio.assembly import (
    allocate_scene_durations,
    clear_scene_outputs,
    format_timestamp,
    load_scene_images,
    measure_motion_percentage,
    probe_duration,
    render_slideshow,
    scene_cut_times,
    split_caption_segments,
    whisper_subtitles,
)
from studio.config import (
    GEMINI_MODEL,
    SCENE_MODE_IMAGE_TO_VIDEO,
    SCENE_MODE_STILL,
    SCENE_MODE_WAN_IMAGE_TO_VIDEO,
    StudioConfig,
    backup_project,
    configure_model_cache,
    restore_project,
)
from studio.imagegen import ImageGenerator, create_thumbnail, release_gpu_memory
from studio.panel import _partition_scenes_by_device, _run_task
from studio.scriptgen import (
    build_prompt,
    make_scene,
    rewrite_prompts_with_gemini,
    split_scenes,
)
from studio.videogen import (
    VideoGenerator,
    Wan22VideoGenerator,
    WanVideoGenerator,
)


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


def test_script_captions_use_whisper_timing_and_fallback():
    words = [
        ("Hello", 0.0, 0.3),
        ("world.", 0.35, 0.65),
        ("Here", 0.8, 1.0),
        ("is", 1.02, 1.14),
        ("the", 1.2, 1.35),
        ("transcript", 1.4, 1.8),
        ("caption.", 1.9, 2.2),
    ]
    segment = {
        "start": 0.0,
        "end": 2.2,
        "text": "Hello world. Here is the transcript caption.",
        "words": [
            {"word": word, "start": start, "end": end}
            for word, start, end in words
        ],
    }

    def generate(script_texts, output, log_messages):
        fake_model = SimpleNamespace(
            transcribe=lambda *_args, **_kwargs: {"segments": [segment]}
        )
        fake_whisper = SimpleNamespace(
            load_model=lambda *_args, **_kwargs: fake_model
        )
        with patch("studio.assembly.configure_model_cache", return_value=output.parent):
            with patch.dict(sys.modules, {"whisper": fake_whisper}):
                whisper_subtitles(
                    output.with_suffix(".wav"),
                    output,
                    script_texts=script_texts,
                    log_callback=log_messages.append,
                )

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        aligned_srt = root / "aligned.srt"
        aligned_logs = []
        generate(
            ["Hello world. Here is the full script caption."],
            aligned_srt,
            aligned_logs,
        )
        aligned_text = aligned_srt.read_text(encoding="utf-8")
        aligned_lines = [
            block.splitlines()[2]
            for block in aligned_text.strip().split("\n\n")
        ]
        assert " ".join(aligned_lines) == (
            "Hello world. Here is the full script caption."
        )
        assert "transcript" not in aligned_text
        assert any("aligned script wording" in message for message in aligned_logs)
        assert all(
            len(block.splitlines()[2].split()) <= 7
            for block in aligned_text.strip().split("\n\n")
        )

        fallback_srt = root / "fallback.srt"
        fallback_logs = []
        generate(
            ["Unrelated words have no matching transcript."],
            fallback_srt,
            fallback_logs,
        )
        assert "Hello world. Here is the transcript caption." in (
            fallback_srt.read_text(encoding="utf-8")
        )
        assert any(
            "alignment failed" in message for message in fallback_logs
        )


def test_whisper_scene_cut_matching_and_fallback():
    words = [
        ("A", 0.0, 0.2),
        ("bright", 0.25, 0.5),
        ("lighthouse", 0.55, 1.0),
        ("guides", 1.05, 1.35),
        ("ships.", 1.4, 1.8),
        ("At", 2.5, 2.7),
        ("sunrise", 2.75, 3.1),
        ("the", 3.15, 3.3),
        ("storm", 3.35, 3.7),
        ("clears.", 3.75, 4.0),
    ]
    transcript = [{
        "start": 0.0,
        "end": 5.0,
        "text": " ".join(word for word, _, _ in words),
        "words": [
            {"word": word, "start": start, "end": end}
            for word, start, end in words
        ],
    }]
    logs = []
    cuts = scene_cut_times(
        ["A lighthouse guides ships.", "At dawn the storm clears."],
        5.0,
        transcript,
        logs.append,
    )
    assert cuts == [0.0, 2.5, 5.0]
    assert any("word-count proportional" in message for message in logs)
    assert any("Whisper fuzzy matches" in message for message in logs)
    assert any("selected: Whisper" in message for message in logs)

    fallback_logs = []
    fallback_cuts = scene_cut_times(
        ["First scene has words.", "No transcript match here."],
        8.0,
        transcript,
        fallback_logs.append,
    )
    assert fallback_cuts == [0.0, 4.0, 8.0]
    assert any("using word-count proportional timing" in message for message in fallback_logs)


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
            loudnorm_result = subprocess.CompletedProcess(
                [], 0, stdout="", stderr=(
                    '{"input_i":"-20.0","output_i":"-14.0",'
                    '"input_tp":"-1.0","target_offset":"0.0"}'
                )
            )
            render_logs = []
            with patch(
                "studio.assembly._run",
                side_effect=lambda value: (command.extend(value), loudnorm_result)[1],
            ):
                render_slideshow(
                    image_paths,
                    voice,
                    output,
                    config,
                    title="Title",
                    scene_texts=["one", "one two three"],
                    scene_ids=[8, 3],
                    video_paths={3: root / "not-present.mp4"},
                    log_callback=render_logs.append,
                )
        assert "3.300000" in command
        assert "9.000000" in command
        filter_complex = command[command.index("-filter_complex") + 1]
        assert "enable='lt(t,4)'" in filter_complex
        assert "alpha='if(lt(t,0.3)" in filter_complex
        assert "xfade=transition=fade:duration=0.300" in filter_complex
        assert "loudnorm=I=-14.0:TP=-1.5:LRA=11:print_format=json" in filter_complex
        assert "zoompan=z='min(1+0.12*on/" in filter_complex
        assert "scene_text" not in filter_complex
        assert any("input -20.0 LUFS" in message for message in render_logs)


def test_clip_tail_and_motion_probe():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        image = root / "keyframe.png"
        clip = root / "short.mp4"
        voice = root / "voice-normalized.wav"
        music = root / "music.wav"
        sfx = root / "effect.wav"
        image.write_bytes(b"image")
        clip.write_bytes(b"clip")
        voice.write_bytes(b"voice")
        music.write_bytes(b"music")
        sfx.write_bytes(b"effect")
        command = []
        logs = []
        with patch("studio.assembly.probe_duration", return_value=4.0):
            with patch("studio.assembly._probe_video", return_value={
                "frames": 12,
                "fps": 12.0,
                "duration": 1.0,
            }):
                with patch(
                    "studio.assembly.measure_motion_percentage",
                    return_value=75.0,
                ):
                    with patch(
                        "studio.assembly._run",
                        side_effect=lambda value: command.extend(value),
                    ):
                        render_slideshow(
                            [image],
                            voice,
                            root / "out.mp4",
                            StudioConfig(width=64, height=64),
                            video_paths={1: clip},
                            scene_modes=[SCENE_MODE_WAN_IMAGE_TO_VIDEO],
                            scene_texts=["A moving scene."],
                            music_paths=[music],
                            sfx_paths=[sfx],
                            log_callback=logs.append,
                        )
        filter_complex = command[command.index("-filter_complex") + 1]
        assert "tpad=stop_mode=clone" in filter_complex
        assert "trim=duration=4.000000" in filter_complex
        assert "zoompan=" in filter_complex
        assert "drawtext=" not in filter_complex
        assert "loop=" not in filter_complex
        assert "concat=" not in filter_complex
        assert "amix=inputs=3:duration=first" in filter_complex
        assert "loudnorm=I=-14.0" in filter_complex
        assert any(
            "12 frames @ 12.00 fps, 1.00s" in message for message in logs
        )
        assert any(
            "rendered frames changed=75.0%" in message for message in logs
        )
        assert any(
            "assembly and diagnostics took" in message for message in logs
        )

    frame_hashes = (
        "# framemd5\n"
        "0, 0, 0, 0, 4, same\n"
        "0, 1, 1, 1, 4, same\n"
        "0, 2, 2, 2, 4, changed\n"
        "0, 3, 3, 3, 4, moved\n"
    )
    with patch(
        "studio.assembly.subprocess.run",
        return_value=SimpleNamespace(
            returncode=0, stdout=frame_hashes, stderr=""
        ),
    ):
        assert measure_motion_percentage(Path("clip.mp4")) == 2 * 100 / 3


def test_gemini_prompt_rewrite_and_safe_fallback():
    scenes = [
        {"id": 1, "text": "A lighthouse guides ships.", "prompt": ""},
        {"id": 2, "text": "The storm clears at dawn.", "prompt": ""},
    ]

    class FakeResponse:
        def __init__(self, body, status=200):
            self.body = body
            self.status = status

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return self.body

    def response_for(prompts):
        body = json.dumps({
            "candidates": [{
                "content": {"parts": [{"text": json.dumps(prompts)}]}
            }]
        }).encode()
        return FakeResponse(body)

    observed = []
    success_logs = []

    def fake_urlopen(request, timeout):
        observed.append(request)
        assert timeout == 30
        return response_for(["A lighthouse at dusk", "A calm sunrise"])

    with patch.dict(
        os.environ,
        {"STUDIO_GEMINI_MODEL": "gemini-test-override"},
    ):
        with patch("studio.scriptgen.urlopen", side_effect=fake_urlopen):
            prompts = rewrite_prompts_with_gemini(
                scenes,
                "cinematic style",
                "secret-key",
                log_callback=success_logs.append,
                script="Full original narration appears here.",
            )
    assert GEMINI_MODEL == "gemini-3.5-flash-lite"
    assert prompts == ["A lighthouse at dusk", "A calm sunrise"]
    assert len(observed) == 1
    request = observed[0]
    assert request.method == "POST"
    assert request.full_url.endswith(
        "/models/gemini-test-override:generateContent"
    )
    assert "secret-key" not in request.full_url
    assert request.get_header("X-goog-api-key") == "secret-key"
    request_body = json.loads(request.data)
    assert request_body["contents"][-1]["role"] == "user"
    prompt_context = request_body["contents"][-1]["parts"][0]["text"]
    assert "Full original narration appears here." in prompt_context
    assert "Chosen style: cinematic style" in prompt_context
    assert request_body["generationConfig"]["responseMimeType"] == (
        "application/json"
    )
    assert any("GEMINI: Connected" in message for message in success_logs)
    assert all("secret-key" not in message for message in success_logs)

    required_logs = []
    try:
        rewrite_prompts_with_gemini(
            scenes,
            "cinematic style",
            "",
            log_callback=required_logs.append,
        )
    except ValueError as exc:
        assert "API key is required" in str(exc)
    else:
        raise AssertionError("Required Gemini accepted an empty API key.")
    assert any("API key is required" in message for message in required_logs)

    with patch.dict(os.environ, {}, clear=True):
        with patch("studio.scriptgen.urlopen", side_effect=fake_urlopen):
            default_prompts = rewrite_prompts_with_gemini(
                scenes,
                "cinematic style",
                "secret-key",
                required=False,
            )
    assert default_prompts == prompts
    assert observed[1].full_url.endswith(
        f"/models/{GEMINI_MODEL}:generateContent"
    )

    fallback = [build_prompt(scene, "cinematic style") for scene in scenes]
    mismatch_logs = []
    mismatch_responses = [
        response_for(["Only one prompt"]),
        response_for(["Still only one"]),
    ]
    with patch(
        "studio.scriptgen.urlopen",
        side_effect=mismatch_responses,
    ) as mocked_urlopen:
        mismatch_result = rewrite_prompts_with_gemini(
            scenes,
            "cinematic style",
            "secret-key",
            log_callback=mismatch_logs.append,
            script="Full script",
            required=False,
        )
    assert mismatch_result == fallback
    assert mocked_urlopen.call_count == 2
    assert any("retrying once" in message for message in mismatch_logs)

    not_found = HTTPError(
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent",
        404,
        "Not Found",
        None,
        io.BytesIO(b'{"error":"unknown model"}'),
    )
    models_response = FakeResponse(json.dumps({
        "models": [
            {
                "name": f"models/{GEMINI_MODEL}",
                "supportedGenerationMethods": ["generateContent"],
            },
            {
                "name": "models/gemini-image",
                "supportedGenerationMethods": ["generateContent"],
            },
        ]
    }).encode())
    not_found_logs = []
    model_requests = []
    model_responses = iter((not_found, models_response))

    def fake_model_lookup(request, timeout):
        assert timeout == 30
        model_requests.append(request)
        return next(model_responses)

    with patch(
        "studio.scriptgen.urlopen",
        side_effect=fake_model_lookup,
    ):
        not_found_result = rewrite_prompts_with_gemini(
            scenes,
            "cinematic style",
            "secret-key",
            log_callback=not_found_logs.append,
            required=False,
        )
    assert not_found_result == fallback
    assert any(
        "HTTP 404" in message and "unknown model" in message
        for message in not_found_logs
    )
    assert any(
        f"models/{GEMINI_MODEL}" in message for message in not_found_logs
    )
    assert len(model_requests) == 2
    assert model_requests[1].method == "GET"
    assert model_requests[1].full_url.endswith("/v1beta/models")
    assert "secret-key" not in model_requests[1].full_url
    assert model_requests[1].get_header("X-goog-api-key") == "secret-key"

    rate_limited = HTTPError(
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent",
        429,
        "Too Many Requests",
        None,
        io.BytesIO(b'{"error":"quota"}'),
    )
    rate_logs = []
    with patch("studio.scriptgen.urlopen", side_effect=rate_limited):
        rate_result = rewrite_prompts_with_gemini(
            scenes,
            "cinematic style",
            "secret-key",
            log_callback=rate_logs.append,
            required=False,
        )
    assert rate_result == fallback
    assert any(
        "HTTP 429" in message
        and "quota" in message
        and "rate limit or quota reached; using default prompts" in message
        for message in rate_logs
    )
    assert all("secret-key" not in message for message in (
        mismatch_logs + not_found_logs + rate_logs
    ))

    strict_rate_limited = HTTPError(
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent",
        429,
        "Too Many Requests",
        None,
        io.BytesIO(b'{"error":"quota"}'),
    )
    strict_rate_logs = []
    with patch(
        "studio.scriptgen.urlopen",
        side_effect=strict_rate_limited,
    ):
        try:
            rewrite_prompts_with_gemini(
                scenes,
                "cinematic style",
                "secret-key",
                log_callback=strict_rate_logs.append,
                required=True,
            )
        except RuntimeError as exc:
            assert "HTTP 429" in str(exc)
            assert "quota" in str(exc)
        else:
            raise AssertionError("Required Gemini fell back after HTTP 429.")
    assert any(
        "rate limit or quota reached" in message
        and "processing stopped" in message
        for message in strict_rate_logs
    )
    assert all("secret-key" not in message for message in strict_rate_logs)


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
    cuda = SimpleNamespace(
        is_available=lambda: True,
        empty_cache=lambda: None,
    )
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


def test_scene_jobs_are_distributed_across_gpus():
    scenes = [{"id": scene_id} for scene_id in range(1, 5)]
    assigned = _partition_scenes_by_device(scenes, [0, 1])
    assert [scene["id"] for scene in assigned[0]] == [1, 3]
    assert [scene["id"] for scene in assigned[1]] == [2, 4]
    try:
        _partition_scenes_by_device(scenes, [])
    except ValueError as exc:
        assert "CUDA device" in str(exc)
    else:
        raise AssertionError("An empty CUDA device list should fail.")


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
            os.environ["TRANSFORMERS_CACHE"] = str(expected / "legacy")
            cache_root = configure_model_cache()
            assert cache_root == expected
            assert (expected / "hub").is_dir()
            assert os.environ["HF_HUB_DISABLE_XET"] == "1"
            assert "TRANSFORMERS_CACHE" not in os.environ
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
    offload_devices = []

    def fail_chunking():
        raise RuntimeError("chunking unavailable")

    class FakePipeline:
        def __init__(self):
            self.unet = SimpleNamespace(enable_forward_chunking=fail_chunking)

        def enable_model_cpu_offload(self, gpu_id):
            offload_devices.append(gpu_id)

    pipeline = FakePipeline()

    class FakeSvdPipeline:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            assert model_id == VideoGenerator.model_id
            assert kwargs["variant"] == "fp16"
            return pipeline

    def fake_device_properties(device):
        assert device == 1
        return SimpleNamespace(name="Test GPU", total_memory=16 * 1024**3)

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=fake_device_properties,
            device_count=lambda: 2,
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
                    generator = VideoGenerator(StudioConfig(), device_id=1)
                    generator.load(messages.append)
    assert generator.pipeline is pipeline
    assert offload_devices == [1]
    assert any(
        message.startswith("NOTE: Could not enable UNet forward chunking")
        and "chunking unavailable" in message
        for message in messages
    )


def test_wan_video_generator():
    assert make_scene(1, "A new scene.")["video_mode"] == SCENE_MODE_STILL
    WanVideoGenerator.validate_frame_count(25)
    try:
        WanVideoGenerator.validate_frame_count(14)
    except ValueError as exc:
        assert "4*k+1" in str(exc)
    else:
        raise AssertionError("Wan should reject frame counts outside 4*k+1.")

    calls = {}
    saved_frames = []

    class FakeTorchGenerator:
        def __init__(self, device):
            assert device == "cpu"

        def manual_seed(self, seed):
            calls["seed"] = seed
            return self

    class FakeCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def device_count():
            return 2

        @staticmethod
        def get_device_properties(device_id):
            return SimpleNamespace(
                name=f"Test GPU {device_id}",
                total_memory=16 * 1024**3,
            )

        @staticmethod
        def reset_peak_memory_stats(_device_id):
            return None

        @staticmethod
        def synchronize(_device_id):
            return None

        @staticmethod
        def max_memory_allocated(_device_id):
            return 2 * 1024**3

        @staticmethod
        def device(_device_id):
            return nullcontext()

        @staticmethod
        def empty_cache():
            return None

    fake_torch = SimpleNamespace(
        cuda=FakeCuda,
        float16="float16",
        Generator=FakeTorchGenerator,
        inference_mode=nullcontext,
    )

    class FakeVae:
        def enable_tiling(self):
            calls["tiling"] = True

        def enable_slicing(self):
            calls["slicing"] = True

    class FakePipeline:
        vae = FakeVae()
        hf_device_map = {"text_encoder": 0, "transformer": 1}

        @staticmethod
        def from_pretrained(model_path, **kwargs):
            calls["model_path"] = model_path
            calls["load_kwargs"] = kwargs
            return FakePipeline()

        def __call__(self, **kwargs):
            calls["inference_kwargs"] = kwargs
            return SimpleNamespace(frames=[[object()]])

    class FakeWanPipeline:
        @staticmethod
        def from_pretrained(model_path, **kwargs):
            return FakePipeline.from_pretrained(model_path, **kwargs)

    def fake_snapshot_download(**kwargs):
        calls["download_kwargs"] = kwargs
        return "wan-model-snapshot"

    def fake_save_video(frames, output, fps, output_fps):
        saved_frames.extend(frames)
        calls["save_args"] = (fps, output_fps)
        output.write_bytes(b"fake-video")

    messages = []
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        config = StudioConfig(project_name="wan-test")
        with patch.dict(
            os.environ,
            {"STUDIO_PROJECT_ROOT": str(root)},
        ):
            with patch.dict(
                sys.modules,
                {
                    "torch": fake_torch,
                    "diffusers": SimpleNamespace(WanPipeline=FakeWanPipeline),
                    "huggingface_hub": SimpleNamespace(
                        snapshot_download=fake_snapshot_download
                    ),
                },
            ):
                with patch(
                    "studio.videogen.configure_model_cache",
                    return_value=root,
                ):
                    with patch(
                        "studio.videogen.shutil.disk_usage",
                        return_value=SimpleNamespace(free=20 * 1024**3),
                    ):
                        with patch.object(
                            VideoGenerator,
                            "_save_video",
                            side_effect=fake_save_video,
                        ):
                            generator = WanVideoGenerator(config)
                            generator.load(messages.append)
                            output = generator.generate(
                                {
                                    "id": 1,
                                    "seed": 123,
                                    "prompt": "A calm ocean at dawn",
                                    "text": "The sun rises over the sea.",
                                },
                                log_callback=messages.append,
                            )
                            generator.unload()
                            output_bytes = output.read_bytes()

    assert output.name == "scene-001.mp4"
    assert output_bytes == b"fake-video"
    assert calls["model_path"] == "wan-model-snapshot"
    assert calls["load_kwargs"]["dtype"] == "float16"
    assert calls["load_kwargs"]["device_map"] == "balanced"
    assert calls["load_kwargs"]["low_cpu_mem_usage"] is True
    assert calls["load_kwargs"]["max_memory"] == {
        0: "14GiB",
        1: "14GiB",
    }
    assert calls["tiling"] and calls["slicing"]
    assert calls["download_kwargs"]["repo_id"] == WanVideoGenerator.model_id
    assert calls["download_kwargs"]["allow_patterns"]
    inference = calls["inference_kwargs"]
    assert "A calm ocean at dawn" in inference["prompt"]
    assert "The sun rises over the sea." in inference["prompt"]
    assert inference["num_frames"] == 25
    assert inference["width"] == 832 and inference["height"] == 480
    assert calls["seed"] == 123
    assert calls["save_args"] == (16, config.fps)
    assert len(saved_frames) == 1
    assert any("cuda:1 peak allocated VRAM" in message for message in messages)


def test_wan22_keyframe_generator():
    Wan22VideoGenerator.validate_frame_count(25)
    Wan22VideoGenerator.validate_frame_count(121)
    try:
        Wan22VideoGenerator.validate_frame_count(14)
    except ValueError as exc:
        assert "4*k+1" in str(exc)
    else:
        raise AssertionError("Wan2.2 should reject unsupported frame counts.")

    calls = {"commands": [], "requests": []}
    messages = []
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        project = root / "wan22-test"
        image_dir = project / "images"
        image_dir.mkdir(parents=True)
        (image_dir / "scene-002.png").write_bytes(b"keyframe")
        config = StudioConfig(
            project_name="wan22-test",
            video_frames=25,
            aspect="9:16",
        )
        with patch.dict(
            os.environ,
            {"STUDIO_PROJECT_ROOT": str(root)},
        ):
            generator = Wan22VideoGenerator(config)
            generator.model_path = root / "model-snapshot"
            generator.runtime_path = root / "official-runtime"

            def fake_run(command, **kwargs):
                calls["commands"].append(command)
                request_path = Path(command[command.index("--request") + 1])
                request = json.loads(request_path.read_text(encoding="utf-8"))
                calls["requests"].append(request)
                if "studio.wan22_encode" in command:
                    embedding_dir = Path(
                        command[command.index("--embedding-dir") + 1]
                    )
                    embedding_dir.mkdir(parents=True, exist_ok=True)
                    for scene in request["scenes"]:
                        (embedding_dir / f"scene-{scene['id']}.pt").write_bytes(
                            b"embeddings"
                        )
                else:
                    calls["worker_env"] = kwargs["env"]
                    calls["worker_command"] = command
                    for scene in request["scenes"]:
                        output = Path(scene["output"])
                        output.parent.mkdir(parents=True, exist_ok=True)
                        output.write_bytes(b"clip")
                return SimpleNamespace(
                    returncode=0,
                    stdout="Wan2.2 worker completed\n",
                )

            with patch("studio.videogen.subprocess.run", side_effect=fake_run):
                clips = generator.generate_many(
                    [{
                        "id": 2,
                        "seed": 77,
                        "prompt": "A calm ocean at dawn",
                        "text": "The sun rises over the sea.",
                    }],
                    log_callback=messages.append,
                )
                clip_bytes = clips[0].read_bytes()
            config.clip_quality = "draft"
            with patch("studio.videogen.subprocess.run", side_effect=fake_run):
                generator.generate_many([{
                        "id": 2,
                        "seed": 77,
                        "prompt": "A calm ocean at dawn",
                        "text": "The sun rises over the sea.",
                    }])

    request = calls["requests"][1]
    scene_job = request["scenes"][0]
    assert clips[0].name == "scene-002.mp4"
    assert clip_bytes == b"clip"
    assert "A calm ocean at dawn" in scene_job["prompt"]
    assert "The sun rises over the sea." in scene_job["prompt"]
    assert scene_job["image"].endswith("scene-002.png")
    assert scene_job["seed"] == 77
    assert request["aspect"] == "9:16"
    assert request["frame_count"] == 25
    assert request["steps"] == config.video_steps
    assert request["max_area"] == 1280 * 704
    assert request["shift"] == 5.0
    assert calls["commands"][0].count("studio.wan22_encode") == 1
    assert "studio.wan22_encode" not in calls["commands"][1]
    assert "--nproc_per_node=2" in calls["worker_command"]
    assert calls["worker_env"]["OMP_NUM_THREADS"] == "1"
    assert calls["worker_env"]["PYTORCH_CUDA_ALLOC_CONF"] == (
        "expandable_segments:True"
    )
    assert any("Wan2.2 worker completed" in message for message in messages)
    assert SCENE_MODE_WAN_IMAGE_TO_VIDEO == "wan_image_to_video"

    draft_request = calls["requests"][3]
    assert draft_request["max_area"] == Wan22VideoGenerator.draft_max_area
    assert draft_request["steps"] < config.video_steps
    assert draft_request["shift"] == 3.0

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        config = StudioConfig(project_name="missing-keyframe")
        with patch.dict(os.environ, {"STUDIO_PROJECT_ROOT": str(root)}):
            generator = Wan22VideoGenerator(config)
            generator.model_path = root / "snapshot"
            generator.runtime_path = root / "runtime"
            try:
                generator.generate_many([{
                    "id": 1,
                    "seed": 1,
                    "prompt": "A visual",
                    "text": "",
                }])
            except FileNotFoundError as exc:
                assert "scene 1" in str(exc)
            else:
                raise AssertionError("Missing Wan2.2 keyframe was accepted.")


def test_wan22_oom_fallback_and_trace_tail():
    messages = []
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        project = root / "wan22-fallback"
        image_dir = project / "images"
        image_dir.mkdir(parents=True)
        (image_dir / "scene-001.png").write_bytes(b"keyframe")
        config = StudioConfig(project_name="wan22-fallback")
        with patch.dict(os.environ, {"STUDIO_PROJECT_ROOT": str(root)}):
            generator = Wan22VideoGenerator(config)
            generator.model_path = root / "model-snapshot"
            generator.runtime_path = root / "official-runtime"
            commands = []

            def fake_run(command, **kwargs):
                commands.append((command, kwargs["env"]))
                request_path = Path(command[command.index("--request") + 1])
                request = json.loads(request_path.read_text(encoding="utf-8"))
                if "studio.wan22_encode" in command:
                    embedding_dir = Path(
                        command[command.index("--embedding-dir") + 1]
                    )
                    embedding_dir.mkdir(parents=True, exist_ok=True)
                    (embedding_dir / "scene-1.pt").write_bytes(b"embeddings")
                    return SimpleNamespace(returncode=0, stdout="")
                if "--single-gpu" not in command:
                    return SimpleNamespace(
                        returncode=1,
                        stdout=(
                            "torch.OutOfMemoryError: CUDA out of memory on "
                            "cuda:1\n"
                        ),
                    )
                output = Path(request["scenes"][0]["output"])
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(b"fallback clip")
                return SimpleNamespace(
                    returncode=0,
                    stdout="single GPU fallback completed\n",
                )

            with patch(
                "studio.videogen.subprocess.run", side_effect=fake_run
            ):
                clips = generator.generate_many(
                    [{
                        "id": 1,
                        "seed": 7,
                        "prompt": "A visual",
                        "text": "",
                    }],
                    log_callback=messages.append,
                )

            assert clips[0].read_bytes() == b"fallback clip"
            assert len(commands) == 3
            assert commands[1][1]["PYTORCH_CUDA_ALLOC_CONF"] == (
                "expandable_segments:True"
            )
            assert commands[2][1]["CUDA_VISIBLE_DEVICES"] == "0"
            assert "--single-gpu" in commands[2][0]
            assert any("FALLBACK:" in message for message in messages)

    generator = Wan22VideoGenerator(StudioConfig())
    trace = ["CUDA out of memory on cuda:1"] + [
        f"trace-{index}" for index in range(35)
    ]
    with patch(
        "studio.videogen.subprocess.run",
        return_value=SimpleNamespace(
            returncode=1,
            stdout="\n".join(trace),
        ),
    ):
        try:
            generator._run_worker_command(
                ["python", "-m", "worker"], {}, ".", "Wan2.2"
            )
        except RuntimeError as exc:
            lines = str(exc).splitlines()
            assert lines[0] == "CUDA OOM on GPU1 in Wan2.2 generation"
            assert len(lines[1:]) == 30
            assert lines[1] == "trace-5"
            assert lines[-1] == "trace-34"
        else:
            raise AssertionError("Worker OOM should report a trace tail.")

    with patch(
        "studio.videogen.subprocess.run",
        return_value=SimpleNamespace(returncode=-9, stdout=""),
    ):
        try:
            generator._run_worker_command(
                ["python", "-m", "encoder"], {}, ".", "text encoder"
            )
        except RuntimeError as exc:
            assert str(exc) == (
                "Wan2.2 text encoder failed (exit code -9)"
            )
        else:
            raise AssertionError("Empty encoder failure should show its code.")

    elastic_output = "\n".join(
        [f"worker diagnostic {index}" for index in range(25)]
        + [
            "Traceback (most recent call last):",
            '  File "/usr/local/lib/python3.13/torch/distributed/launcher/api.py", line 317',
            "torch.distributed.elastic.multiprocessing.errors.ChildFailedError:",
            "Root Cause (first observed failure):",
            "[0]:",
            "  rank      : 0 (local_rank: 0)",
            "  exitcode  : -6",
            "  traceback : Signal 6 (SIGABRT) received",
        ]
    )
    with patch(
        "studio.videogen.subprocess.run",
        return_value=SimpleNamespace(returncode=1, stdout=elastic_output),
    ):
        try:
            generator._run_worker_command(
                ["python", "-m", "torch.distributed.run"], {}, ".", "Wan2.2"
            )
        except RuntimeError as exc:
            lines = str(exc).splitlines()
            assert lines[0] == (
                "Wan2.2 worker rank 0 terminated with SIGABRT "
                "(exit code -6)"
            )
            assert "worker diagnostic 24" in lines
            assert "launcher/api.py" not in "\n".join(lines)
            assert any("Signal 6 (SIGABRT) received" in line for line in lines)
        else:
            raise AssertionError("Elastic abort should identify its child.")


def test_svd_clip_encoding():
    if shutil.which("ffmpeg") is None:
        print("SKIP: SVD clip encoding; FFmpeg not installed")
        return
    with tempfile.TemporaryDirectory() as directory:
        from PIL import Image

        output = Path(directory) / "svd-test.mp4"
        frames = [
            Image.new(
                "RGB",
                (64, 64),
                color=((index * 30) % 255, (index * 50) % 255, (index * 70) % 255),
            )
            for index in range(8)
        ]
        VideoGenerator._save_video(
            frames, output, fps=7, output_fps=24
        )
        assert output.exists() and output.stat().st_size > 0
        if shutil.which("ffprobe") is not None:
            frame_rate = subprocess.run(
                [
                    "ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=r_frame_rate,nb_frames",
                    "-of", "json", str(output),
                ],
                check=True,
                stdout=subprocess.PIPE,
                text=True,
            ).stdout
            stream = json.loads(frame_rate)["streams"][0]
            assert stream["r_frame_rate"] == "24/1"
            assert stream["nb_frames"] == "28"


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
        image_two = root / "scene-002.png"
        clip = root / "scene-001.mp4"
        voice = root / "voice.wav"
        long_voice = root / "long-voice.wav"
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
            "-i", "sine=frequency=440:duration=5",
            "-c:a", "pcm_s16le", str(long_voice),
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", "color=c=red:s=320x180:d=1",
            "-frames:v", "1", str(image_two),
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
        render_slideshow(
            [image, image_two],
            long_voice,
            output,
            config,
            title="A separate title",
            video_paths={1: clip},
            scene_modes=[SCENE_MODE_IMAGE_TO_VIDEO, SCENE_MODE_STILL],
            scene_texts=["A blue test scene.", "A red final scene."],
            scene_ids=[1, 2],
        )
        assert output.exists() and output.stat().st_size > 0
        assert probe_duration(output) >= 4.9


if __name__ == "__main__":
    test_script_split()
    test_timestamp()
    test_scene_duration_allocation()
    test_caption_splitting_and_srt()
    test_script_captions_use_whisper_timing_and_fallback()
    test_whisper_scene_cut_matching_and_fallback()
    test_manifest_image_order_and_stale_cleanup()
    test_render_timing_title_and_scene_ids()
    test_clip_tail_and_motion_probe()
    test_gemini_prompt_rewrite_and_safe_fallback()
    test_image_settings_and_thumbnail()
    test_gpu_release_and_task_buttons()
    test_project_backup_and_restore()
    test_model_cache_path()
    test_wan_video_generator()
    test_wan22_keyframe_generator()
    test_wan22_oom_fallback_and_trace_tail()
    test_svd_clip_encoding()
    test_ffmpeg()
    test_slideshow_render()
    print("Smoke tests passed")
