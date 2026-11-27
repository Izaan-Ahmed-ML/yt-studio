from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Iterable, Sequence

from .config import configure_model_cache


def _run(command: list[str]) -> None:
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(
            f"FFmpeg exited with code {result.returncode}:\n{detail}"
        )


def normalize_voice(source: Path) -> Path:
    normalized = source.with_name("voice-normalized.wav")
    _run([
        "ffmpeg", "-y", "-nostdin",
        "-i", str(source),
        "-vn", "-ac", "1", "-ar", "44100",
        "-c:a", "pcm_s16le",
        str(normalized),
    ])
    return normalized


def probe_duration(path: Path) -> float:
    command = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ]
    return float(subprocess.check_output(command, text=True).strip())


def whisper_subtitles(voice_path: Path, output_srt: Path) -> None:
    cache_root = configure_model_cache()
    try:
        import whisper
    except ImportError as exc:
        raise RuntimeError("OpenAI Whisper is not installed in this runtime.") from exc

    model = whisper.load_model("base", download_root=str(cache_root / "whisper"))
    result = model.transcribe(str(voice_path), word_timestamps=True)
    output_srt.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, (start, end, text) in enumerate(
        split_caption_segments(result["segments"]), 1
    ):
        lines.extend([
            str(i),
            f"{format_timestamp(start)} --> {format_timestamp(end)}",
            text,
            "",
        ])
    output_srt.write_text("\n".join(lines), encoding="utf-8")


def split_caption_segments(
    segments: Iterable[dict],
    max_words: int = 7,
) -> list[tuple[float, float, str]]:
    if max_words < 1:
        raise ValueError("max_words must be positive")

    captions = []
    for segment in segments:
        words = segment["text"].split()
        if not words:
            continue
        chunks = [
            " ".join(words[index:index + max_words])
            for index in range(0, len(words), max_words)
        ]
        start_ms = round(float(segment["start"]) * 1000)
        end_ms = round(float(segment["end"]) * 1000)
        duration_ms = end_ms - start_ms
        if duration_ms < len(chunks):
            raise ValueError(
                "A Whisper segment is too short to time each caption line."
            )

        weights = [len(chunk) for chunk in chunks]
        remaining_ms = duration_ms - len(chunks)
        exact = [remaining_ms * weight / sum(weights) for weight in weights]
        allocations = [1 + math.floor(value) for value in exact]
        remainder = duration_ms - sum(allocations)
        order = sorted(
            range(len(chunks)),
            key=lambda index: exact[index] - math.floor(exact[index]),
            reverse=True,
        )
        for index in order[:remainder]:
            allocations[index] += 1

        cursor = start_ms
        for chunk, allocated_ms in zip(chunks, allocations):
            next_cursor = cursor + allocated_ms
            captions.append((cursor / 1000, next_cursor / 1000, chunk))
            cursor = next_cursor
    return captions


def format_timestamp(seconds: float) -> str:
    millis = int(round(seconds * 1000))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def allocate_scene_durations(
    scene_texts: Sequence[str],
    total_duration: float,
    minimum_duration: float = 2.0,
) -> list[float]:
    if not scene_texts:
        return []
    if total_duration < len(scene_texts) * minimum_duration:
        raise ValueError(
            f"Voice duration ({total_duration:.2f}s) is too short for "
            f"{len(scene_texts)} scenes with a {minimum_duration:.0f}s minimum."
        )

    weights = [max(1, len(text.split())) for text in scene_texts]
    durations = [0.0] * len(scene_texts)
    remaining = total_duration
    active = set(range(len(scene_texts)))
    while active:
        total_weight = sum(weights[index] for index in active)
        short_scenes = [
            index for index in active
            if remaining * weights[index] / total_weight < minimum_duration
        ]
        if not short_scenes:
            for index in active:
                durations[index] = remaining * weights[index] / total_weight
            break
        for index in short_scenes:
            durations[index] = minimum_duration
            remaining -= minimum_duration
            active.remove(index)

    if active:
        durations[-1] += total_duration - sum(durations)
    return durations


def load_project_scenes(project_root: Path) -> list[dict]:
    manifest_path = project_root / "scenes.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Scene manifest not found: {manifest_path}")
    scenes = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(scenes, list):
        raise ValueError(f"Scene manifest must contain a JSON list: {manifest_path}")
    for scene in scenes:
        if not isinstance(scene, dict) or not isinstance(scene.get("id"), int):
            raise ValueError(f"Invalid scene entry in {manifest_path}: {scene!r}")
    return scenes


def load_scene_images(project_root: Path) -> tuple[list[dict], list[Path]]:
    scenes = load_project_scenes(project_root)
    images = [
        project_root / "images" / f"scene-{scene['id']:03d}.png"
        for scene in scenes
    ]
    missing = [
        scene["id"] for scene, image in zip(scenes, images)
        if not image.is_file()
    ]
    if missing:
        scene_numbers = ", ".join(str(scene_id) for scene_id in missing)
        raise FileNotFoundError(
            f"Missing keyframe images for scene(s): {scene_numbers}."
        )
    return scenes, images


def clear_scene_outputs(project_root: Path) -> None:
    for directory, pattern in (
        (project_root / "images", "scene-*.png"),
        (project_root / "clips", "scene-*.mp4"),
    ):
        if directory.is_dir():
            for path in directory.glob(pattern):
                path.unlink()


def render_slideshow(
    image_paths: Iterable[Path],
    voice_path: Path,
    output: Path,
    config,
    subtitle_path: Path | None = None,
    title: str = "",
    video_paths: dict[int, Path] | None = None,
    scene_texts: Sequence[str] | None = None,
    scene_ids: Sequence[int] | None = None,
) -> None:
    if not voice_path.exists():
        raise FileNotFoundError(f"Voice recording not found: {voice_path}")
    image_paths = [Path(path) for path in image_paths]
    if not image_paths:
        raise ValueError("At least one keyframe is required")
    if scene_texts is None:
        scene_texts = ["" for _ in image_paths]
    if len(scene_texts) != len(image_paths):
        raise ValueError("Scene text count must match the keyframe count.")
    if scene_ids is None:
        scene_ids = list(range(1, len(image_paths) + 1))
    if len(scene_ids) != len(image_paths):
        raise ValueError("Scene ID count must match the keyframe count.")

    normalized_voice = (
        voice_path
        if voice_path.name == "voice-normalized.wav"
        else normalize_voice(voice_path)
    )
    voice_duration = probe_duration(normalized_voice)
    scene_durations = allocate_scene_durations(scene_texts, voice_duration)
    output.parent.mkdir(parents=True, exist_ok=True)

    video_paths = video_paths or {}
    command = ["ffmpeg", "-y", "-nostdin"]
    for index, image_path in enumerate(image_paths):
        scene_id = scene_ids[index]
        clip = video_paths.get(scene_id)
        if clip and clip.exists():
            command.extend(["-i", str(clip)])
        else:
            command.extend([
                "-loop", "1",
                "-framerate", str(config.fps),
                "-t", f"{scene_durations[index]:.6f}",
                "-i", str(image_path),
            ])
    command.extend(["-i", str(normalized_voice)])

    filters = []
    for index, scene_id in enumerate(scene_ids):
        scene_duration = scene_durations[index]
        video_filter = (
            f"[{index}:v]"
            f"scale={config.width}:{config.height}:force_original_aspect_ratio=increase,"
            f"crop={config.width}:{config.height},fps={config.fps},"
        )
        if scene_id in video_paths and video_paths[scene_id].exists():
            video_filter += (
                f"tpad=stop_mode=clone:stop_duration={scene_duration:.6f},"
                f"trim=duration={scene_duration:.6f},setpts=PTS-STARTPTS,"
            )
        else:
            video_filter += (
                f"zoompan=z='min(zoom+0.0008,1.12)':"
                f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                f"d=1:s={config.width}x{config.height}:fps={config.fps},"
            )
        filters.append(f"{video_filter}format=yuv420p[v{index}]")
    concat_inputs = "".join(f"[v{index}]" for index in range(len(image_paths)))
    filters.append(f"{concat_inputs}concat=n={len(image_paths)}:v=1:a=0[vbase]")

    vf_input = "[vbase]"
    if title:
        escaped = title.replace("\\", "\\\\").replace("'", "\\'").replace(":", "\\:")
        filters.append(
            f"{vf_input}drawtext=text='{escaped}':fontcolor=white:fontsize=56:"
            "box=1:boxcolor=black@0.45:x=(w-text_w)/2:y=h*0.12:"
            "enable='lt(t,4)'[vtitle]"
        )
        vf_input = "[vtitle]"
    if subtitle_path and subtitle_path.exists():
        subtitle_file = subtitle_path.resolve().as_posix().replace(":", "\\:")
        filters.append(
            f"{vf_input}subtitles='{subtitle_file}':"
            "force_style='FontSize=24,PrimaryColour=&HFFFFFF,"
            "OutlineColour=&H000000,BorderStyle=1,Outline=2'[vout]"
        )
    else:
        filters.append(f"{vf_input}null[vout]")

    command.extend([
        "-filter_complex", ";".join(filters),
        "-map", "[vout]",
        "-map", f"{len(image_paths)}:a:0",
        "-t", f"{voice_duration:.6f}",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(output),
    ])
    _run(command)
