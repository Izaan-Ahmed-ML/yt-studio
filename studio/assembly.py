from __future__ import annotations

import difflib
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .config import (
    SCENE_MODE_IMAGE_TO_VIDEO,
    SCENE_MODE_STILL,
    SCENE_MODE_TEXT_TO_VIDEO,
    SCENE_MODE_WAN_IMAGE_TO_VIDEO,
    configure_model_cache,
)

XFADE_DURATION = 0.3
CAPTION_MAX_WORDS = 7
_SCENE_MODES = {
    SCENE_MODE_STILL,
    SCENE_MODE_IMAGE_TO_VIDEO,
    SCENE_MODE_TEXT_TO_VIDEO,
    SCENE_MODE_WAN_IMAGE_TO_VIDEO,
}


def _run(command: list[str]) -> subprocess.CompletedProcess:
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
    return result


def _log(log_callback: Callable[[str], None] | None, message: str) -> None:
    if log_callback is not None:
        log_callback(message)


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


def _normalized_word(word: str) -> str:
    return re.sub(r"[^\w']+", "", word.casefold())


def _timed_transcript_words(segments: Sequence[dict]) -> list[dict]:
    timed_words = []
    for segment in segments:
        start = float(segment.get("start", 0.0))
        end = float(segment.get("end", start))
        items = segment.get("words")
        if not isinstance(items, list) or not items:
            items = [
                {"word": word, "start": start, "end": end}
                for word in str(segment.get("text", "")).split()
            ]
            weights = [max(1, len(item["word"])) for item in items]
            weight_total = sum(weights)
            cursor = start
            for item, weight in zip(items, weights):
                item_duration = max(0.0, end - start) * weight / max(1, weight_total)
                item["start"] = cursor
                item["end"] = cursor + item_duration
                cursor += item_duration

        for item in items:
            word_text = str(item.get("word", "")).strip()
            parts = word_text.split()
            if not parts:
                continue
            word_start = float(item.get("start", start))
            word_end = float(item.get("end", end))
            weights = [max(1, len(part)) for part in parts]
            weight_total = sum(weights)
            cursor = word_start
            for part, weight in zip(parts, weights):
                part_end = cursor + max(0.0, word_end - word_start) * (
                    weight / max(1, weight_total)
                )
                timed_words.append({
                    "text": part,
                    "normalized": _normalized_word(part),
                    "start": cursor,
                    "end": max(cursor, part_end),
                })
                cursor = part_end
    return timed_words


def _align_script_words(
    script_texts: Sequence[str],
    transcript_segments: Sequence[dict],
) -> tuple[list[str], list[dict], float] | None:
    script_words = [
        word for scene_text in script_texts for word in scene_text.split()
    ]
    transcript_words = _timed_transcript_words(transcript_segments)
    if not script_words or not transcript_words:
        return None

    script_normalized = [_normalized_word(word) for word in script_words]
    transcript_normalized = [
        word["normalized"] for word in transcript_words
    ]
    matcher = difflib.SequenceMatcher(
        None, script_normalized, transcript_normalized, autojunk=False
    )
    matched_count = sum(block.size for block in matcher.get_matching_blocks())
    ratio = matched_count / max(1, len(script_words))
    if ratio < 0.5:
        return None

    timings: list[dict | None] = [None] * len(script_words)
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            timings[block.a + offset] = transcript_words[block.b + offset]

    total_duration = max(word["end"] for word in transcript_words)
    matched_indices = [
        index for index, timing in enumerate(timings) if timing is not None
    ]
    previous_index = -1
    for next_index in matched_indices + [len(script_words)]:
        if next_index > previous_index + 1:
            gap_indices = list(range(previous_index + 1, next_index))
            left = (
                0.0 if previous_index < 0 else timings[previous_index]["end"]
            )
            right = (
                total_duration
                if next_index == len(script_words)
                else timings[next_index]["start"]
            )
            if right <= left:
                left = (
                    0.0
                    if previous_index < 0
                    else timings[previous_index]["start"]
                )
                right = (
                    total_duration
                    if next_index == len(script_words)
                    else timings[next_index]["end"]
                )
            if right <= left:
                return None
            weights = [max(1, len(script_words[index])) for index in gap_indices]
            weight_total = sum(weights)
            cursor = left
            for index, weight in zip(gap_indices, weights):
                word_end = cursor + (right - left) * weight / weight_total
                timings[index] = {
                    "start": cursor,
                    "end": word_end,
                }
                cursor = word_end
        if next_index < len(script_words):
            previous_index = next_index

    return script_words, [timing for timing in timings if timing is not None], ratio


def _script_caption_segments(
    script_texts: Sequence[str],
    script_words: Sequence[str],
    timings: Sequence[dict],
    max_words: int = CAPTION_MAX_WORDS,
) -> list[tuple[float, float, str]]:
    if max_words < 1:
        raise ValueError("max_words must be positive")

    captions = []
    cursor = 0
    for scene_text in script_texts:
        scene_words = scene_text.split()
        scene_end = cursor + len(scene_words)
        for start_index in range(cursor, scene_end, max_words):
            end_index = min(start_index + max_words, scene_end)
            start_time = max(0.0, float(timings[start_index]["start"]))
            end_time = max(start_time + 0.05, float(timings[end_index - 1]["end"]))
            captions.append((
                start_time,
                end_time,
                " ".join(script_words[start_index:end_index]),
            ))
        cursor = scene_end
    return captions


def whisper_subtitles(
    voice_path: Path,
    output_srt: Path,
    script_texts: Sequence[str] | None = None,
    log_callback: Callable[[str], None] | None = None,
) -> list[dict]:
    cache_root = configure_model_cache(log_callback)
    try:
        import whisper
    except ImportError as exc:
        raise RuntimeError("OpenAI Whisper is not installed in this runtime.") from exc

    model = whisper.load_model("base", download_root=str(cache_root / "whisper"))
    result = model.transcribe(str(voice_path), word_timestamps=True)
    segments = result["segments"]
    output_srt.parent.mkdir(parents=True, exist_ok=True)

    captions = None
    if script_texts is not None:
        try:
            aligned = _align_script_words(script_texts, segments)
            if aligned is None:
                raise ValueError(
                    "Whisper transcript did not match enough script words."
                )
            script_words, timings, ratio = aligned
            captions = _script_caption_segments(
                script_texts, script_words, timings
            )
            _log(
                log_callback,
                f"Captions: aligned script wording to Whisper timing "
                f"({ratio:.0%} word match).",
            )
        except Exception as exc:
            _log(
                log_callback,
                "WARNING: Script caption alignment failed; using Whisper "
                f"transcript wording. Original error: {exc}",
            )

    if captions is None:
        captions = split_caption_segments(segments)

    lines = []
    for index, (start, end, text) in enumerate(captions, 1):
        lines.extend([
            str(index),
            f"{format_timestamp(start)} --> {format_timestamp(end)}",
            text,
            "",
        ])
    output_srt.write_text("\n".join(lines), encoding="utf-8")
    return segments


def split_caption_segments(
    segments: Iterable[dict],
    max_words: int = CAPTION_MAX_WORDS,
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


def scene_cut_times(
    scene_texts: Sequence[str],
    total_duration: float,
    transcript_segments: Sequence[dict] | None = None,
    log_callback: Callable[[str], None] | None = None,
) -> list[float]:
    fallback_durations = allocate_scene_durations(scene_texts, total_duration)
    fallback_cuts = [0.0]
    for duration in fallback_durations:
        fallback_cuts.append(fallback_cuts[-1] + duration)
    _log(
        log_callback,
        "Scene cuts (word-count proportional): "
        + ", ".join(f"{cut:.2f}s" for cut in fallback_cuts),
    )
    if not scene_texts:
        _log(log_callback, "Scene cuts selected: none.")
        return []

    transcript_words = _timed_transcript_words(transcript_segments or [])
    matched_cuts = [0.0]
    matched_word_index = -1
    match_count = 0
    for scene_text in scene_texts[1:]:
        target = [
            word for word in (
                _normalized_word(token) for token in scene_text.split()
            ) if word
        ][:5]
        best_index = None
        best_score = 0.0
        best_window_size = 0
        min_window = max(1, len(target) - 1)
        max_window = min(len(target) + 1, 8)
        for index in range(matched_word_index + 1, len(transcript_words)):
            for window_size in range(min_window, max_window + 1):
                window = transcript_words[index:index + window_size]
                if len(window) != window_size:
                    continue
                score = difflib.SequenceMatcher(
                    None,
                    target,
                    [word["normalized"] for word in window],
                    autojunk=False,
                ).ratio()
                if score > best_score:
                    best_index = index
                    best_score = score
                    best_window_size = window_size
        if best_index is None or best_score < 0.6:
            break
        matched_word_index = best_index + best_window_size - 1
        match_count += 1
        matched_cuts.append(
            min(total_duration, max(0.0, transcript_words[best_index]["start"]))
        )

    all_boundaries_matched = match_count == len(scene_texts) - 1
    if all_boundaries_matched:
        matched_cuts.append(total_duration)
        _log(
            log_callback,
            "Scene cuts (Whisper fuzzy matches): "
            + ", ".join(f"{cut:.2f}s" for cut in matched_cuts),
        )
        matched_durations = [
            end - start for start, end in zip(matched_cuts, matched_cuts[1:])
        ]
        if all(duration >= 2.0 for duration in matched_durations):
            _log(log_callback, "Scene cuts selected: Whisper fuzzy matches.")
            return matched_cuts
        _log(
            log_callback,
            "WARNING: Whisper scene cuts violate the 2-second minimum; "
            "using word-count proportional timing.",
        )
    else:
        partial = matched_cuts + [total_duration]
        _log(
            log_callback,
            "Scene cuts (Whisper fuzzy matches): unavailable for all scenes; "
            + ", ".join(f"{cut:.2f}s" for cut in partial),
        )
        _log(
            log_callback,
            "WARNING: Could not match every scene start to Whisper words; "
            "using word-count proportional timing.",
        )
    _log(log_callback, "Scene cuts selected: word-count proportional.")
    return fallback_cuts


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


def _probe_video(path: Path) -> dict:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries",
            "stream=avg_frame_rate,duration,nb_read_frames,nb_frames",
            "-show_entries", "format=duration", "-of", "json", str(path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ffprobe exited with code {result.returncode}: "
            f"{(result.stderr or result.stdout).strip()}"
        )
    data = json.loads(result.stdout)
    stream = (data.get("streams") or [{}])[0]
    raw_rate = str(stream.get("avg_frame_rate", "0/1"))
    numerator, denominator = raw_rate.split("/", 1)
    fps = float(numerator) / max(float(denominator), 1.0)
    frames = stream.get("nb_read_frames") or stream.get("nb_frames")
    duration = stream.get("duration") or data.get("format", {}).get("duration")
    return {
        "frames": int(frames) if frames and frames != "N/A" else 0,
        "fps": fps,
        "duration": float(duration) if duration else 0.0,
    }


def measure_motion_percentage(
    path: Path,
    start: float = 0.0,
    duration: float | None = None,
) -> float:
    command = ["ffmpeg", "-v", "error"]
    if start > 0:
        command.extend(["-ss", f"{start:.6f}"])
    command.extend(["-i", str(path)])
    if duration is not None:
        command.extend(["-t", f"{duration:.6f}"])
    command.extend(["-map", "0:v:0", "-f", "framemd5", "-"])
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg motion check exited with code {result.returncode}: "
            f"{(result.stderr or result.stdout).strip()}"
        )
    hashes = [
        line.rsplit(",", 1)[-1].strip()
        for line in result.stdout.splitlines()
        if line.strip() and not line.lstrip().startswith("#") and "," in line
    ]
    if len(hashes) < 2:
        raise RuntimeError("Motion check needs at least two decoded video frames.")
    changed = sum(
        previous != current
        for previous, current in zip(hashes, hashes[1:])
    )
    return changed * 100.0 / (len(hashes) - 1)


def _log_loudness(
    result: subprocess.CompletedProcess | None,
    target_lufs: float,
    log_callback: Callable[[str], None] | None,
) -> None:
    stderr = getattr(result, "stderr", "") or ""
    decoder = json.JSONDecoder()
    measurement = None
    for match in re.finditer(r'\{\s*"input_i"\s*:', stderr):
        try:
            measurement, _ = decoder.raw_decode(stderr[match.start():])
            break
        except json.JSONDecodeError:
            continue
    if measurement is None:
        _log(
            log_callback,
            "WARNING: FFmpeg did not return loudnorm measurement data.",
        )
        return
    _log(
        log_callback,
        "Audio loudness: "
        f"input {measurement.get('input_i', 'unknown')} LUFS; "
        f"output {measurement.get('output_i', 'unknown')} LUFS; "
        f"target {target_lufs:.1f} LUFS.",
    )


def _escape_drawtext(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("'", "\\'")
        .replace(":", "\\:")
        .replace("%", "\\%")
    )


def _drawtext_font_path() -> Path | None:
    windows_root = Path(os.environ.get("WINDIR", "C:/Windows"))
    candidates = [
        windows_root / "Fonts" / "arial.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    ]
    return next((path for path in candidates if path.is_file()), None)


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
    scene_modes: Sequence[str] | None = None,
    transcript_segments: Sequence[dict] | None = None,
    target_lufs: float | None = None,
    music_paths: Sequence[Path] | None = None,
    sfx_paths: Sequence[Path] | None = None,
    log_callback: Callable[[str], None] | None = None,
) -> None:
    render_started = time.perf_counter()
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
    video_paths = video_paths or {}
    if scene_modes is None:
        scene_modes = [
            SCENE_MODE_IMAGE_TO_VIDEO
            if scene_id in video_paths and Path(video_paths[scene_id]).is_file()
            else SCENE_MODE_STILL
            for scene_id in scene_ids
        ]
    if len(scene_modes) != len(image_paths):
        raise ValueError("Scene mode count must match the keyframe count.")
    invalid_modes = [mode for mode in scene_modes if mode not in _SCENE_MODES]
    if invalid_modes:
        raise ValueError(f"Unsupported scene video mode(s): {invalid_modes}")
    missing_clips = [
        scene_id for scene_id, mode in zip(scene_ids, scene_modes)
        if mode != SCENE_MODE_STILL
        and not Path(video_paths.get(scene_id, "")).is_file()
    ]
    if missing_clips:
        raise FileNotFoundError(
            "Generated video clip missing for scene(s): "
            + ", ".join(str(scene_id) for scene_id in missing_clips)
        )

    normalized_voice = (
        voice_path
        if voice_path.name == "voice-normalized.wav"
        else normalize_voice(voice_path)
    )
    voice_duration = probe_duration(normalized_voice)
    cuts = scene_cut_times(
        scene_texts, voice_duration, transcript_segments, log_callback
    )
    scene_durations = [
        end - start for start, end in zip(cuts, cuts[1:])
    ]
    if not scene_durations:
        raise ValueError("At least one scene is required.")
    segment_durations = [
        duration + (XFADE_DURATION if index < len(scene_durations) - 1 else 0.0)
        for index, duration in enumerate(scene_durations)
    ]
    output.parent.mkdir(parents=True, exist_ok=True)

    target_lufs = (
        float(target_lufs)
        if target_lufs is not None
        else float(getattr(config, "target_lufs", -14.0))
    )
    if not math.isfinite(target_lufs) or not -30.0 <= target_lufs <= -5.0:
        raise ValueError("Target loudness must be between -30 and -5 LUFS.")

    command = ["ffmpeg", "-y", "-nostdin"]
    clip_stats: dict[int, dict] = {}
    for index, image_path in enumerate(image_paths):
        scene_id = scene_ids[index]
        if scene_modes[index] != SCENE_MODE_STILL:
            clip = Path(video_paths[scene_id])
            command.extend(["-i", str(clip)])
            try:
                clip_stats[scene_id] = _probe_video(clip)
                clip_stats[scene_id]["motion"] = measure_motion_percentage(clip)
            except Exception as exc:
                _log(
                    log_callback,
                    f"WARNING: Could not inspect clip for scene {scene_id}. "
                    f"Original error: {exc}",
                )
        else:
            command.extend([
                "-loop", "1",
                "-framerate", str(config.fps),
                "-t", f"{segment_durations[index]:.6f}",
                "-i", str(image_path),
            ])

    voice_input_index = len(image_paths)
    command.extend(["-i", str(normalized_voice)])
    music_paths = [Path(path) for path in (music_paths or [])]
    sfx_paths = [Path(path) for path in (sfx_paths or [])]
    for path in music_paths + sfx_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Audio mix input not found: {path}")
        command.extend(["-i", str(path)])

    filters = []
    fps = int(config.fps)
    frame_width, frame_height = int(config.width), int(config.height)
    for index, scene_id in enumerate(scene_ids):
        scene_duration = segment_durations[index]
        frame_count = max(1, math.ceil(scene_duration * fps))
        video_filter = (
            f"[{index}:v]fps={fps},"
            f"scale={frame_width}:{frame_height}:"
            "force_original_aspect_ratio=increase,"
            f"crop={frame_width}:{frame_height},"
        )
        if scene_modes[index] != SCENE_MODE_STILL:
            video_filter += (
                f"tpad=stop_mode=clone:stop_duration={scene_duration:.6f},"
                f"trim=duration={scene_duration:.6f},"
                "setpts=PTS-STARTPTS,"
            )
        video_filter += (
            f"zoompan=z='min(1+0.12*on/{frame_count},1.12)':"
            f"x='(iw-iw/zoom)*(0.5+0.08*sin(on*6.28318530718/{frame_count}))':"
            f"y='(ih-ih/zoom)*(0.5+0.05*cos(on*6.28318530718/{frame_count}))':"
            f"d=1:s={frame_width}x{frame_height}:fps={fps},"
            f"trim=duration={scene_duration:.6f},"
            "setpts=PTS-STARTPTS,format=yuv420p,settb=AVTB"
            f"[v{index}]"
        )
        filters.append(video_filter)

    if len(image_paths) == 1:
        filters.append("[v0]null[vbase]")
    else:
        current_video = "[v0]"
        elapsed = scene_durations[0]
        for index in range(1, len(image_paths)):
            output_label = f"xfade{index}"
            filters.append(
                f"{current_video}[v{index}]"
                f"xfade=transition=fade:duration={XFADE_DURATION:.3f}:"
                f"offset={elapsed:.6f}[{output_label}]"
            )
            current_video = f"[{output_label}]"
            elapsed += scene_durations[index]
        filters.append(f"{current_video}null[vbase]")

    video_input = "[vbase]"
    if title.strip():
        font_path = _drawtext_font_path()
        if font_path is None:
            raise FileNotFoundError(
                "Could not find a TrueType font for the video title. "
                "Install DejaVu Sans or Liberation Sans, or provide Arial."
            )
        font_file = _escape_drawtext(font_path.as_posix())
        title_end = min(4.0, voice_duration)
        fade_out_start = max(0.0, title_end - 0.3)
        fade_out_duration = max(0.01, title_end - fade_out_start)
        alpha = (
            "if(lt(t,0.3),t/0.3,"
            f"if(gt(t,{fade_out_start:.3f}),"
            f"({title_end:.3f}-t)/{fade_out_duration:.3f},1))"
        )
        filters.append(
            f"{video_input}drawtext=fontfile='{font_file}':"
            f"text='{_escape_drawtext(title.strip())}':"
            "fontcolor=white:fontsize=56:"
            "box=1:boxcolor=black@0.45:x=(w-text_w)/2:y=h*0.12:"
            f"alpha='{alpha}':enable='lt(t,4)'[vtitle]"
        )
        video_input = "[vtitle]"
    if subtitle_path and subtitle_path.exists():
        subtitle_file = subtitle_path.resolve().as_posix().replace(":", "\\:")
        filters.append(
            f"{video_input}subtitles='{subtitle_file}':"
            "force_style='FontSize=24,PrimaryColour=&HFFFFFF,"
            "OutlineColour=&H000000,BorderStyle=1,Outline=2'[vout]"
        )
    else:
        filters.append(f"{video_input}null[vout]")

    audio_labels = []
    audio_index = voice_input_index
    filters.append(f"[{audio_index}:a]volume=1[voice_mix]")
    audio_labels.append("[voice_mix]")
    audio_index += 1
    for index in range(len(music_paths)):
        label = f"music_mix{index}"
        filters.append(f"[{audio_index}:a]volume=0.12[{label}]")
        audio_labels.append(f"[{label}]")
        audio_index += 1
    for index in range(len(sfx_paths)):
        label = f"sfx_mix{index}"
        filters.append(f"[{audio_index}:a]volume=0.75[{label}]")
        audio_labels.append(f"[{label}]")
        audio_index += 1
    if len(audio_labels) == 1:
        filters.append(
            f"{audio_labels[0]}loudnorm=I={target_lufs:.1f}:"
            "TP=-1.5:LRA=11:print_format=json[aout]"
        )
    else:
        filters.append(
            f"{''.join(audio_labels)}amix=inputs={len(audio_labels)}:"
            "duration=first:dropout_transition=0.2,"
            f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11:"
            "print_format=json[aout]"
        )

    command.extend([
        "-filter_complex", ";".join(filters),
        "-map", "[vout]",
        "-map", "[aout]",
        "-t", f"{voice_duration:.6f}",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(output),
    ])
    _log(
        log_callback,
        "Audio mix: voice + optional music/SFX inputs; loudnorm target "
        f"{target_lufs:.1f} LUFS.",
    )
    process = _run(command)
    _log_loudness(process, target_lufs, log_callback)

    for index, scene_id in enumerate(scene_ids):
        source_clip = clip_stats.get(scene_id)
        clip_summary = "none (still mode)"
        if source_clip:
            clip_summary = (
                f"{source_clip['frames']} frames @ {source_clip['fps']:.2f} fps, "
                f"{source_clip['duration']:.2f}s; source motion "
                f"{source_clip.get('motion', 0.0):.1f}%"
            )
        try:
            rendered_motion = measure_motion_percentage(
                output, cuts[index], scene_durations[index]
            )
            motion_summary = f"{rendered_motion:.1f}%"
        except Exception as exc:
            motion_summary = "unavailable"
            _log(
                log_callback,
                f"WARNING: Motion check failed for scene {scene_id}. "
                f"Original error: {exc}",
            )
        _log(
            log_callback,
            f"RENDER SUMMARY scene {scene_id}: mode={scene_modes[index]}; "
            f"clip={clip_summary}; rendered frames changed={motion_summary}.",
        )
    _log(
        log_callback,
        f"RENDER SUMMARY: assembly and diagnostics took "
        f"{time.perf_counter() - render_started:.1f}s.",
    )
