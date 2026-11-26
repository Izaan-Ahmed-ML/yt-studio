from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Iterable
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
    for i, segment in enumerate(result["segments"], 1):
        start = format_timestamp(segment["start"])
        end = format_timestamp(segment["end"])
        text = segment["text"].strip()
        lines.extend([str(i), f"{start} --> {end}", text, ""])
    output_srt.write_text("\n".join(lines), encoding="utf-8")


def format_timestamp(seconds: float) -> str:
    millis = int(round(seconds * 1000))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def render_slideshow(
    image_paths: Iterable[Path],
    voice_path: Path,
    output: Path,
    config,
    subtitle_path: Path | None = None,
    title: str = "",
    video_paths: dict[int, Path] | None = None,
) -> None:
    if not voice_path.exists():
        raise FileNotFoundError(f"Voice recording not found: {voice_path}")
    image_paths = [Path(path) for path in image_paths]
    if not image_paths:
        raise ValueError("At least one keyframe is required")

    normalized_voice = (
        voice_path
        if voice_path.name == "voice-normalized.wav"
        else normalize_voice(voice_path)
    )
    voice_duration = probe_duration(normalized_voice)
    scene_duration = voice_duration / len(image_paths)
    output.parent.mkdir(parents=True, exist_ok=True)

    video_paths = video_paths or {}
    command = ["ffmpeg", "-y", "-nostdin"]
    for index, image_path in enumerate(image_paths, 1):
        clip = video_paths.get(index)
        if clip and clip.exists():
            command.extend(["-i", str(clip)])
        else:
            command.extend([
                "-loop", "1",
                "-framerate", str(config.fps),
                "-t", f"{scene_duration:.6f}",
                "-i", str(image_path),
            ])
    command.extend(["-i", str(normalized_voice)])

    filters = []
    for index in range(len(image_paths)):
        video_filter = (
            f"[{index}:v]"
            f"scale={config.width}:{config.height}:force_original_aspect_ratio=increase,"
            f"crop={config.width}:{config.height},fps={config.fps},"
        )
        if index + 1 in video_paths and video_paths[index + 1].exists():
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
            "box=1:boxcolor=black@0.45:x=(w-text_w)/2:y=h*0.12[vtitle]"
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
