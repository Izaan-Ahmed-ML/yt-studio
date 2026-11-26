from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Iterable


def _run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def probe_duration(path: Path) -> float:
    command = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ]
    return float(subprocess.check_output(command, text=True).strip())


def whisper_subtitles(voice_path: Path, output_srt: Path) -> None:
    try:
        import whisper
    except ImportError as exc:
        raise RuntimeError("OpenAI Whisper is not installed in this runtime.") from exc

    model = whisper.load_model("base")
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
) -> None:
    if not voice_path.exists():
        raise FileNotFoundError(f"Voice recording not found: {voice_path}")
    image_paths = [Path(path) for path in image_paths]
    if not image_paths:
        raise ValueError("At least one keyframe is required")

    voice_duration = probe_duration(voice_path)
    scene_duration = voice_duration / len(image_paths)
    output.parent.mkdir(parents=True, exist_ok=True)

    concat = output.parent / "images.txt"
    concat.write_text(
        "".join(f"file '{path.as_posix()}'\nduration {scene_duration:.6f}\n" for path in image_paths),
        encoding="utf-8",
    )

    vf = [
        f"scale={config.width}:{config.height}:force_original_aspect_ratio=increase",
        f"crop={config.width}:{config.height}",
        "fps={}".format(config.fps),
        "format=yuv420p",
    ]
    if title:
        escaped = title.replace("'", "\\'")
        vf.append(
            "drawtext=text='{}':fontcolor=white:fontsize=56:"
            "box=1:boxcolor=black@0.45:x=(w-text_w)/2:y=h*0.12".format(escaped)
        )
    if subtitle_path and subtitle_path.exists():
        vf.append(
            "subtitles={}:force_style='FontSize=24,PrimaryColour=&HFFFFFF,"
            "OutlineColour=&H000000,BorderStyle=1,Outline=2'".format(
                subtitle_path.as_posix().replace(":", "\\:")
            )
        )

    command = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0", "-i", str(concat),
        "-i", str(voice_path),
        "-vf", ",".join(vf),
        "-t", f"{voice_duration:.6f}",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(output),
    ]
    _run(command)
