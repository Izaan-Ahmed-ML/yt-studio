import re
from typing import Iterable


def split_scenes(script: str, max_chars: int = 600) -> list[dict]:
    """Split prose into durable scene records."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", script.strip()) if p.strip()]
    if not paragraphs:
        return []

    scenes = []
    index = 1
    for paragraph in paragraphs:
        sentences = re.findall(r"[^.!?]+(?:[.!?]+|$)", paragraph)
        chunk = ""
        for sentence in sentences:
            candidate = f"{chunk} {sentence}".strip()
            if chunk and len(candidate) > max_chars:
                scenes.append(make_scene(index, chunk))
                index += 1
                chunk = sentence.strip()
            else:
                chunk = candidate
        if chunk:
            scenes.append(make_scene(index, chunk))
            index += 1
    return scenes


def make_scene(index: int, text: str) -> dict:
    return {
        "id": index,
        "text": text.strip(),
        "prompt": "",
        "negative_prompt": "text, logos, watermark, frame, collage, duplicate subjects",
        "clip": False,
        "seed": 42 + index * 100,
    }


def build_prompt(scene: dict, look: str) -> str:
    text = scene["text"]
    return (
        f"{look}, editorial establishing shot, {text[:420]}. "
        "Clear subject separation, natural details, coherent composition, "
        "high visual quality, no on-screen text"
    )
