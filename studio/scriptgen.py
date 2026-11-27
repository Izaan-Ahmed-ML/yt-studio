from __future__ import annotations

import json
import re
from urllib.request import Request, urlopen
from typing import Callable


def split_scenes(
    script: str,
    max_chars: int = 240,
    max_sentences: int = 2,
) -> list[dict]:
    """Split prose into short visual beats, usually one or two sentences each."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    if max_sentences < 1:
        raise ValueError("max_sentences must be positive")

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", script.strip()) if p.strip()]
    if not paragraphs:
        return []

    scenes = []
    index = 1
    for paragraph in paragraphs:
        sentences = re.findall(r"[^.!?]+(?:[.!?]+|$)", paragraph)
        chunk = ""
        sentence_count = 0
        for sentence in sentences:
            sentence = sentence.strip()
            words = sentence.split()
            pieces = []
            piece = ""
            for word in words:
                candidate_piece = f"{piece} {word}".strip()
                if piece and len(candidate_piece) > max_chars:
                    pieces.append(piece)
                    piece = word
                else:
                    piece = candidate_piece
            if piece:
                pieces.append(piece)

            for piece in pieces:
                candidate = f"{chunk} {piece}".strip()
                if chunk and (
                    len(candidate) > max_chars
                    or sentence_count >= max_sentences
                    or len(pieces) > 1
                ):
                    scenes.append(make_scene(index, chunk))
                    index += 1
                    chunk = ""
                    sentence_count = 0
                chunk = f"{chunk} {piece}".strip()
                sentence_count += 1
                if len(pieces) > 1:
                    scenes.append(make_scene(index, chunk))
                    index += 1
                    chunk = ""
                    sentence_count = 0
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


def rewrite_prompts_with_gemini(
    scenes: list[dict],
    look: str,
    api_key: str,
    log_callback: Callable[[str], None] | None = None,
) -> list[str]:
    fallback = [build_prompt(scene, look) for scene in scenes]
    key = api_key.strip()
    if not key:
        return fallback

    payload = {
        "contents": [{
            "parts": [{
                "text": (
                    "Rewrite each narration scene as one concise visual image "
                    "generation prompt for a cinematic video keyframe. Describe "
                    "visible subjects, setting, composition, and lighting. Do "
                    "not include narration, text, captions, or explanations. "
                    "Return only JSON with a prompts array, in the same order "
                    f"as the scenes. Visual style: {look}. Scenes: "
                    + json.dumps([
                        {"id": scene["id"], "text": scene["text"]}
                        for scene in scenes
                    ], ensure_ascii=False)
                )
            }]
        }],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    request = Request(
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.0-flash:generateContent",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": key,
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=30) as response:
            response_data = json.loads(response.read().decode("utf-8"))
        generated_text = response_data["candidates"][0]["content"]["parts"][0]["text"]
        result = json.loads(generated_text)
        prompts = result.get("prompts") if isinstance(result, dict) else None
        if (
            not isinstance(prompts, list)
            or len(prompts) != len(scenes)
            or any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts)
        ):
            raise ValueError("Gemini returned an invalid prompts array.")
        return [prompt.strip() for prompt in prompts]
    except Exception as exc:
        if log_callback is not None:
            detail = str(exc).replace(key, "[REDACTED]")
            log_callback(
                "Gemini prompt rewrite failed; using the default prompts. "
                f"Original error: {detail}"
            )
        return fallback
