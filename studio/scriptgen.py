from __future__ import annotations

import json
import os
import re
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from typing import Callable

from .config import GEMINI_MODEL, SCENE_MODE_STILL


class _GeminiRequiredError(RuntimeError):
    pass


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
        "video_mode": SCENE_MODE_STILL,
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
    script: str | None = None,
    required: bool = True,
) -> list[str]:
    fallback = [build_prompt(scene, look) for scene in scenes]
    key = api_key.strip()

    def log(message: str) -> None:
        if log_callback is not None:
            safe_message = (
                message.replace(key, "[REDACTED]") if key else message
            )
            log_callback(safe_message)

    if not key:
        message = "GEMINI: API key is required; scene processing cannot continue."
        log(message)
        if required:
            raise ValueError("A Gemini API key is required to continue.")
        return fallback

    def send(request: Request) -> tuple[int, str]:
        try:
            with urlopen(request, timeout=30) as response:
                status = getattr(response, "status", None)
                if status is None:
                    status = response.getcode()
                body = response.read().decode("utf-8", errors="replace")
                return status, body
        except HTTPError as exc:
            return exc.code, exc.read().decode("utf-8", errors="replace")

    def log_available_models() -> None:
        request = Request(
            "https://generativelanguage.googleapis.com/v1beta/models",
            headers={"x-goog-api-key": key},
            method="GET",
        )
        try:
            status, body = send(request)
            if status != 200:
                log(
                    "Gemini model listing HTTP "
                    f"{status}: {body}"
                )
                return
            models = json.loads(body).get("models", [])
            model_ids = [
                model["name"] for model in models
                if "generateContent" in model.get(
                    "supportedGenerationMethods", []
                )
                and "flash" in model.get("name", "").lower()
            ]
            log(
                "Available flash models supporting generateContent: "
                + (", ".join(model_ids) if model_ids else "none found")
            )
        except Exception as exc:
            log(f"Could not list Gemini models: {exc}")

    source_script = script if script is not None else "\n".join(
        scene["text"] for scene in scenes
    )
    prompt_text = (
        f"Create exactly {len(scenes)} short visual prompts, one per scene, "
        "in the same order. Return only a JSON array of strings, not an object. "
        "Each prompt must be at most 40 words and describe a visual direction "
        "for an image keyframe. Include no on-screen text, real people's "
        "names, logos, narration, captions, or explanations.\n"
        f"Chosen style: {look}\n"
        f"Full script:\n{source_script}\n"
        "Scene list in order:\n"
        + json.dumps([
            {"id": scene["id"], "text": scene["text"]}
            for scene in scenes
        ], ensure_ascii=False)
    )
    model = os.environ.get("STUDIO_GEMINI_MODEL", GEMINI_MODEL).strip()
    if not model:
        model = GEMINI_MODEL
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent"
    )
    try:
        for attempt in range(2):
            retry_text = ""
            if attempt:
                retry_text = (
                    f"\nCorrection: return exactly {len(scenes)} strings, "
                    "one for each scene, in a JSON array."
                )
            payload = {
                "contents": [{
                    "role": "user",
                    "parts": [{"text": prompt_text + retry_text}],
                }],
                "generationConfig": {"responseMimeType": "application/json"},
            }
            request = Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": key,
                },
                method="POST",
            )
            status, body = send(request)
            if status != 200:
                message = (
                    f"GEMINI: prompt request HTTP {status}: "
                    f"{body.replace(key, '[REDACTED]')}"
                )
                if status == 429:
                    message += "; rate limit or quota reached"
                if required:
                    message += "; Gemini is required, so processing stopped"
                else:
                    message += "; using default prompts"
                log(message)
                if status == 404:
                    log_available_models()
                if required:
                    raise _GeminiRequiredError(
                        f"Gemini prompt request failed with HTTP {status}: "
                        f"{body.replace(key, '[REDACTED]')}"
                    )
                return fallback

            response_data = json.loads(body)
            generated_text = response_data["candidates"][0]["content"][
                "parts"
            ][0]["text"]
            prompts = json.loads(generated_text)
            if not isinstance(prompts, list):
                raise ValueError("Gemini response must be a JSON array.")
            if len(prompts) != len(scenes):
                if attempt == 0:
                    log(
                        f"Gemini returned {len(prompts)} prompts for "
                        f"{len(scenes)} scenes; retrying once."
                    )
                    continue
                message = (
                    f"GEMINI: Gemini returned {len(prompts)} prompts for "
                    f"{len(scenes)} scenes after retry"
                )
                if required:
                    message += "; Gemini is required, so processing stopped."
                    log(message)
                    raise _GeminiRequiredError(message)
                log(message + "; using default prompts.")
                return fallback
            if any(
                not isinstance(prompt, str)
                or not prompt.strip()
                or len(prompt.split()) > 40
                for prompt in prompts
            ):
                raise ValueError(
                    "Gemini returned an empty or over-40-word visual prompt."
                )
            log(
                f"GEMINI: Connected; rewrote visual prompts for {len(scenes)} "
                "scenes. Prompts are ready for model input."
            )
            return [prompt.strip() for prompt in prompts]
    except _GeminiRequiredError:
        raise
    except Exception as exc:
        safe_error = str(exc).replace(key, "[REDACTED]")
        if required:
            log(
                "GEMINI: Prompt rewrite failed; processing stopped. "
                f"Original error: {safe_error}"
            )
            raise RuntimeError(
                "Gemini prompt rewrite failed; processing cannot continue. "
                f"Original error: {safe_error}"
            ) from exc
        log(
            "GEMINI: Prompt rewrite failed; using the default prompts. "
            f"Original error: {safe_error}"
        )
    return fallback
