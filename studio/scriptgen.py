import re
from typing import Iterable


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
