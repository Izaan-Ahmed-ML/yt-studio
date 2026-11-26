from pathlib import Path
from typing import Any


def generate_clip(scene: dict, config: Any) -> Path:
    """Placeholder for the Wan backend.

    The notebook can install and swap this backend without changing assembly.
    """
    raise NotImplementedError(
        "Wan clip generation is reserved for the first GPU integration pass. "
        "Generate keyframes first, then enable one scene."
    )
