import gc
from io import BytesIO
from pathlib import Path
from typing import Any

from .config import configure_model_cache


def release_gpu_memory() -> None:
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def create_thumbnail(image_path: Path, size: tuple[int, int] = (240, 135)) -> bytes:
    from PIL import Image

    with Image.open(image_path) as source:
        thumbnail = source.convert("RGB")
        thumbnail.thumbnail(size, Image.Resampling.LANCZOS)
        buffer = BytesIO()
        thumbnail.save(buffer, format="JPEG", quality=72)
    return buffer.getvalue()


class ImageGenerator:
    def __init__(self, config: Any):
        self.config = config
        self.pipe = None

    def generation_settings(self) -> tuple[int, float]:
        if self.config.image_model == "z-image":
            # Z-Image Turbo model card: 9 steps (8 DiT forwards), CFG 0.
            # https://huggingface.co/Tongyi-MAI/Z-Image-Turbo
            return 9, 0.0
        return self.config.steps, self.config.guidance

    def load(self) -> None:
        cache_root = configure_model_cache()
        try:
            import torch
            from diffusers import DiffusionPipeline
        except ImportError as exc:
            raise RuntimeError(
                "GPU image dependencies are missing. Run the notebook setup cell."
            ) from exc

        if self.config.image_model == "z-image":
            model_id = "Tongyi-MAI/Z-Image-Turbo"
            variant = None
        elif self.config.image_model == "ssd-1b":
            model_id = "segmind/SSD-1B"
            variant = "fp16"
        elif self.config.image_model == "sdxl":
            model_id = "stabilityai/stable-diffusion-xl-base-1.0"
            variant = None
        else:
            raise ValueError(f"Unsupported image model: {self.config.image_model}")

        load_options = {
            "torch_dtype": torch.float16,
            "use_safetensors": True,
            "cache_dir": str(cache_root / "hub"),
        }
        if variant:
            load_options["variant"] = variant

        self.pipe = DiffusionPipeline.from_pretrained(model_id, **load_options)
        self.pipe.enable_model_cpu_offload()

    def generate(self, scene: dict) -> Path:
        if self.pipe is None:
            self.load()

        import torch

        image_dir = self.config.project_root / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        output = image_dir / f"scene-{scene['id']:03d}.png"
        steps, guidance = self.generation_settings()

        generator = torch.Generator(device="cuda").manual_seed(scene["seed"])
        image = self.pipe(
            prompt=scene["prompt"],
            negative_prompt=scene["negative_prompt"],
            width=self.config.width,
            height=self.config.height,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=generator,
        ).images[0]
        image.save(output)
        return output

    def unload(self) -> None:
        pipeline = self.pipe
        self.pipe = None
        del pipeline
        release_gpu_memory()
