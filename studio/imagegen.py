from pathlib import Path
from typing import Any

from .config import configure_model_cache


class ImageGenerator:
    def __init__(self, config: Any):
        self.config = config
        self.pipe = None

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
        else:
            model_id = "stabilityai/stable-diffusion-xl-base-1.0"

        dtype = torch.float16
        self.pipe = DiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
            use_safetensors=True,
            cache_dir=str(cache_root / "hub"),
        )
        self.pipe.enable_model_cpu_offload()

    def generate(self, scene: dict) -> Path:
        if self.pipe is None:
            self.load()

        import torch

        image_dir = self.config.project_root / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        output = image_dir / f"scene-{scene['id']:03d}.png"

        generator = torch.Generator(device="cuda").manual_seed(scene["seed"])
        image = self.pipe(
            prompt=scene["prompt"],
            negative_prompt=scene["negative_prompt"],
            width=self.config.width,
            height=self.config.height,
            num_inference_steps=self.config.steps,
            guidance_scale=self.config.guidance,
            generator=generator,
        ).images[0]
        image.save(output)
        return output
