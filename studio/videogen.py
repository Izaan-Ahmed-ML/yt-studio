from pathlib import Path
from typing import Any


class WanVideoGenerator:
    model_id = "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"

    def __init__(self, config: Any):
        self.config = config
        self.pipeline = None

    def load(self) -> None:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Wan video generation requires a CUDA GPU runtime.")
        if torch.cuda.device_count() < 2:
            raise RuntimeError(
                "The Kaggle Wan setup expects two visible GPUs so Diffusers can "
                "balance components across them."
            )

        try:
            from diffusers import WanImageToVideoPipeline
            from diffusers.quantizers import PipelineQuantizationConfig
        except ImportError as exc:
            raise RuntimeError(
                "Wan image-to-video needs a recent Diffusers install and "
                "bitsandbytes. Rerun the notebook dependency cell."
            ) from exc

        quantization_config = PipelineQuantizationConfig(
            quant_backend="bitsandbytes_4bit",
            quant_kwargs={
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_compute_dtype": torch.float16,
            },
            components_to_quantize=["transformer"],
        )
        max_memory = {
            device: f"{max(1, int(torch.cuda.get_device_properties(device).total_memory / 1024**3) - 2)}GiB"
            for device in range(torch.cuda.device_count())
        }

        self.pipeline = WanImageToVideoPipeline.from_pretrained(
            self.model_id,
            torch_dtype=torch.float16,
            quantization_config=quantization_config,
            device_map="balanced",
            max_memory=max_memory,
        )
        self.pipeline.enable_vae_slicing()
        self.pipeline.enable_vae_tiling()

    def generate(self, scene: dict, keyframe: Path) -> Path:
        if not keyframe.exists():
            raise FileNotFoundError(f"Scene keyframe not found: {keyframe}")
        if self.pipeline is None:
            self.load()

        import torch
        from PIL import Image, ImageOps
        from diffusers.utils import export_to_video

        if self.config.aspect == "9:16":
            size = (480, 832)
        else:
            size = (832, 480)

        with Image.open(keyframe) as source:
            image = ImageOps.fit(source.convert("RGB"), size, method=Image.Resampling.LANCZOS)

        generator_device = getattr(
            self.pipeline, "_execution_device", torch.device("cuda:0")
        )
        prompt = (
            f"{scene['prompt']}. Animate the scene continuously: "
            "natural subject and environmental movement, subtle cinematic camera "
            "motion, coherent action throughout, preserve the keyframe's subject "
            "and visual style. No cuts, no text, no subtitles."
        )
        result = self.pipeline(
            image=image,
            prompt=prompt,
            negative_prompt=(
                "static image, frozen motion, flicker, jitter, scene cuts, "
                "text, subtitles, watermark, distorted anatomy, blurry"
            ),
            height=size[1],
            width=size[0],
            num_frames=self.config.video_frames,
            num_inference_steps=self.config.video_steps,
            guidance_scale=5.0,
            generator=torch.Generator(device=generator_device).manual_seed(scene["seed"]),
        )

        output = self.config.project_root / "clips" / f"scene-{scene['id']:03d}.mp4"
        output.parent.mkdir(parents=True, exist_ok=True)
        export_to_video(result.frames[0], str(output), fps=self.config.video_fps)
        return output
