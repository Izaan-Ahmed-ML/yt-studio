from __future__ import annotations

import argparse
import copy
import gc
import json
from pathlib import Path
import sys
import types


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    parser.add_argument("--runtime-root", required=True)
    parser.add_argument("--embedding-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Wan2.2 prompt encoding requires CUDA.")
    torch.cuda.set_device(0)

    runtime_root = Path(args.runtime_root)
    sys.path.insert(0, str(runtime_root))
    wan_package = types.ModuleType("wan")
    wan_package.__path__ = [str(runtime_root / "wan")]
    wan_package.__package__ = "wan"
    sys.modules["wan"] = wan_package

    from wan.configs import WAN_CONFIGS
    from wan.modules.t5 import T5EncoderModel

    request = json.loads(Path(args.request).read_text(encoding="utf-8"))
    config = copy.deepcopy(WAN_CONFIGS["ti2v-5B"])
    config.t5_dtype = torch.float16
    encoder = T5EncoderModel(
        text_len=config.text_len,
        dtype=torch.float16,
        device=torch.device("cpu"),
        checkpoint_path=str(
            Path(request["model_dir"]) / config.t5_checkpoint
        ),
        tokenizer_path=str(
            Path(request["model_dir"]) / config.t5_tokenizer
        ),
    )
    device = torch.device("cuda:0")
    encoder.model.to(device)
    negative_prompt = config.sample_neg_prompt
    embedding_dir = Path(args.embedding_dir)
    embedding_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for scene in request["scenes"]:
            context = encoder([scene["prompt"]], device)
            context_null = encoder([negative_prompt], device)
            torch.save(
                {
                    "prompt": scene["prompt"],
                    "negative_prompt": negative_prompt,
                    "context": context[0].cpu(),
                    "context_null": context_null[0].cpu(),
                },
                embedding_dir / f"scene-{scene['id']}.pt",
            )
            print(
                f"WAN22 prompt embeddings saved for scene {scene['id']}.",
                flush=True,
            )

    del encoder
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
