import json
from pathlib import Path

import mlx.core as mx

from .attention import Qwen3


def load_qwen3(model_dir: Path):
    cfg = json.loads((model_dir / "config.json").read_text())
    model = Qwen3(cfg)
    checkpoint = mx.load(str(model_dir / "model.safetensors"))

    weights = [
        (name.removeprefix("model."), tensor)
        for name, tensor in checkpoint.items()
        if name != "lm_head.weight"
    ]

    model.load_weights(weights, strict=True)
    mx.eval(model.parameters())
    return model
