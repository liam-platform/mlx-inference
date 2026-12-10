import argparse
import json
from pathlib import Path

import mlx.core as mx
from transformers import AutoTokenizer

from .model.attention import Qwen3
from .model.weights import load_qwen3


def greedy_generate(
    model: Qwen3, prompt_ids: list[int], eos_ids: set[int], max_new_tokens: int
) -> list[int]:
    token_ids = prompt_ids.copy()
    for _ in range(max_new_tokens):
        logits = model(mx.array([token_ids]))
        next_id = int(mx.argmax(logits[0, -1]).item())
        if next_id in eos_ids:
            break
        token_ids.append(next_id)
    return token_ids[len(prompt_ids):]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with local Qwen3 weights.")
    parser.add_argument("prompt")
    parser.add_argument("--model", type=Path, default=Path("models/qwen3-0.6b"))
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    config = json.loads((args.model / "config.json").read_text())
    if len(prompt_ids) + args.max_new_tokens > config["max_position_embeddings"]:
        parser.error("prompt and output budget exceed the model context limit")

    generation_config = json.loads((args.model / "generation_config.json").read_text())
    eos = generation_config["eos_token_id"]
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    model = load_qwen3(args.model)
    generated = greedy_generate(model, prompt_ids, eos_ids, args.max_new_tokens)
    print(tokenizer.decode(generated, skip_special_tokens=True))


if __name__ == "__main__":
    main()
