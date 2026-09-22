#!/usr/bin/env python3
"""Run the base model and the fine-tuned model over the same held-out games.

    python infer.py --n 100

Loads with plain transformers, so the result is a model you can run anywhere --
not something that only works inside the training stack.
"""

from __future__ import annotations

import argparse
import random

from chesslora.config import TrainConfig
from chesslora.data import SYSTEM, build_example, parse_moves, _row_fields
from chesslora.evaluate import compare, extract_move, score_predictions


def _load(model_name: str, adapter_dir: str | None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir or model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map="auto"
    )
    if adapter_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_dir)
    return model.eval(), tokenizer


def _generate(model, tokenizer, prompts, max_new_tokens=12):
    import torch

    outputs = []
    for prompt in prompts:
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ]
        ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(model.device)
        with torch.no_grad():
            generated = model.generate(
                ids, max_new_tokens=max_new_tokens, do_sample=False
            )
        outputs.append(
            tokenizer.decode(generated[0][ids.shape[-1] :], skip_special_tokens=True)
        )
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=TrainConfig.model_name)
    parser.add_argument("--adapter-dir", default=TrainConfig.adapter_dir)
    parser.add_argument("--dataset", default=TrainConfig.dataset_name)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--show", type=int, default=3)
    args = parser.parse_args()

    from datasets import load_dataset

    # Held out by taking from the end of a shuffle with a different seed than
    # training used.
    raw = load_dataset(args.dataset, split="train").shuffle(seed=99)
    rng = random.Random(99)

    prompts, answers = [], []
    for row in raw:
        try:
            raw_moves, result = _row_fields(row)
        except KeyError:
            continue
        moves = parse_moves(raw_moves)
        if len(moves) < 10:
            continue
        example = build_example(moves, result, rng)
        prompts.append(example["prompt"])
        answers.append(example["answer"])
        if len(prompts) >= args.n:
            break

    results = {}
    for label, adapter in (("base", None), ("tuned", args.adapter_dir)):
        model, tokenizer = _load(args.model, adapter)
        raw_outputs = _generate(model, tokenizer, prompts)
        results[label] = (score_predictions(raw_outputs, answers), raw_outputs)
        del model

    for line in compare(results["base"][0], results["tuned"][0]):
        print(line)

    print("\nexamples")
    for i in range(min(args.show, len(prompts))):
        print(f"\n  answer : {answers[i]}")
        print(f"  base   : {extract_move(results['base'][1][i])!r}")
        print(f"  tuned  : {extract_move(results['tuned'][1][i])!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
