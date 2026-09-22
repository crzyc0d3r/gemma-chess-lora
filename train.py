#!/usr/bin/env python3
"""Fine-tune the model with LoRA on the move-infilling task.

    python train.py --max-steps 500

Needs a GPU. Everything importable without one lives in ``chesslora/``, which is
why the heavy imports happen inside ``main`` rather than at module scope.
"""

from __future__ import annotations

import argparse

from chesslora.config import TrainConfig
from chesslora.data import prepare_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=TrainConfig.model_name)
    parser.add_argument("--dataset", default=TrainConfig.dataset_name)
    parser.add_argument("--max-steps", type=int, default=TrainConfig.max_steps)
    parser.add_argument("--train-samples", type=int, default=TrainConfig.train_samples)
    parser.add_argument("--lora-r", type=int, default=TrainConfig.lora_r)
    parser.add_argument("--adapter-dir", default=TrainConfig.adapter_dir)
    args = parser.parse_args()

    config = TrainConfig(
        model_name=args.model,
        dataset_name=args.dataset,
        max_steps=args.max_steps,
        train_samples=args.train_samples,
        lora_r=args.lora_r,
        adapter_dir=args.adapter_dir,
    )

    from datasets import Dataset, load_dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastModel
    from unsloth.chat_templates import standardize_data_formats

    # 1. Load the base model and its tokenizer.
    model, tokenizer = FastModel.from_pretrained(
        model_name=config.model_name,
        max_seq_length=config.max_seq_length,
        load_in_4bit=config.load_in_4bit,
    )

    # 2. Attach LoRA adapters. The base weights stay frozen; only the small
    #    rank-r matrices train, which is what keeps this feasible on one GPU.
    model = FastModel.get_peft_model(
        model,
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.target_modules,
        use_gradient_checkpointing="unsloth",
        random_state=config.seed,
    )

    # 3. Load the raw games.
    raw = load_dataset(config.dataset_name, split=config.dataset_split)
    raw = raw.shuffle(seed=config.seed).select(
        range(min(config.train_samples, len(raw)))
    )

    # 4. Build the task, then normalise the conversation format so the chat
    #    template applied in training is the one used at inference.
    prepared = Dataset.from_list(prepare_dataset(raw, seed=config.seed))
    prepared = standardize_data_formats(prepared)

    def apply_template(batch):
        return {
            "text": [
                tokenizer.apply_chat_template(conversation, tokenize=False)
                for conversation in batch["conversations"]
            ]
        }

    prepared = prepared.map(apply_template, batched=True)
    print(f"prepared {len(prepared)} examples")
    print(prepared[0]["text"][:400])

    # 5. Train.
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=prepared,
        args=SFTConfig(
            dataset_text_field="text",
            per_device_train_batch_size=config.batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            warmup_steps=config.warmup_steps,
            max_steps=config.max_steps,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            lr_scheduler_type=config.lr_scheduler_type,
            optim=config.optim,
            logging_steps=config.logging_steps,
            seed=config.seed,
            output_dir=config.output_dir,
            report_to="none",
        ),
    )
    stats = trainer.train()
    print(stats)

    # 6. Save the adapters only -- a few megabytes, not a model copy.
    model.save_pretrained(config.adapter_dir)
    tokenizer.save_pretrained(config.adapter_dir)
    config.save(f"{config.adapter_dir}/train_config.json")
    print(f"adapters written to {config.adapter_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
