"""Every knob in one place, so a run is reproducible from a single object.

The defaults target a 270M-parameter model, which is small enough to train and
then run on a laptop in well under a gigabyte. That size is the whole point of
the exercise: the task is narrow, so capacity spent on general ability is wasted.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List
import json


@dataclass
class TrainConfig:
    # ---- model ----------------------------------------------------------
    model_name: str = "unsloth/gemma-3-270m-it"
    max_seq_length: int = 1024
    load_in_4bit: bool = False  # a 270M model fits comfortably in bf16

    # ---- LoRA -----------------------------------------------------------
    # r is the rank of the two small matrices that replace a full weight
    # update. 8 is ample here: the task is narrow and the base model is small,
    # and a larger rank mostly buys overfitting.
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    # Attention projections plus the MLP. Adapting attention alone learns the
    # positional pattern but not the move vocabulary; adding the MLP fixes that.
    target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )

    # ---- data -----------------------------------------------------------
    dataset_name: str = "Thytu/ChessInstruct"
    dataset_split: str = "train"
    train_samples: int = 20_000
    eval_samples: int = 200
    seed: int = 3407

    # ---- training -------------------------------------------------------
    learning_rate: float = 2e-4  # small model + LoRA tolerates a high LR
    batch_size: int = 8
    gradient_accumulation_steps: int = 2
    warmup_steps: int = 20
    max_steps: int = 500
    weight_decay: float = 0.01
    lr_scheduler_type: str = "linear"
    optim: str = "adamw_8bit"
    logging_steps: int = 10

    # ---- output ---------------------------------------------------------
    output_dir: str = "outputs"
    adapter_dir: str = "adapters/gemma-chess"

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(asdict(self), handle, indent=2)

    @classmethod
    def load(cls, path: str) -> "TrainConfig":
        with open(path, encoding="utf-8") as handle:
            return cls(**json.load(handle))


DEFAULT = TrainConfig()
