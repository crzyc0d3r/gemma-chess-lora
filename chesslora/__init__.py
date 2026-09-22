"""LoRA fine-tuning of a small Gemma model on a move-infilling chess task."""

from .config import TrainConfig, DEFAULT
from .data import build_example, format_conversation, prepare_dataset, mask_one_move
from .evaluate import extract_move, score_predictions

__all__ = [
    "TrainConfig",
    "DEFAULT",
    "build_example",
    "format_conversation",
    "prepare_dataset",
    "mask_one_move",
    "extract_move",
    "score_predictions",
]
