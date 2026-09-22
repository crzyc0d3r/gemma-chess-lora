"""Scoring. The answer is one token-ish string, so grading is exact."""

from __future__ import annotations

import re
from typing import Dict, List, Sequence

from .data import is_san

# Everything a model might wrap a move in. Notably absent: "+" and "#", which
# are part of the move itself (check and mate markers).
_STRIP = re.compile(r"^[\s\"'`*.,;:!()\[\]\-]+|[\s\"'`*.,;:!()\[\]\-]+$")


def extract_move(text: str) -> str:
    """Pull a move out of whatever the model said.

    A fine-tuned model answers with the bare move. A base model tends to answer
    with a sentence, so take the first token that parses as notation. Being
    generous here matters: it makes the before/after comparison about *accuracy*
    rather than about formatting.
    """
    for token in _STRIP.sub("", text).split():
        cleaned = _STRIP.sub("", token)
        if is_san(cleaned):
            return cleaned
    return _STRIP.sub("", text.split("\n")[0])[:12]


def score_predictions(
    predictions: Sequence[str], answers: Sequence[str]
) -> Dict[str, float]:
    """Exact-match accuracy, plus how often the output was even a legal shape.

    ``well_formed`` separates two very different failures: naming the wrong move
    and not naming a move at all. Fine-tuning usually fixes the second long
    before it fixes the first.
    """
    if len(predictions) != len(answers):
        raise ValueError("predictions and answers differ in length")
    if not predictions:
        return {"n": 0, "accuracy": float("nan"), "well_formed": float("nan")}

    extracted = [extract_move(p) for p in predictions]
    exact = sum(e == a for e, a in zip(extracted, answers))
    formed = sum(is_san(e) for e in extracted)
    return {
        "n": float(len(answers)),
        "accuracy": exact / len(answers),
        "well_formed": formed / len(answers),
    }


def compare(before: Dict[str, float], after: Dict[str, float]) -> List[str]:
    """Human-readable before/after lines."""
    return [
        f"{'metric':<12}{'base':>10}{'tuned':>10}{'delta':>10}",
        "-" * 42,
        f"{'accuracy':<12}{before['accuracy']:>10.3f}{after['accuracy']:>10.3f}"
        f"{after['accuracy'] - before['accuracy']:>+10.3f}",
        f"{'well_formed':<12}{before['well_formed']:>10.3f}{after['well_formed']:>10.3f}"
        f"{after['well_formed'] - before['well_formed']:>+10.3f}",
    ]
