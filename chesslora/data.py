"""Turn raw chess games into the move-infilling task.

The task: given a game's moves with exactly one removed, plus the final result,
name the missing move.

It is a deliberately good probe of whether fine-tuning did anything. The answer
is a short, exactly-checkable string; the base model has clearly seen chess
notation, so it will confidently produce *a* legal-looking move; and getting the
right one requires tracking the position rather than pattern-matching notation.
So a before/after comparison is unambiguous in a way that "is this summary
better" never is.
"""

from __future__ import annotations

import random
import re
from typing import Any, Dict, Iterable, List, Sequence, Tuple

MASK = "?"

SYSTEM = (
    "You are a chess engine assistant. Given a game with one move replaced by "
    "'?', reply with the missing move in standard algebraic notation and "
    "nothing else."
)

# Standard algebraic notation: castling, or an optional piece letter, optional
# disambiguation, optional capture, target square, optional promotion, optional
# check or mate marker.
SAN = re.compile(
    r"^(?:O-O(?:-O)?|[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?)[+#]?$"
)


def is_san(token: str) -> bool:
    """Whether ``token`` looks like a single move in algebraic notation."""
    return bool(SAN.match(token.strip()))


def parse_moves(moves: Any) -> List[str]:
    """Accept a list of moves or a movetext string; return a list of moves.

    Public chess datasets are inconsistent here, so normalise once at the edge
    rather than sprinkling ``isinstance`` checks through the pipeline.
    """
    if isinstance(moves, (list, tuple)):
        tokens = [str(move).strip() for move in moves]
    else:
        # Strip move numbers ("1.", "12...") and result markers.
        text = re.sub(r"\d+\.+", " ", str(moves))
        text = re.sub(r"(1-0|0-1|1/2-1/2|\*)\s*$", " ", text)
        tokens = text.split()
    return [token for token in tokens if is_san(token)]


def mask_one_move(
    moves: Sequence[str], rng: random.Random, min_index: int = 4
) -> Tuple[List[str], str, int]:
    """Replace one move with ``?`` and return (masked moves, answer, index).

    The first few moves are never masked: opening theory makes them guessable
    from the move number alone, which would let the model score well without
    reading the position.
    """
    if len(moves) <= min_index + 1:
        raise ValueError(f"game too short to mask: {len(moves)} moves")
    index = rng.randrange(min_index, len(moves))
    masked = list(moves)
    answer = masked[index]
    masked[index] = MASK
    return masked, answer, index


def render_moves(moves: Sequence[str]) -> str:
    """Render as numbered pairs, the way a human reads a scoresheet."""
    out = []
    for number, start in enumerate(range(0, len(moves), 2), start=1):
        pair = moves[start : start + 2]
        out.append(f"{number}. {' '.join(pair)}")
    return " ".join(out)


def build_example(
    moves: Sequence[str], result: str, rng: random.Random
) -> Dict[str, str]:
    """One (prompt, answer) pair from one game."""
    masked, answer, index = mask_one_move(moves, rng)
    prompt = (
        f"Result: {result}\n"
        f"Moves: {render_moves(masked)}\n\n"
        f"The move marked ? is move number {index + 1}. What is it?"
    )
    return {"prompt": prompt, "answer": answer}


def format_conversation(example: Dict[str, str]) -> Dict[str, List[Dict[str, str]]]:
    """Wrap a pair as a chat conversation.

    The trainer applies the model's own chat template to this, which is what
    ``standardize_data_formats`` exists to guarantee: the fine-tuned model sees
    exactly the turn structure it will see at inference time. Getting this wrong
    is the most common reason a fine-tune appears to do nothing.
    """
    return {
        "conversations": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": example["prompt"]},
            {"role": "assistant", "content": example["answer"]},
        ]
    }


def _row_fields(row: Dict[str, Any]) -> Tuple[Any, str]:
    """Pull moves and result out of a row whatever the column names are."""
    moves = None
    for key in ("moves", "Moves", "movetext", "pgn", "game", "input"):
        if key in row and row[key]:
            moves = row[key]
            break
    result = "unknown"
    for key in ("result", "Result", "outcome", "winner"):
        if key in row and row[key]:
            result = str(row[key])
            break
    if moves is None:
        raise KeyError(f"no move column found in row with keys {sorted(row)}")
    return moves, result


def prepare_dataset(
    rows: Iterable[Dict[str, Any]], seed: int = 3407, min_moves: int = 10
) -> List[Dict[str, List[Dict[str, str]]]]:
    """Raw rows in, chat-formatted training examples out.

    Games too short to mask fairly are dropped rather than padded; a handful of
    degenerate examples teaches the model to guess.
    """
    rng = random.Random(seed)
    prepared = []
    for row in rows:
        try:
            raw_moves, result = _row_fields(row)
        except KeyError:
            continue
        moves = parse_moves(raw_moves)
        if len(moves) < min_moves:
            continue
        prepared.append(format_conversation(build_example(moves, result, rng)))
    return prepared
