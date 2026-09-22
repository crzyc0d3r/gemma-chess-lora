"""CPU-only tests. The data pipeline is where fine-tunes actually go wrong."""

from __future__ import annotations

import random

import pytest

from chesslora.config import TrainConfig
from chesslora.data import (
    MASK,
    build_example,
    format_conversation,
    is_san,
    mask_one_move,
    parse_moves,
    prepare_dataset,
    render_moves,
)
from chesslora.evaluate import compare, extract_move, score_predictions

GAME = [
    "e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6",
    "O-O", "Be7", "Re1", "b5", "Bb3", "d6", "c3", "O-O",
]


def test_san_recognises_real_moves():
    for move in ["e4", "Nf3", "O-O", "O-O-O", "exd5", "Qh4+", "Rxe8#", "e8=Q", "Nbd7"]:
        assert is_san(move), move


def test_san_rejects_non_moves():
    for token in ["1.", "1-0", "hello", "", "e9", "Zf3"]:
        assert not is_san(token)


def test_parse_moves_from_list_and_movetext():
    assert parse_moves(GAME) == GAME
    movetext = "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 1-0"
    assert parse_moves(movetext) == ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6"]


def test_mask_replaces_exactly_one_move():
    masked, answer, index = mask_one_move(GAME, random.Random(1))
    assert masked.count(MASK) == 1
    assert masked[index] == MASK
    assert answer == GAME[index]
    assert len(masked) == len(GAME)


def test_opening_moves_are_never_masked():
    """Masking move 1 would be answerable from the move number alone."""
    for seed in range(50):
        _, _, index = mask_one_move(GAME, random.Random(seed))
        assert index >= 4


def test_short_games_are_rejected():
    with pytest.raises(ValueError):
        mask_one_move(["e4", "e5"], random.Random(0))


def test_render_moves_numbers_pairs():
    assert render_moves(["e4", "e5", "Nf3"]) == "1. e4 e5 2. Nf3"


def test_example_prompt_never_leaks_the_answer():
    for seed in range(30):
        example = build_example(GAME, "1-0", random.Random(seed))
        # A move can legitimately repeat in a game, so check the masked slot
        # rather than the whole string.
        assert MASK in example["prompt"]
        assert is_san(example["answer"])
        assert "Result: 1-0" in example["prompt"]


def test_conversation_has_the_three_expected_turns():
    conversation = format_conversation({"prompt": "p", "answer": "e4"})["conversations"]
    assert [turn["role"] for turn in conversation] == ["system", "user", "assistant"]
    assert conversation[-1]["content"] == "e4"


def test_prepare_dataset_handles_mixed_column_names():
    rows = [
        {"moves": GAME, "result": "1-0"},
        {"movetext": "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7", "Result": "0-1"},
        {"moves": ["e4", "e5"], "result": "1-0"},        # too short -> dropped
        {"something_else": "nope"},                       # unusable -> dropped
    ]
    prepared = prepare_dataset(rows)
    assert len(prepared) == 2
    assert all("conversations" in row for row in prepared)


def test_prepare_dataset_is_deterministic():
    rows = [{"moves": GAME, "result": "1-0"}]
    assert prepare_dataset(rows, seed=5) == prepare_dataset(rows, seed=5)


def test_extract_move_from_a_chatty_answer():
    assert extract_move("The missing move is Nf3, I believe.") == "Nf3"
    assert extract_move("  `O-O`  ") == "O-O"
    assert extract_move("Bxf7+") == "Bxf7+"


def test_extract_move_when_there_is_no_move():
    assert extract_move("I am not sure about that.") != ""


def test_scoring_separates_wrong_from_malformed():
    scores = score_predictions(["Nf3", "I cannot tell", "e4"], ["Nf3", "Bb5", "d4"])
    assert scores["accuracy"] == pytest.approx(1 / 3)
    assert scores["well_formed"] == pytest.approx(2 / 3)


def test_scoring_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        score_predictions(["e4"], ["e4", "e5"])


def test_compare_renders_a_table():
    lines = compare(
        {"accuracy": 0.02, "well_formed": 0.4}, {"accuracy": 0.41, "well_formed": 0.99}
    )
    assert len(lines) == 4
    assert "+0.390" in lines[2]


def test_config_round_trips(tmp_path):
    path = tmp_path / "config.json"
    original = TrainConfig(lora_r=16, max_steps=42)
    original.save(str(path))
    assert TrainConfig.load(str(path)).lora_r == 16
    assert TrainConfig.load(str(path)).max_steps == 42


def test_target_modules_cover_attention_and_mlp():
    modules = set(TrainConfig().target_modules)
    assert {"q_proj", "v_proj"} <= modules
    assert {"gate_proj", "down_proj"} <= modules
