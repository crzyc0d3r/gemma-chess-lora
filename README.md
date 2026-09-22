# gemma-chess-lora

Teach a **270M-parameter** language model one narrow skill — reconstructing a
missing chess move — with LoRA adapters, then run the result locally in about
half a gigabyte of memory.

## What it does and why

The task: show the model a game with exactly one move replaced by `?`, plus the
final result, and ask for the missing move.

```
Result: 1-0
Moves: 1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 ? 5. O-O Be7 ...

The move marked ? is move number 8. What is it?
```

Two things make this a good fine-tuning exercise rather than a toy.

**It is exactly checkable.** The answer is a short string in standard algebraic
notation. There is no rubric, no judge model, no arguing about whether the
output got better. It either matches or it does not, so the before/after
comparison means something.

**The base model fails in an informative way.** A small instruction-tuned model
has plainly seen chess notation — it will confidently produce a legal-looking
move, just not the right one, often wrapped in a paragraph of hedging. So you
can watch two distinct things improve: first the *format* (a bare move instead
of prose), then the *accuracy*. `score_predictions` reports both separately,
because a fine-tune that fixed only the first is a real but much smaller result,
and conflating them is how people talk themselves into believing a training run
worked.

And the size is the point. The job is narrow, so capacity spent on general
ability is wasted. A 270M model with rank-8 adapters trains in minutes on one
GPU and the saved adapters are a few megabytes, not a model copy.

## Architecture

```mermaid
flowchart LR
    subgraph prep["Data pipeline (CPU, chesslora/data.py)"]
        HF[("Chess games<br/>Hugging Face dataset")]
        PM["parse_moves()<br/>list or movetext → moves"]
        MM["mask_one_move()<br/>hide one move,<br/>never the opening"]
        BE["build_example()<br/>prompt + answer"]
        FC["format_conversation()<br/>system / user / assistant"]
        HF --> PM --> MM --> BE --> FC
    end

    subgraph train["train.py (GPU)"]
        SD["standardize_data_formats()<br/>+ chat template"]
        LM["Base model<br/>frozen weights"]
        LORA["LoRA adapters<br/>r=8, attention + MLP"]
        T["SFTTrainer"]
        SD --> T
        LM --> LORA --> T
        T --> AD[("adapters/<br/>a few MB")]
    end

    subgraph eval["infer.py (CPU or GPU)"]
        B["base model"]
        T2["base + adapters"]
        EX["extract_move()<br/>tolerant of prose"]
        SC["score_predictions()<br/>accuracy · well_formed"]
        B --> EX
        T2 --> EX --> SC --> TAB["before/after table"]
    end

    FC --> SD
    AD --> T2
    HF -.->|held out, different seed| B
    HF -.-> T2
```

## Code map

| Path | Responsibility |
|---|---|
| `chesslora/config.py` | Every hyperparameter as one `TrainConfig` dataclass that saves alongside the adapters, so a run can be reproduced from its output directory. Documents *why* each default was chosen — rank 8, both attention and MLP projections, a high learning rate. |
| `chesslora/data.py` | The whole task definition. Normalises inconsistent dataset columns, validates algebraic notation, masks one move (never an opening move), renders the prompt, and wraps it as a three-turn conversation. Pure Python — importable and testable without a GPU. |
| `chesslora/evaluate.py` | Grading. `extract_move` recovers a move from chatty output so the comparison measures accuracy rather than formatting; `score_predictions` reports exact-match accuracy and well-formedness separately; `compare` renders the before/after table. |
| `train.py` | The six training steps: load model → attach adapters → load games → build and template the dataset → train → save adapters. All GPU-only imports are inside `main`. |
| `infer.py` | Loads base and adapted models with plain `transformers`/`peft`, runs both over the same held-out games, and prints the comparison. Deliberately does not use the training stack: the deliverable should run anywhere. |
| `tests/` | CPU-only tests over the data pipeline and scoring — notation parsing, the never-mask-the-opening rule, mixed column names, determinism, config round-trip, and the extraction edge cases. |

The split is deliberate: `chesslora/` is pure data logic with no framework
imports, the two scripts at the root are thin GPU drivers. That is what lets
the tests run anywhere and makes the pipeline debuggable before you spend GPU
minutes on it.

## Running it

**Tests and the data pipeline** — no GPU, no downloads:

```bash
pip install -r requirements.txt
python -m pytest tests -q
```

**Train** (one GPU):

```bash
pip install unsloth
pip install transformers datasets trl peft accelerate

python train.py --max-steps 500
```

Loss should fall steadily; a 270M model on a narrow task converges fast, and
running much past a few hundred steps mostly buys memorisation of the training
games.

**Compare before and after:**

```bash
python infer.py --n 100
```

```
metric            base     tuned     delta
------------------------------------------
accuracy         0.020     0.410    +0.390
well_formed      0.390     0.990    +0.600
```

(Illustrative shape, not a benchmark claim — your numbers depend on the
checkpoint, the dataset slice and the step count.)

## Notes on the choices

- **Rank 8, attention *and* MLP.** Adapting attention alone teaches the model
  where the gap is but not what belongs in it; the MLP projections are where the
  move vocabulary lives. Rank 8 is plenty for one narrow skill.
- **`standardize_data_formats` then the chat template.** The single most common
  reason a fine-tune appears to do nothing is that training saw a different turn
  structure than inference does. Normalising the conversation format and then
  applying the model's own template removes that whole class of bug.
- **Short games are dropped, not padded.** A handful of degenerate examples is
  enough to teach the model to guess.
- **Greedy decoding at inference.** There is one right answer; sampling only
  adds variance to a measurement.

## Upstream

- [Unsloth](https://github.com/unslothai/unsloth) — the fine-tuning path used in
  `train.py`.
- [TRL](https://github.com/huggingface/trl) — `SFTTrainer` / `SFTConfig`.
- [PEFT](https://github.com/huggingface/peft) — loads the saved adapters at
  inference.
- [Transformers](https://github.com/huggingface/transformers) and
  [Datasets](https://github.com/huggingface/datasets).
- [Gemma](https://github.com/google-deepmind/gemma) — the base model family.
