# EXP-016: SFT on text and voice conversations

- **Status:** running
- **Stage:** 4
- **Date planned / run:** 2026-12-15 / 2026-12-15
- **Related:** issue #32, ADR-0021, ADR-0022, EXP-014, EXP-015

## Question

Does replacing two thirds of the training data with voice conversations close the recoverable part of the voice gap, without losing the text result?

## Hypothesis and expected result

Written before the run:

- **Voice (quick dev):** 83–88 %, against 72.8 % for demo-v1 and a ceiling of 90.2 %. Most of the gain should come from identity checks: the letter of the customer number restored, and a second question after a failed check.
- **Text (full dev):** unchanged within about a point of 98.2 %. Date and instalment arithmetic is not addressed and should keep failing.
- **Risk:** the model may now ask again where it should not, for example when the details are simply wrong (C1), or "correct" values that were right.

## Setup

| Item | Value |
|---|---|
| Base model | Qwen/Qwen3.5-2B @ `15852e8c`, fp16, trained from the base (not from demo-v1) |
| Data | demo-v2: the first 1,000 conversations of demo-v1 (text) and 2,000 voice conversations ([sft-data-voice-v2.json](../results/stage4/sft-data-voice-v2.json)) from train seeds demo-v1 did not use |
| Validation | 50 text (from demo-v1's validation set) and 50 voice ([sft-data-voice-v2-val.json](../results/stage4/sft-data-voice-v2-val.json)) |
| Training | as EXP-014: LoRA r = 16, α = 32, lr 2·10⁻⁴, 8 conversations per step, one epoch, 375 steps |
| Evaluation | `run_eval.py`, benchmark v0.1, scripted customer, greedy: text on full dev (1,000), voice on quick dev (500), compared task by task with demo-v1 |
| Success | ADR-0022: voice gain with a paired interval above zero; text loss at most 2 points (lower end of the paired interval) |
| Hardware | RTX 2070 8 GB, WSL2 |

## Result

Pending.

## Analysis

Pending.

## Decision

Pending.

## Cost

€0 (workstation).
