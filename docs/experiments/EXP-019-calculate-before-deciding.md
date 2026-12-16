# EXP-019: SFT with the calculation written before the decision

- **Status:** running
- **Stage:** 4
- **Date planned / run:** 2026-12-16 / 2026-12-16
- **Related:** issue #32, ADR-0023, EXP-014, EXP-016, EXP-017

## Question

Do demonstrations that write the calculation before the decision remove the failures that remain after SFT, and do they do so in every training run?

## Hypothesis and expected result

Written before the data was built:

- **Text, full dev:** 98.5–99.7 % in each of three runs (demo-v2: 96.4 % and 97.0 %).
- **Calculation failures** (wrong comparisons and end dates): at most 12 per 1,000 tasks in each run (demo-v2: 36 and 30).
- **Voice, quick dev:** 83–87 % (demo-v2: 82.8 % and 83.8 %). Some of its failures are calculation failures; most are not.
- **Spread between runs** smaller than before, because the note leaves less to the narrow decision at the start of a turn.

**Success** (fixed before the run), with each task's score averaged over the runs of a data set and a paired bootstrap over tasks:

| Track | Criterion |
|---|---|
| Text | demo-v3 above demo-v2, lower end of the 95 % interval above zero |
| Voice | Lower end of the interval of the difference not below −2 points |

If notes appear but end in wrong numbers, the failures are counted separately as arithmetic or as a note that the action contradicts.

## Setup

| Item | Value |
|---|---|
| Data | demo-v3: the same tasks and mix as demo-v2 (1,000 text, 2,000 voice), rebuilt with `--notes`; sha256 `a99dd134…` ([text](../results/stage4/sft-data-text-v3.json), [voice](../results/stage4/sft-data-voice-v3.json)). 1,403 of 3,000 conversations contain a note: 547 meter readings, 431 instalments, 425 cancellations |
| Validation | 50 text and 50 voice conversations, the tasks of demo-v2's validation set; sha256 `737b7115…` |
| Training | As EXP-014 and EXP-016 |
| Seeds | 0, 1 and 2, as the [evaluation protocol](../EVAL_PROTOCOL.md#statistics) asks for a claimed result |
| Comparison | demo-v2, seeds 0 and 1 (EXP-016, EXP-017) |
| Evaluation | `run_eval.py`, benchmark v0.1, scripted customer, greedy: text on full dev (1,000), voice on quick dev (500) |
| Hardware | RTX 2070 8 GB, WSL2, about 15 h |

## Result

Pending.

## Analysis

Pending.

## Decision

Pending.

## Cost

€0 (workstation).
