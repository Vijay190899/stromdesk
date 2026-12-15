# EXP-017: Run-to-run variance of SFT training

- **Status:** running
- **Stage:** 4
- **Date planned / run:** 2026-12-15 / 2026-12-15 to 2026-12-16
- **Related:** issue #32, ADR-0021, ADR-0022, EXP-011, EXP-014, EXP-016

## Question

How much does dev pass@1 change when the same SFT data is trained again with another seed, and does the text loss of demo-v2 (EXP-016) survive a second training run?

## Hypothesis and expected result

Written before the run. EXP-011 measured the variance of decoding; the variance of training has not been measured.

- **demo-v1, seed 1:** text 97–99 %, with at most 3 of 117 allowed instalment changes refused.
- **demo-v2, seed 1:** text 96–98 %, voice 81–85 %. The voice gain should repeat, because it comes from behaviour that is frequent in the data. The refused instalments sit at a narrow decision boundary, so their number may change a lot between seeds.

**How the result will be read** (fixed before the run):

| Outcome | Reading |
|---|---|
| demo-v2 refuses at least 8 allowed instalments again and demo-v1 at most 3 | The text loss belongs to the data |
| demo-v2 refuses at most 3, or demo-v1 at least 8 | The instalment failures vary with the training run |
| Anything else | Undecided; report both seeds |

Two runs per data set show whether an effect repeats. They are too few to estimate its spread well.

## Setup

| Item | Value |
|---|---|
| Training | As EXP-014 and EXP-016, with `--seed 1` (adapter initialisation and order of the conversations); seed 0 is already done |
| Data | demo-v1 (`0c4fbbc1…`) and demo-v2, the same files as before |
| Evaluation | `run_eval.py`, benchmark v0.1, scripted customer, greedy. demo-v2: voice on quick dev, text on full dev. demo-v1: text on full dev |
| Order | demo-v2 first, because it answers more of the question if the night is cut short |
| Hardware | RTX 2070 8 GB, WSL2, about 9 h |

## Result

Pending.

## Analysis

Pending.

## Decision

Pending.

## Cost

€0 (workstation).
