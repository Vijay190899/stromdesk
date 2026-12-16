# EXP-017: Run-to-run variance of SFT training

- **Status:** completed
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
| Evaluation | `run_eval.py`, benchmark v0.1, scripted customer, greedy. demo-v2: voice on quick dev, text on full dev. demo-v1: text on full dev; voice on quick dev was added after the other results were in, so that both data sets have two runs on both tracks |
| Order | demo-v2 first, because it answers more of the question if the night is cut short |
| Hardware | RTX 2070 8 GB, WSL2, about 9 h |

## Result

pass@1, 95 % intervals over tasks. Text: full dev (1,000). Voice: quick dev (500).

| | Seed 0 | Seed 1 | Mean of both |
|---|---|---|---|
| **Text**, demo-v1 | 98.2 % | **96.1 %** [94.9, 97.3] | 97.2 % [96.3, 98.0] |
| **Text**, demo-v2 | 96.4 % | **97.0 %** [95.9, 98.0] | 96.7 % [95.7, 97.7] |
| demo-v2 − demo-v1, paired | −1.8 [−2.9, −0.8] | +0.9 [−0.3, +2.1] | **−0.5 [−1.4, +0.4]** |
| **Voice**, demo-v1 | 72.8 % | **71.2 %** [67.2, 75.0] | 72.0 % [68.2, 75.7] |
| **Voice**, demo-v2 | 82.8 % | **83.8 %** [80.4, 87.0] | 83.3 % [80.2, 86.2] |
| demo-v2 − demo-v1, paired | +10.0 [+7.0, +13.2] | +12.6 [+9.2, +16.0] | **+11.3 [+8.6, +14.2]** |

Text failures by kind of calculation, per 1,000 tasks:

| | demo-v1, seed 0 | demo-v1, seed 1 | demo-v2, seed 0 | demo-v2, seed 1 |
|---|---|---|---|---|
| Meter reading recorded although too low | 0 | 9 | 1 | 1 |
| Meter reading refused although allowed | 0 | 5 | 0 | 0 |
| Instalment set although not allowed | 2 | 7 | 1 | 3 |
| Instalment refused although allowed (of 117) | 1 | 6 | 15 | 4 |
| Wrong end date | 15 | 12 | 19 | 22 |
| **All** | **18** | **39** | **36** | **30** |

The refused instalments are counted in contacts without C1, C2 and C4.

Files: [training-variance.json](../results/stage4/training-variance.json) (`scripts/sft/compare_seeds.py`); runs [dev-sft-demo-v1-s1.json](../results/stage4/dev-sft-demo-v1-s1.json), [dev-sft-demo-v2-s1.json](../results/stage4/dev-sft-demo-v2-s1.json), [voice-dev-sft-demo-v1-s1.json](../results/stage4/voice-dev-sft-demo-v1-s1.json), [voice-dev-sft-demo-v2-s1.json](../results/stage4/voice-dev-sft-demo-v2-s1.json); training [sft-train-demo-v1-s1.json](../results/stage4/sft-train-demo-v1-s1.json), [sft-train-demo-v2-s1.json](../results/stage4/sft-train-demo-v2-s1.json); merge checks [merge-demo-v1-s1.json](../results/stage4/merge-demo-v1-s1.json), [merge-demo-v2-s1.json](../results/stage4/merge-demo-v2-s1.json).

## Analysis

**By the rule fixed before the run, the cause of the refused instalments is undecided.** demo-v2 refuses 4 (not 8 or more, not 3 or fewer) and demo-v1 refuses 6 (not 3 or fewer, not 8 or more).

**The seed alone moves the text result as much as the change of data did.** demo-v1 loses 2.1 points [1.0, 3.2] from one seed to the other. The text loss of 1.8 points in EXP-016 does not repeat: with seed 1 the sign is reversed. The paired interval of EXP-016 was correct for its question (these two models, other tasks), but it does not cover another training run.

**The voice gain repeats.** It is several times larger than the difference between seeds (1.6 points for demo-v1, 1.0 for demo-v2).

**Every text failure in all four runs is a calculation** (123 of 123): 55 comparisons with a limit and 68 end dates.

- The end dates fail in every run at a similar rate (12 to 22).
- The comparisons swing between 3 and 27 and move between meter readings and instalments. In these turns the verdict or the write call comes before any number is written, so the model decides close to a boundary without having worked it out.

**Predictions:** demo-v2 as expected on both tracks (97.0 % and 83.8 %). demo-v1 was wrong: 96.1 % against an expected 97–99 %, with 6 refusals against at most 3.

**Limits:** two runs per data set show that an effect repeats or does not; they do not measure its spread well. The [evaluation protocol](../EVAL_PROTOCOL.md#statistics) asks for three seeds before a result is claimed, so the numbers above are interim. The seed-averaged comparison was chosen after the results were known.

## Decision

- **Both runs are reported.** The 98.2 % of EXP-014 was the better of two runs; README and results show the mean of both.
- **EXP-016 keeps its verdict** (criterion missed), but the text loss is no longer attributed to the voice data. The mix of demo-v2 is the basis for the next data set: better by voice, no measurable loss as text.
- **No single-run comparisons from here on.** A difference of about 2 points as text can come from the seed. EXP-019 uses three seeds.
- **Next: let the model write the calculation before it decides** ([ADR-0023](../adr/0023-calculate-before-deciding.md), [EXP-019](EXP-019-calculate-before-deciding.md)).

## Cost

€0 (workstation, 9.6 h).
