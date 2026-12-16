# EXP-016: SFT on text and voice conversations

- **Status:** done (success criterion missed: voice met, text not)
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

Files: training [sft-train-demo-v2.json](../results/stage4/sft-train-demo-v2.json), merge check [merge-demo-v2.json](../results/stage4/merge-demo-v2.json), evaluations [dev-sft-demo-v2.json](../results/stage4/dev-sft-demo-v2.json) and [voice-dev-sft-demo-v2.json](../results/stage4/voice-dev-sft-demo-v2.json), comparison [compare-demo-v2.json](../results/stage4/compare-demo-v2.json) (`scripts/sft/compare_runs.py`). Training and both evaluations ran on commit `08a8282`.

**Training.** 375 steps in 3.3 h, peak 5.58 GiB, no step skipped. Validation loss (50 text, 50 voice): 0.554 before training, 0.034 at step 100, 0.021 at the end. The merged model agrees with base + adapter on 99.8 % of 512 next tokens (untrained base: 72.3 %).

**demo-v2 against demo-v1, same tasks, paired 95 % intervals:**

| pass@1 | demo-v1 | demo-v2 | Difference |
|---|---|---|---|
| **Voice**, quick dev (500) | 72.8 % | **82.8 %** [79.4, 86.0] | **+10.0 points [+7.0, +13.2]** |
| German (357) | 78.4 % | 87.1 % | +8.7 [+5.0, +12.3] |
| English (143) | 58.7 % | 72.0 % | +13.3 [+7.7, +19.6] |
| **Text**, full dev (1,000) | 98.2 % | **96.4 %** [95.2, 97.5] | **−1.8 points [−2.9, −0.8]** |
| German (708) | 98.3 % | 96.2 % | −2.1 [−3.5, −0.8] |
| English (292) | 97.9 % | 96.9 % | −1.0 [−2.7, +0.3] |

Critical violations: voice 2.4 % (demo-v1: 2.8 %), text 1.4 % (1.0 %).

**The success criterion is missed.** The voice half is met. The text half allowed a lower end of −2.0 points; it is −2.9. The predictions were 83–88 % by voice (just missed) and text within about a point (wrong).

Two attempts to start the evaluations failed before any result was written: one vLLM start found no memory left for its cache, one text run was stopped when the workstation ran out of memory. The reported runs are the first complete ones.

## Analysis

**By voice, the model gained what the data was meant to teach.** 58 tasks are newly solved and 8 are lost.

| Voice failures | demo-v1 | demo-v2 |
|---|---|---|
| All | 136 | 86 |
| Not solvable from the transcript by any agent (EXP-015) | 44 | 43 |
| Solvable from the transcript | 92 | 43 |
| of these, the task also fails as text | 9 | 18 |
| Caller never verified although the details were right (tasks without C1) | 38 | 11 |

- It restores the format of customer numbers and asks again. 14 callers are verified only after a repeated check; demo-v1 never checked twice.
- The predicted risk, asking again when the details are simply wrong (C1), appears but costs nothing: 14 of 34 C1 callers are checked more than once by voice, 26 of 65 as text, and every one of these tasks is still solved.
- All 8 tasks lost by voice also fail as text. They come from the text regression below, not from the voice behaviour.
- Of the 25 remaining failures that are solvable and pass as text, 14 are numbers or dates the recogniser ran together or split (`Wiesenweg 7704125 Leipzig` for 77, 04125; `47.807 und 30` for 47,837), and in 2 the model copied a correctly transcribed number wrongly. The rest are names, identifiers and single cases.

**As text, the loss is one specific mistake.** demo-v2 refuses 15 of 117 instalment changes that the policy allows; demo-v1 refused 1. In all 15 the minimum it names is correct, and lower than or equal to what the customer asked for: "That is too low … at least €48" to a customer who asked for €50. All requested amounts lie within 16 % of the minimum.

The demonstrations explain why this mistake is possible. The agent's turn starts with the verdict ("that is too low") or with the write call, and the amount comes after it, so the model has to settle the comparison before it has written the number it depends on. The cancellation end date has the same form: it appears directly as a tool argument. It still causes 19 failures (demo-v1: 15).

**Why demo-v2 makes this mistake more often is not known.** The amount of practice did not change: instalment tasks reach the policy decision in 431 conversations (131 refusals) against 425 (138 refusals) in demo-v1. Differences in the voice data, or chance in a single training run, could both be the cause. The intervals above cover the choice of tasks, not the randomness of training, and there is one training run per data set.

**Added 2026-12-16:** [EXP-017](EXP-017-sft-training-variance.md) trained both data sets a second time. The voice gain repeats, the text loss does not.

## Decision

- **demo-v2 does not replace demo-v1.** demo-v1 stays the text reference. demo-v2 is the voice reference. The criterion is not relaxed after the fact.
- **Voice data from a demonstrator that only hears the transcript works** (ADR-0022 stands): it closes about half of the recoverable failures (92 to 43) with no more training than before.
- **Next, [EXP-017](EXP-017-sft-training-variance.md): train both data sets again with another seed.** This shows whether the text loss belongs to the data or to the single run, and it costs nothing on the workstation. The starting point for GRPO depends on it.
- **Then let the model compute before it decides.** Writing the limit before the verdict addresses instalments and end dates together. This changes the demonstrations and needs its own ADR and experiment.

## Cost

€0 (workstation).
