# EXP-019: SFT with the calculation written before the decision

- **Status:** done: both criteria met
- **Stage:** 4
- **Date planned / run:** 2026-12-16 / 2026-12-16 to 17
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
| Hardware | RTX 2070 8 GB, WSL2, 14.7 h |

## Result

**Both criteria are met.** Each task's score averaged over the runs of a data set, paired bootstrap over tasks:

| Track | demo-v2 (2 runs) | demo-v3 (3 runs) | Difference | Criterion |
|---|---|---|---|---|
| Text, all | 96.7 % [95.7, 97.7] | **99.7 %** [99.5, 99.9] | **+3.0** [2.0, 4.0] | lower end above 0: met |
| Text, German | 96.9 % | 99.7 % | +2.8 [1.7, 4.0] | |
| Text, English | 96.2 % | 99.8 % | +3.5 [1.7, 5.8] | |
| Voice, all | 83.3 % [80.2, 86.2] | **87.0 %** [84.2, 89.7] | **+3.7** [2.0, 5.5] | lower end not below −2: met |
| Voice, German | 88.0 % | 90.7 % | +2.7 [1.1, 4.6] | |
| Voice, English | 71.7 % | 77.9 % | +6.2 [2.1, 10.6] | |

Per run:

| | demo-v2, seed 0 | seed 1 | demo-v3, seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|---|
| Text | 96.4 % | 97.0 % | 99.9 % | 99.4 % | 99.8 % |
| Voice | 82.8 % | 83.8 % | 87.2 % | 87.0 % | 86.8 % |
| Text failures: end dates | 19 | 22 | 0 | 0 | 0 |
| Text failures: meter readings | 1 | 1 | 0 | 0 | 0 |
| Text failures: instalments | 16 | 7 | 1 | 3 | 1 |
| Text failures: other | 0 | 0 | 0 | 3 | 1 |
| Episodes with a critical rule break (text) | 1.4 % | 1.9 % | 0.1 % | 0.1 % | 0.1 % |

Each of the six pairs of a demo-v2 run with a demo-v3 run shows a gain on both tracks with an interval above zero.

**The notes themselves.** The first evaluation did not store them, so the text runs were repeated with the notes recorded. All 3,000 conversations came out identical. 464 tasks per run need a calculation:

| Notes in three runs | Count |
|---|---|
| Needed | 1,392 |
| Written where needed | 1,392 |
| Written where none is needed | 0 |
| Equal to the correct note | 1,374 (98.7 %) |
| Different, task still solved | 13 |
| Different, task failed | 5 |

Files: [compare-demo-v3.json](../results/stage4/compare-demo-v3.json) (`scripts/sft/compare_data.py`), [notes-demo-v3.json](../results/stage4/notes-demo-v3.json) (`scripts/sft/check_notes.py`); text runs [s0](../results/stage4/dev-sft-demo-v3-s0.json), [s1](../results/stage4/dev-sft-demo-v3-s1.json), [s2](../results/stage4/dev-sft-demo-v3-s2.json) (the repeated runs, with notes); voice runs [s0](../results/stage4/voice-dev-sft-demo-v3-s0.json), [s1](../results/stage4/voice-dev-sft-demo-v3-s1.json), [s2](../results/stage4/voice-dev-sft-demo-v3-s2.json); training [s0](../results/stage4/sft-train-demo-v3-s0.json), [s1](../results/stage4/sft-train-demo-v3-s1.json), [s2](../results/stage4/sft-train-demo-v3-s2.json); merge checks [s0](../results/stage4/merge-demo-v3-s0.json), [s1](../results/stage4/merge-demo-v3-s1.json), [s2](../results/stage4/merge-demo-v3-s2.json).

## Analysis

**The calculation failures are almost gone:** 5 in 3,000 episodes, against 66 in 2,000 with demo-v2. The tasks, the mix and the training are the same, so the notes (and the extra turn that refusals now take) are the only change.

**The five that remain follow a wrong note.** No run acts against what its note says.

- **Four are false comparisons after correct arithmetic:** "12 >= 39: allowed" for an instalment of 12 € with a minimum of 39 €. Three of them let a forbidden instalment through, one refuses an allowed one.
- **One is arithmetic:** 80 % of 113 is given as 89 instead of 90, so the customer hears a minimum that is 1 € too low.

In the 13 other cases the wrong part had no effect, for example a meter difference of 1,045 instead of 2,045 kWh, or "2027-02-31" as the end of a notice period when the customer asked for a later date. These are near misses, not proof of sound arithmetic.

**The four other text failures** do not involve a calculation. In three contacts the model confirms an IBAN with the wrong final digits (six digits read out, or "4144" for 4491). In one it translates "Hauptstraße" to "Main Street" after the customer switches to English, and writes that into the database.

**Voice gains where it fails for the same reasons as text.** Failures that also fail as text drop from 18 and 16 to 1, 1 and 0. What remains, 64 to 66 per run, is mostly out of the agent's reach: 42 to 44 belong to tasks that cannot be solved from the transcript ([EXP-015](EXP-015-voice-ceiling.md)), 22 could be solved. 87.0 % compares with a ceiling of 90.2 %.

**Predictions:**

| Prediction | Result |
|---|---|
| Text 98.5–99.7 % per run | 99.9, 99.4, 99.8 %: two of three above the range |
| At most 12 calculation failures per run | 1, 3, 1 |
| Voice 83–87 % | 87.2, 87.0, 86.8 %: one just above |
| Smaller spread between runs | Text 0.5 points against 0.6 (demo-v2) and 2.1 (demo-v1): not shown |

**Limits:**

- The agent was trained with the scripted customer that also plays the caller here. 99.7 % says that the rules and tools are learned, not that the agent copes with real callers.
- demo-v2 has two runs, not the three the protocol asks for.
- The same dev tasks have been used for every decision in stage 4. The test split has not been touched.
- The notes of the voice runs were not recorded.

## Decision

- **demo-v3 is the SFT model from here on**, for both tracks. It replaces demo-v1 as the text reference.
- **[ADR-0023](../adr/0023-calculate-before-deciding.md) is confirmed.** Evaluation reports now store the notes.
- **The scripted customer is used up as a text benchmark for trained models.** With about 3 failures in 1,000 tasks, reinforcement learning would have almost nothing to learn from. Whether a model customer is harder is measured next ([EXP-018](EXP-018-model-customer.md)), and stage 5 depends on the answer.
- **Voice needs v0.2 first:** most of what is left can only be solved if the customer can repeat and correct a request (issue #33).
- **Filtered self-generated conversations (issue #32) wait for EXP-018.** With the scripted customer there is nothing left for them to improve.

## Cost

€0 (workstation, 14.7 h, and 2.7 h for the repeated text runs).
