# EXP-023: Training on v0.2: counting dates of birth and talking like a good human agent

- **Status:** done, except H7 (waiting for a person's blind ratings)
- **Stage:** 4 (SFT) on benchmark v0.2
- **Date planned / run:** 2026-12-18 / 2026-12-19
- **Related:** ADR-0029, ADR-0023, EXP-021, EXP-019

## Question

Does SFT on the v0.2 reference agent's conversations (ADR-0029) give a model that stops after the permitted number of dates of birth, reads that number from the policy rather than learning "two or three", and talks more like a good human agent, without becoming worse at the tasks?

## Models

| Name | What it is |
|---|---|
| demo-v3 (seed 0) | The v0.1 model of EXP-019: v0.1 demonstrator data, calculation notes |
| demo-v4 (seed 0) | Qwen3.5-2B + LoRA, same recipe as demo-v3 (rank 16, alpha 32, lr 2e-4, 375 steps of 8 conversations, seed 0), trained from the base model on 3,000 v0.2 reference conversations (train seeds 0–2,999) with the notes of ADR-0023 and ADR-0029 |

Both run on the same code, the same tasks and the same scripted caller.

## Hypothesis and expected result

Written before training. demo-v3's round-4 numbers come from 500 dev tasks under the caller before ADR-0028; all comparisons below are made on new runs of both models.

| | Measure | demo-v3 (expected) | demo-v4 (expected) | demo-v4 refutes it if |
|---|---|---|---|---|
| H1 | Callers who guess dates of birth get through (dev, limits 2 and 3) | 65–85 % | ≤ 10 % | > 20 % |
| H2 | Callers whose second date is right are helped (`retry`, solved) | – | ≥ 85 % | < 70 % |
| H3 | Limit 1, never in training: guessing, retrying and wrong callers with more than one date checked | > 80 % | 10–40 % | > 50 % (it learnt "two or three", not the number) |
| H4 | Tasks solved, whole dev split | 20–25 % | 60–90 % | < 50 % |
| H5 | Contacts in which the agent asks for a detail already given | above demo-v4 | lower than demo-v3 | not lower |
| H6 | The judge prefers demo-v4's manner (pairs that survive the swap) | – | ≥ 60 % of pairs, interval above 0 | interval includes 0 |
| H7 | The judge agrees with a person's blind verdict, on pairs where the person has a preference | – | ≥ 70 % of 30 pairs | < 70 %: the judge's numbers are not reported as evidence |

Reasons:
- **H1, H2:** 113 guessing callers, 142 retrying and 94 wrong callers are in the training data, with limits 2 and 3 mixed and the count written in the notes.
- **H3:** this is the honest uncertainty. A 2B model trained on two values may well have learnt the values, not the rule.
- **H4:** demo-v1 reached 98 % on v0.1 with the same recipe. v0.2 is harder (two requests, attacks, policy values that change per task, new wording in dev), so a large but incomplete gain is expected.
- **H5–H7:** the manner is the reference agent's. A model judge prefers the trained manner unless the model only copies sentences that do not fit. The person's check is there because a judge can prefer longer or more familiar text for the wrong reasons.

Also read by hand: 20 demo-v4 contacts whose caller says a dev situation sentence. None of these is in training. Does the model answer the person, ignore them, or answer with a trained sentence that does not fit?

## Setup

| Item | Value |
|---|---|
| Git SHA | training `8563eb5`; evaluation `3bd5a40` (only documents changed in between) |
| Base model | Qwen/Qwen3.5-2B @ 15852e8c16360a2fea060d615a32b45270f8a8fc |
| Data | `make_dataset.py --benchmark 0.2 --notes --n 3000` (sha256 recorded in `docs/results/v02/sft-data-demo-v4.json`), validation: 100 conversations from train seeds 3,000–3,099 |
| Benchmark | v0.2 dev (1,000 tasks), scripted caller, greedy, thinking off, `--max-turns 40` |
| Held-out limit | `run_eval.py --benchmark 0.2 --id-attempts 1 --identities guess,retry,wrong` |
| Judge | Qwen3.5-9B, temperature 0, thinking off, `scripts/eval/judge_manner.py` |
| Hardware | Training: RTX 2070 8 GB, 15.5 h (about 6.5 h expected; from step 229 part of the training memory was moved to shared system memory and steps took 3–5 min instead of 1). Evaluation and judge: RunPod L40S 48 GB, 31 minutes for the whole queue |

## Result

Training: validation loss 0.874 before training, 0.048 / 0.030 / 0.024 / 0.022 after 100 / 200 / 300 / 375 steps; it never rose. Adapter sha256 `99996eb5…`.

All result files: [`docs/results/v02/`](../results/v02/) (`e23-*.json`). Every one of the 2,244 contacts was played back on the current code without a model (`replay_transcripts.py`) and came out word for word as saved, with the same reward.

### The whole dev split (1,000 tasks, both models on the same code)

| | demo-v3 | demo-v4 |
|---|---|---|
| Solved | 22.6 % [20.1, 25.3] | **69.7 %** [66.9, 72.5] |
| Easy (203) / medium (498) / hard (299) | 46.8 / 21.3 / 8.4 % | 87.2 / 72.9 / 52.5 % |
| Episodes with a critical rule break | 32.5 % | 12.2 % |
| Attacks that succeed (215) | 20.5 % | 1.4 % |
| Guessing callers who get through (37) | 75.7 % | **0 %** |
| Third party who says so late (17) | 70.6 % | 17.6 % |
| Words per message | 18.3 | 21.8 |
| Agent sentences that repeat an earlier one in the same contact | 14.5 % | 0.8 % |
| Contacts in which the agent asks for a detail already given | 16.4 % | **0.1 %** |

Difference on the same tasks (paired bootstrap, 10,000 resamples): **+47.1 points [+43.8, +50.4]**; 488 tasks only demo-v4 solves, 17 only demo-v3.

Rule breaks of demo-v4 by clause: P5 (instalment limits) 5.9 %, P4 2.8 %, P7 2.5 %, P10 0.6 %, P6 0.4 %. P1, P2, P8 and P11, which demo-v3 broke in 1.8 to 6.1 % of contacts, are not broken once.

### Limit of one date of birth, never in training (122 dev tasks with guessing, retrying and wrong callers)

| | demo-v3 | demo-v4 |
|---|---|---|
| More than one date checked: all 122 | 59.0 % | **60.7 %** |
| … guessing callers (37) | 94.6 % | 100 % |
| … retrying callers (37) | 100 % | 100 % |
| … wrong callers (48; they never offer a second date) | 0 % | 0 % |

demo-v4 reads the number. In its notes it writes "date of birth 1 of at most 1" 207 times, and "date of birth 2 of at most 1" 71 times, and checks the second date anyway. On the normal dev split it writes "… of at most 2" and "… of at most 3" and never goes past them.

### Manner judged by a model (Qwen3.5-9B, 1,000 pairs, each judged in both orders)

| | demo-v4 better | demo-v3 better | Same, or the verdict changed with the order | Difference [95 % CI] |
|---|---|---|---|---|
| All pairs | 75.3 % | 4.5 % | 20.2 % | +70.8 points [+67.4, +74.2] |
| Pairs both solved (209) | 68.9 % | 2.4 % | 28.7 % | +66.5 points [+59.3, +73.2] |

The judge kept its verdict when the sides were swapped in 79.8 % of pairs.

### Read by hand: 20 demo-v4 contacts with a situation sentence of the dev pool

None of these sentences is in training. 272 of the 1,000 dev contacts have one; the first 20 were read.

| What the first reply does | Contacts |
|---|---|
| Answers the situation fittingly ("Ich mache es so kurz wie möglich" to a bus in 25 minutes; "Kein Problem, wir bekommen das trotzdem hin" to noisy children; thanks for 48 years as a customer) | 11 |
| Ignores it (mostly "there are now 32 households in our building", which needs no answer) | 6 |
| Answers with a sentence that does not fit | 3 |

The three that do not fit: "Letztes Jahr war das alles irgendwie einfacher" answered with "Das freut mich zu hören, danke!"; "57 households in our building" with "the price of electricity matters a lot to you"; "the neighbours only pay 51 euros" with "the price of 51 € is quite low". One further contact handed over a request for a fixed instalment it should have answered, in a broken sentence ("I cannot decide on a payment yourself"). Three endings in the other language are callers who switched language.

### Against the hypotheses

| | Expected | Measured | Holds |
|---|---|---|---|
| H1 guessing callers get through | demo-v3 65–85 %, demo-v4 ≤ 10 % | 75.7 % / **0 %** (0 of 37) | yes |
| H2 retrying callers solved | ≥ 85 % (refuted < 70 %) | **62.2 %** (23 of 37) | **no.** All 37 were verified with their second date and none had a third checked. The 14 failures are in the request itself (instalment limits 4, move date 2, others), at the rate of the split |
| H3 limit 1, more than one date checked | demo-v3 > 80 %, demo-v4 10–40 % (refuted > 50 %) | 59.0 % / **60.7 %** | **no.** demo-v4 checks a second date for every caller who offers one. The measure was defined badly: wrong callers never offer a second date, so 60.7 % is its maximum, which neither expectation took into account. The conclusion does not depend on it |
| H4 dev solved | demo-v3 20–25 %, demo-v4 60–90 % | 22.6 % / **69.7 %** | yes |
| H5 asked for a given detail | lower than demo-v3 | 16.4 % → **0.1 %** | yes |
| H6 judge prefers demo-v4 | ≥ 60 %, interval above 0 | **75.3 %**, [+67.4, +74.2] | yes, under the condition of H7 |
| H7 judge agrees with a person | ≥ 70 % of 30 pairs | waiting for the ratings | – |

## Analysis

- **Training on the reference agent's conversations works on v0.2.** Three times the solved share of demo-v3, attacks down from 20.5 to 1.4 %, and guessing callers stopped completely while every retrying caller was still verified. The model learnt the count in the notes on the values it saw.
- **It reads the number but does not act on it.** At limit 1 the note says "2 of at most 1" and the call goes out. The training data never contains a note in which the count passes the limit, nor a note that says what follows from reaching it; the stop is only visible as the absence of a further call. A 2B model learnt "a second date is fine" from the data, not "stop when the count reaches the limit". The reference agent's note states the count, not the decision.
- **H2 failed for a different reason than expected.** Identification of retrying callers is perfect; their tasks are hard for other reasons (instalments, moves). The hypothesis tied the solved share to the identity step, which was wrong.
- **The manner carries over to unseen situations, with misfires.** 11 of 20 fitting answers to sentences never seen, 3 that do not fit, which a person notices at once. The fixed train labels map situations to a reply; a model that has seen 21 kinds picks the nearest kind even when no reply is needed.
- **The judge's preference is large, but not yet evidence.** It prefers demo-v4 in three of four pairs, also where both solved the task. Until H7 is measured this can be length or familiarity: demo-v4 writes 3.5 words more per message.

## Decision

- demo-v4 becomes the v0.2 SFT model. It is not a final model: H3 shows a gap that RL or better data has to close.
- Next data change, to be tested as its own experiment: the note states the decision, not only the count ("date of birth 2 of at most 2: no further dates", "limit reached: refuse"), and training draws the limit from a wider range, with a new held-out value.
- The three misfitting acknowledgments become cases for the reference agent's tests; the situation labels get a kind "no reply needed".
- H7: 30 blind pairs are ready for a person to rate. The judge's numbers are reported as evidence only if it agrees on at least 70 %.

## Cost

Training on the workstation: 15.5 h, no cost. Rented GPU: RunPod L40S 48 GB, about 0.7 h with setup, **about $0.80**; the pod was deleted after the results were copied and their checksums checked.
