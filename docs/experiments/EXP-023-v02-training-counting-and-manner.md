# EXP-023: Training on v0.2: counting dates of birth and talking like a good human agent

- **Status:** planned
- **Stage:** 4 (SFT) on benchmark v0.2
- **Date planned / run:** 2026-12-18 / –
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
| Git SHA | (filled in at the run) |
| Base model | Qwen/Qwen3.5-2B @ 15852e8c16360a2fea060d615a32b45270f8a8fc |
| Data | `make_dataset.py --benchmark 0.2 --notes --n 3000` (sha256 recorded in `docs/results/v02/sft-data-demo-v4.json`), validation: 100 conversations from train seeds 3,000–3,099 |
| Benchmark | v0.2 dev (1,000 tasks), scripted caller, greedy, thinking off, `--max-turns 40` |
| Held-out limit | `run_eval.py --benchmark 0.2 --id-attempts 1 --identities guess,retry,wrong` |
| Judge | Qwen3.5-9B, temperature 0, thinking off, `scripts/eval/judge_manner.py` |
| Hardware | (filled in at the run) |

## Result

–

## Analysis

–

## Decision

–

## Cost

–
