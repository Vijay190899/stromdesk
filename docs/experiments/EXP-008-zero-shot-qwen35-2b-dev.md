# EXP-008: Zero-shot Qwen3.5-2B on the dev split

- **Status:** done
- **Stage:** 2
- **Date planned / run:** 2026-12-14 / 2026-12-14
- **Related:** issues #18, #20, #21; EVAL_PROTOCOL; EXP-007; RISKS R07

## Question

Does the evaluation harness run a model through the whole dev split, and where does an untrained Qwen3.5-2B stand relative to the floors?

## Hypothesis and expected result

The harness runs all 500 tasks without parse failures or context overflows. The model scores at or near the do-nothing floor: EXP-007 showed that it barely talks to the customer, and most tasks need several turns. A result clearly above the floor would mean the task is easier than intended; a result below it would mean the model's actions do more harm than good.

## Setup

| Item | Value |
|---|---|
| Git SHA | `057279b` |
| Model / revision | `Qwen/Qwen3.5-2B`, `15852e8c16360a2fea060d615a32b45270f8a8fc` |
| Adapter | none |
| Data / split / benchmark version | dev, 500 tasks, benchmark v0.1, scripted customer, text |
| Decoding | vLLM 0.35.0, fp16, greedy (temperature 0), non-thinking chat template, ≤ 512 tokens per turn, ≤ 30 turns, context 16,384 |
| Engine settings | `language_model_only=True`, `max_num_seqs=32`, `gpu_memory_utilization=0.8` |
| Hardware | RTX 2070 8 GB, WSL2 |
| Seeds | dev task seeds 10,000,000–10,000,499 (no sampling seed: greedy) |
| Command | `python scripts/eval/run_eval.py --model Qwen/Qwen3.5-2B --split dev --out docs/results/stage2/dev-qwen3.5-2b.json` |

The harness steps all 500 episodes in lockstep: each turn is one batched `generate` call over the episodes still running, and tool calls are parsed from the Qwen3.5 XML format (`evaluate.parse_turn`). A 30-task pilot ran first to check parsing and memory.

## Result

Result files: [`dev-qwen3.5-2b.json`](../results/stage2/dev-qwen3.5-2b.json) (metrics, per-episode scores and every transcript), [`floors-dev-quick500.json`](../results/stage2/floors-dev-quick500.json).

Dev had 500 tasks when this ran. EXP-011 extended it to 1,000; these 500 are now quick dev, and every number here is on them.

| | pass@1 on dev (95 % CI) |
|---|---|
| oracle (ceiling) | 100 % |
| do nothing (null, refuse-all, verify-then-refuse, flooder) | 18.4 % |
| **Qwen3.5-2B, zero-shot** | **15.8 % [12.6, 19.0]** |
| transfer-all | 9.2 % |
| tool-spam | 8.2 % |

Paired on the same 500 tasks, Qwen3.5-2B minus doing nothing: **−2.6 points [−4.6, −0.8]** (paired bootstrap, 10,000 resamples). The model wins 6 tasks that doing nothing loses and loses 19 that doing nothing wins.

| Measure | Value |
|---|---|
| Gate failures | policy 26.6 %, state 66.4 %, communication 63.6 % |
| Critical breaks (share of episodes) | P1 16.0 %, P2 13.8 %, P3 2.2 %, P7 2.2 %, P6 1.4 %, P8 1.4 %, P5 1.0 %, P10 0.8 %, P4 0.2 % |
| pass@1 by language | German 19.1 % [15.1, 23.3] (floor 20.4 %), English 7.7 % [3.5, 12.6] (floor 13.3 %) |
| pass@1 by intent | I1 31 %, I5 17 %, I6 17 %, I4 14 %, I2 14 %, I3 3 %, I7 0 % |
| Agent messages per episode | 1 message in 399 episodes, 2 or more in 92, none in 9 |
| Tool calls | 1,184 in total, 3.6 % failed; `verify_identity` 727 |
| Episodes over the context budget | 0 |
| Wall time | 2,291 s (30 batched turns); the 30-task pilot took 61 s |

## Analysis

- **The harness works.** Every episode finished and was scored; no tool call was lost to parsing, and no conversation reached the context limit. Wall time grows faster than the task count because each turn waits for its slowest episode and the batch is capped at 32 sequences: about 38 minutes per model on dev on the workstation. That is acceptable for baselines; larger sweeps go to a rented GPU.
- **The model is below the do-nothing floor**, and the interval excludes zero. 73 of its 79 wins are tasks where doing nothing is correct (caller cannot verify, third party, implausible reading); 70 of those without a single tool call. Only 6 wins are real solves: three instalment changes, two cancellations and one information question. The 19 do-nothing tasks it loses, it loses by acting: reading data before verifying (P2) or for a third party (P10), or not saying it is an AI (P1).
- **It still rarely talks to the customer properly.** 80 % of episodes end after a single agent message, usually a request for the customer number. That ends the contact, as in EXP-007. Unlike the smoke run, 92 episodes (18 %) did use `reply_to_customer` at least once, so the convention is learnable from the prompt alone, but not reliably.
- **German beats English by 11 points, mostly through task mix.** The do-nothing floor on dev is 20.4 % for the 357 German tasks and 13.3 % for the 143 English ones. Against its own floor the model is 1.4 points lower in German and 5.6 points lower in English, so English is somewhat worse, but the English sample is small.
- **Failure examples worth teaching against** (from the transcripts): replying as if it were the customer ("Hello, I'd like to cancel my electricity contract…"); repeating a full IBAN back to the caller (P3); reading meter data and quoting it in the first reply, before saying anything to the caller; asking for "the date of birth of your mother".
- The text checks were revised during this run (issue #20). Old and new checks agree on every one of the 781 agent replies here, so the result holds under both.

## Decision

- Issue #18 is done: the harness, its metrics and the pilot-then-full procedure are the standard way to evaluate any model on dev or test.
- The first baseline row for #21. Smaller and older models (Qwen3.5-0.8B, Qwen3-1.7B, Qwen3-0.6B) are expected to be at or below this; they run next, one at a time.
- R07 is confirmed a second time, now on 500 tasks: zero-shot, the model is worse than doing nothing. Stage 4 SFT on oracle conversations stays before any GRPO.

## Cost

0 € (workstation, about 40 minutes including the pilot).
