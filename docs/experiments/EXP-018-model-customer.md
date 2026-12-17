# EXP-018: A larger model as the customer, and the agents measured with it

- **Status:** planned (needs a rented GPU)
- **Stage:** 4 (benchmark v0.2)
- **Date planned / run:** 2026-12-15 / –
- **Related:** issue #19, ADR-0017, ADR-0020, EXP-010, EXP-014, EXP-016, EXP-019
- **Plan changed on 2026-12-16, before the run:** demo-v3 (EXP-019) takes the place of demo-v1, and every training run meets another simulator seed. Six runs instead of nine

## Question

Does a larger model pass the acceptance checks for the simulated customer, and how much of the SFT models' dev result remains when the caller no longer speaks in fixed phrasings?

## Hypothesis and expected result

Written before the run:

- **Customer:** at least one candidate is accepted. Qwen3.5-2B gave the right customer number in 76 % of cases because it swapped roles or forgot the question; larger models should rarely do this.
- **SFT models (text, full dev):** 80–93 % with the model customer, against 99.7 % (demo-v3) and 96.7 % (demo-v2) with the scripted one. The opening message stays scripted, so most of the loss should come from the turns after it: answers that give several values at once, refuse, or ask something back.
- **Zero-shot model:** within 3 points of its scripted result (16.6 %). It fails before the customer's wording matters.
- **demo-v3 above demo-v2** by 1–4 points: the calculations stay the same whoever the caller is, but other failures are added.

A result above 95 % for demo-v3 would mean that the scripted customer was not the reason for the high score.

**What follows for stage 5**, fixed before the run: reinforcement learning needs tasks that the SFT model sometimes fails. With the scripted customer there are almost none left as text (EXP-019). If demo-v3 scores below 95 % with the accepted customer, GRPO trains against a model customer. Above that, v0.2 has to become harder first.

## Setup

| Item | Value |
|---|---|
| Candidates, in this order | Qwen3.5-9B @ `c2022362`, Qwen3.5-35B-A3B-GPTQ-Int4 @ `3af5ca29`, Qwen3.5-27B-FP8 @ `97f5941b` |
| Choice | The first candidate that meets all thresholds of [ADR-0017](../adr/0017-llm-simulated-customer.md#validation) on dev tasks 100–299, simulator seeds 0, 1 and 2, with the oracle as agent. Later candidates are not tried, and agent results play no part in the choice |
| Agents | demo-v3 (training seeds 0, 1, 2), demo-v2 (training seeds 0, 1), Qwen3.5-2B zero-shot; fp16, greedy, thinking off |
| Evaluation | Benchmark v0.1 tasks, text, full dev (1,000), 6 runs. Training seed *n* meets simulator seed *n*, so the spread between runs covers both; zero-shot uses simulator seed 0. Reported per data set as the mean over its runs, with the paired difference to the scripted runs of the same models. demo-v3 and demo-v2 are compared on seeds 0 and 1 |
| Parity check | demo-v3 (seed 0) with the scripted customer on quick dev, compared with the workstation's run. At least 98 % of the 500 tasks must get the same score, otherwise the machine's results are not compared with earlier ones |
| Audit | Leaked and invented values are counted in every run. Failures in episodes with an invented value are listed separately |
| Hardware | 1 × L40S 48 GB (rented): the customer in its own vLLM server, the agent next to it |
| Command | `bash scripts/gpu/model_customer.sh` ([RENTED_GPU](../RENTED_GPU.md)) |

**Known limit:** every candidate belongs to the same model family as the agent. The caller may therefore phrase things in a way the agent finds easy.

## Result

Pending.

## Analysis

Pending.

## Decision

Pending.

## Cost

Estimate: 5–8 h, $6–10. Spending limit for this experiment: $15.
