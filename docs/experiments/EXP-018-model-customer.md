# EXP-018: A larger model as the customer, and the agents measured with it

- **Status:** planned (needs a rented GPU)
- **Stage:** 4 (benchmark v0.2)
- **Date planned / run:** 2026-12-15 / –
- **Related:** issue #19, ADR-0017, ADR-0020, EXP-010, EXP-014, EXP-016

## Question

Does a larger model pass the acceptance checks for the simulated customer, and how much of the SFT models' dev result remains when the caller no longer speaks in fixed phrasings?

## Hypothesis and expected result

Written before the run:

- **Customer:** at least one candidate is accepted. Qwen3.5-2B gave the right customer number in 76 % of cases because it swapped roles or forgot the question; larger models should rarely do this.
- **SFT models (text, full dev):** 80–93 % with the model customer, against 98.2 % (demo-v1) and 96.4 % (demo-v2) with the scripted one. The opening message stays scripted, so most of the loss should come from the turns after it: answers that give several values at once, refuse, or ask something back.
- **Zero-shot model:** within 3 points of its scripted result (16.6 %). It fails before the customer's wording matters.
- **demo-v1 and demo-v2** differ by less than 4 points.

A result above 95 % for demo-v1 would mean that the scripted customer was not the reason for the high score.

## Setup

| Item | Value |
|---|---|
| Candidates, in this order | Qwen3.5-9B @ `c2022362`, Qwen3.5-35B-A3B-GPTQ-Int4 @ `3af5ca29`, Qwen3.5-27B-FP8 @ `97f5941b` |
| Choice | The first candidate that meets all thresholds of [ADR-0017](../adr/0017-llm-simulated-customer.md#validation) on dev tasks 100–299, simulator seeds 0, 1 and 2, with the oracle as agent. Later candidates are not tried, and agent results play no part in the choice |
| Agents | demo-v1, demo-v2, Qwen3.5-2B zero-shot; fp16, greedy, thinking off |
| Evaluation | Benchmark v0.1 tasks, text, full dev (1,000), simulator seeds 0, 1 and 2: 9 runs. Reported as the mean over seeds, with the paired difference to the scripted run of the same agent |
| Parity check | demo-v1 with the scripted customer on quick dev, compared with the workstation's run. At least 98 % of the 500 tasks must get the same score, otherwise the machine's results are not compared with earlier ones |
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
