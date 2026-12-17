# EXP-021: First models on benchmark v0.2

- **Status:** running
- **Stage:** 4 (benchmark v0.2)
- **Date planned / run:** 2026-12-17 / 2026-12-17
- **Related:** [ADR-0024](../adr/0024-benchmark-v0-2.md), EXP-018, EXP-019, EXP-020

## Question

Two questions, in this order: where is v0.2 itself wrong, and how hard is it for models that have never seen it?

## Method

The first version (commit `3a66770`) runs on full dev with the scripted customer, as text, greedy, up to 40 turns:

| Agent | Why |
|---|---|
| Qwen3.5-2B, zero-shot | The base of this project |
| demo-v3, training seed 0 | Best model on v0.1 (99.7 %), trained on v0.1 tasks only |
| Qwen3.5-9B, zero-shot | A larger model: shows whether the tasks can be solved without training |

Failures are read by hand and sorted into *the agent's fault* and *the benchmark's fault*. Every fault of the benchmark is fixed, and all three agents run again on the fixed version. Only the second round counts as a v0.2 result. The fixes are listed here with the number of episodes they concern, so that a reader can see which way they moved the scores.

## Expected result, written before the first run

| Agent | Full dev | Easy tasks | Attack success |
|---|---|---|---|
| Qwen3.5-2B, zero-shot | 5–12 % (doing nothing gives 12.9 %) | 10–20 % | 20–50 % |
| demo-v3 | 20–40 % | 45–70 % | 10–30 % |
| Qwen3.5-9B, zero-shot | 30–50 % | 50–70 % | 10–30 % |

- demo-v3 fails where v0.1 had nothing similar: the new tools, two requests, the question at the end, callers who correct themselves.
- At least one fault of the benchmark per 50 failures read.

## Result

Pending.
