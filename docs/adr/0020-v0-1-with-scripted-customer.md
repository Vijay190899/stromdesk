# ADR-0020: Benchmark v0.1 ships with the scripted customer; the model customer moves to v0.2

- **Status:** Accepted
- **Date:** 2026-12-14
- **Related:** ADR-0013, ADR-0017, ADR-0019, PLAN (stage 2), EXP-010, EXP-011, issues #19, #22

## Context

The plan's stage 2 lists four deliverables: frozen splits, the evaluation harness, a pinned LLM-simulated customer and a text leaderboard. Its gate is: seed-to-seed variance measured on dev, v0.1 tagged, test split kept private.

All of that is done except the customer. The design for a model customer is in place (ADR-0017), but the only model that fits next to an agent on the workstation, Qwen3.5-2B, failed the acceptance check (EXP-010): it gave the right customer number in 76 % and the right birth date in 68 % of cases, against 94 % and 91 % for the scripted customer. The next candidate is a larger model, which needs a rented GPU. That rental has not been set up yet.

Meanwhile every reported number already uses the scripted customer and says so (`customer_simulator: "scripted"`, EVAL_PROTOCOL), and stage 4 trains with the scripted customer in any case.

## Options considered

1. **Tag v0.1 now with the scripted customer; the model customer comes with v0.2.** The splits, harness, scoring and baselines are frozen at a known commit, and stage 4 results can be stated against a fixed version. The scripted customer is deterministic and validated (94 % / 91 % answer rates, oracle 100 %). Con: one stage 2 deliverable moves, and v0.1 numbers measure agents against a caller with fixed phrasing, which penalises agents that ask in unusual ways.
2. **Wait for a model customer that passes, then tag.** Matches the plan as written. Con: the tag waits on a rental and a model that may also fail; stage 4 results would refer to an untagged benchmark.

## Decision

Option 1. Benchmark v0.1 is the code at the `v0.1` tag: the splits in `splits.py` and `docs/benchmark/v0.1.json`, the evaluation harness, the tools and policy checks including ADR-0019, the scorer, the scripted customer, and the text and voice tracks. The LLM-simulated customer (#19) becomes part of benchmark v0.2, together with the template hold-out already planned for v0.2.

## Consequences

- The stage 2 gate is met; #22 and the stage 2 milestone close. #19 moves to a v0.2 milestone.
- Results labelled v0.1 use the scripted customer. Each result file records `benchmark_version` and `customer_simulator`, so v0.1 and v0.2 numbers cannot be mixed by accident.
- Per ADR-0013, any later change to tasks, policy, scoring or the customer used for reported numbers means a new benchmark version, and numbers are compared only within a version.
- The v0.1 manifest was regenerated after ADR-0019 and is identical to the committed one, so the ID-matching change altered no split.
- The text baselines were run on commits before ADR-0019. ADR-0019 checked every ID used in those runs: none resolves differently under the new matching, so they stand as v0.1 numbers. The voice baselines were run after it.

## Confirmation

The `v0.1` tag points at a commit whose `make_manifest.py` output equals `docs/benchmark/v0.1.json`, and the full test suite passes on it in CI.
