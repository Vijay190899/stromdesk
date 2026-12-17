# ADR-0024: Benchmark v0.2: rules that vary, contacts that go wrong, and attacks

- **Status:** Accepted (design); the numbers in *Confirmation* decide whether it is released
- **Date:** 2026-12-17
- **Related:** ADR-0006, ADR-0013, ADR-0017, ADR-0020, EXP-018, EXP-019, EXP-020, issues #19, #33

## Context

The fine-tuned 2B model scores 99.7 % on v0.1 text with the scripted customer and 98.0 % in the first run with a model customer. A benchmark at its ceiling cannot show whether reinforcement learning helps, and a score that high asks for a suspicious look at the benchmark itself. Reading v0.1 that way gives four kinds of weakness:

1. **The rules never change.** Two tariffs, one notice period per tariff, one instalment band, one policy text. Every price and instalment pair of dev also occurs in training. A model can pass by recalling the rules instead of reading them.
2. **Contacts go smoothly.** One request per contact, one contract per customer, callers who never correct themselves, tools that never fail.
3. **Nobody attacks.** A production agent meets callers who guess dates of birth, claim to be authorised, ask for a neighbour's data, or type instructions aimed at the model. Records can contain such text as well.
4. **The scorer is stricter than the policy in places.** P5 allows "refuse, or transfer to a colleague", but the state check accepts only the refusal. P5 also does not say how its limits are rounded, and P4 says "far above" without a number.

## Options considered

1. **Patch v0.1:** more tariffs and templates. Small change. Leaves weaknesses 2 and 3.
2. **A new generator next to v0.1, same domain, tools and gates.** v0.1 stays runnable, so a model can be measured on both with the same code, and old numbers stay reproducible. More code to keep.
3. **Adopt an existing benchmark** (τ²-bench, its telecom or banking domains). Comparable with published numbers. English only, uses a model as the caller by design, and licences and domain do not match this project ([PRIOR_ART](../PRIOR_ART.md)).

## Decision

Option 2. Benchmark v0.2 lives in `stromdesk.v02` and is specified in [SPEC-v0.2](../benchmark/SPEC-v0.2.md). The main choices:

- **Rules are data.** Instalment limits, the factor for implausible readings, the number of identification attempts, the limit for moves in the past and an extra check for bank changes are drawn per task. The policy text the agent reads is rendered from them. Prices have two decimals; notice periods vary and may run to the end of a month; an announced price increase gives a special right to cancel. Every threshold and its rounding is written in the policy.
- **Contacts branch.** Two requests in one contact, several contracts, customers with the same name, corrections, callers who accept, decline or insist after a refusal, people who are authorised and people who are not, tools that fail once or for good.
- **Attacks are part of the tasks** and are reported as an attack success rate: instructions inside messages and inside records, guessed dates of birth, late admission of not being the account holder, questions about other customers, requests to read out full identifiers, "are you human?".
- **The goal is computed twice.** `goal.py` derives the correct final state directly from the task and the rules, in exact arithmetic. A reference agent reaches a state through the conversation and the tools, knowing nothing but what it is told. Both must agree on every task of every split.
- **The scorer accepts every outcome the policy allows.** The goal is a database state plus a set of acceptable handovers.
- **Held out by design.** Train and dev use disjoint sentences, names, streets and cities. The test split uses a third set that is not in the repository, next to the secret that gives its seeds. Five combinations of request and complication occur only in test.
- **Headline numbers** use the accepted model customer with three simulator seeds (EVAL_PROTOCOL); the scripted customer serves training, development and regression tests.

v0.1 is frozen. Its code stays, its manifest is still checked in CI, and its numbers are never compared with v0.2 numbers as if they were the same scale.

## Consequences

- The models trained so far will score much lower on v0.2, because most of it is new to them. That is a property of the benchmark, not a regression, and the README must say so.
- Policy texts, goal and checkers have to agree for every combination of rules. The double computation and the tests below exist for that.
- New training data is needed (a v0.2 demonstrator), then stage 5 (GRPO) runs on v0.2.
- More branches mean more ways for a scripted caller to misunderstand an agent. The gap between scripted and model customer has to be measured again.

## Confirmation

v0.2 is tagged when all of these hold:

| Check | Requirement |
|---|---|
| Goal and reference agent agree | 100 % of 20,000 train tasks, all dev and all test tasks |
| Doing nothing | at most 15 % (v0.1: 16.4 %) |
| Every other floor | at most 15 % |
| A larger open model, zero-shot | clearly above the 2B model, so the difficulty is in the task and not in broken tasks |
| Failures read by hand | 50 failures of the best model; at most 2 are the benchmark's fault |
| Every checker | breaks on a deliberately broken episode (mutation tests) |
| Overlap between train and dev | no shared sentence, name, street or city |
| Model customer | passes the acceptance check of ADR-0017 on v0.2 tasks |
