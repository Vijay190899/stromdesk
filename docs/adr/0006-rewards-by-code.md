# ADR-0006: Rewards computed by code as gates; no LLM judge

- **Status:** Accepted
- **Date:** 2026-12-13
- **Related:** [ENVIRONMENT_SPEC §5](../ENVIRONMENT_SPEC.md#5-reward)

## Context

RL optimises whatever the reward measures. LLM judges are noisy, can be exploited, and differ across versions. Weighted sums of partial scores let a policy trade a broken rule for progress elsewhere. Published work reports that RL raises reward hacking sharply in tool-use environments unless the environment is hardened.

## Options considered

1. **LLM judge**: flexible; noisy, exploitable, costly.
2. **Weighted sum of partial checks**: dense signal; allows trading violations against progress.
3. **Product of hard gates** (policy × final state × communication): strict, sparse, hard to game.

## Decision

Reward = G_policy × G_state × G_communication, each 0 or 1, computed by code. Partial progress is logged as diagnostics. A shaping term of at most 0.1 may be used early in GRPO and is disclosed per run.

## Consequences

- Sparse reward: small models may rarely succeed, so SFT precedes GRPO and the curriculum starts with single-intent tasks.
- Communication must be checkable without a judge: required facts are matched after normalising dates, numbers and amounts.

## Confirmation

Floors (null, refuse-all, random, spam) measured in stage 1; a reward-hacking audit before stage 5.
