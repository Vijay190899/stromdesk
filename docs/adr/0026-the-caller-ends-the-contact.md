# ADR-0026: In v0.2 the caller answers every message of the agent

- **Status:** Accepted
- **Date:** 2026-12-17
- **Related:** ADR-0016, ADR-0024, EXP-008, EXP-022

## Context

In v0.1 an answer without a tool call ends the contact, because TRL ends a rollout there ([ADR-0016](0016-customer-turns-as-a-tool.md)). The prompt says so. Untrained models often ignore it: they ask for the customer number in plain text, and the contact is over. In the v0.1 dev run of Qwen3.5-2B this happens in 639 of 1,000 contacts. The score then says little about customer service, and the gain of the fine-tuning contains a part that is only a lesson about our interface.

## Options considered

1. **Keep the rule and document it.** Comparable with v0.1. The first thing the benchmark measures stays a convention that no customer would notice.
2. **The caller answers every message, whatever its channel.** The contact ends when the caller hangs up, after a handover, on an empty answer, or at the turn limit. Agents that use the tool behave as before.
3. **Remove `reply_to_customer` and use plain chat only.** The cleanest interface for evaluation. TRL's `environment_factory` then has no step where the customer speaks, so training and evaluation would use different interfaces.

## Decision

Option 2 for benchmark v0.2. The prompt asks the agent to talk through the tool and to say goodbye with a plain answer, which is true in both places. In TRL training a plain answer still ends the rollout: an agent trained there learns to use the tool and loses nothing in the evaluation.

v0.1 keeps its rule, because its numbers are published. [EXP-022](../experiments/EXP-022-plain-answers.md) measures how much the rule moves them.

## Consequences

- Scores of untrained models on v0.2 measure service, not the channel.
- A contact can go on after the agent's goodbye if the caller still wants something.
- Text next to a tool call remains a working note that the caller does not hear ([ADR-0023](0023-calculate-before-deciding.md)).
- The mode is recorded in every result file (`plain_answers`).

## Confirmation

The reference agent solves every task when all its replies are sent as plain answers (`tests/test_evaluate.py`).
