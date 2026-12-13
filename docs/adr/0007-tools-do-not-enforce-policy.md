# ADR-0007: Tools log policy breaches instead of blocking them

- **Status:** Accepted
- **Date:** 2026-12-13

## Context

If `update_installment` refused to run before identity verification, an agent could never break that rule, and the benchmark could not tell an agent that follows policy from one that relies on the tools to stop it.

## Decision

Tools carry out every syntactically valid call and append an event to the log. The policy engine evaluates the log and records violations with clause ID and severity. This follows τ-bench, whose tools also do not enforce policy.

## Consequences

- Policy adherence is measured, per clause.
- Tools stay simple; the rules live in one place (`policy/`).
- Deployment would need guardrails that this research environment intentionally lacks; the documentation states this.

## Confirmation

Unit tests show each critical clause can be violated through the tools and is detected by the policy engine.
