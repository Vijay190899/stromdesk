# ADR-0002: Domain: customer service of a fictional German electricity supplier

- **Status:** Accepted
- **Date:** 2026-12-13
- **Related:** [PRIOR_ART](../PRIOR_ART.md)

## Context

The environment needs a domain whose correct outcomes a program can check, whose rules are concrete, and which is not already covered by existing agent benchmarks.

## Options considered

1. **Energy supplier (Germany)**: concrete, checkable rules from statute (notice periods, instalments, self-reading, moving); identity verification and data protection; large real demand for customer-service automation in German-speaking markets; not covered by τ-bench, τ²-bench or Ticket-Bench.
2. **Telecom**: covered by τ²-bench.
3. **Insurance**: rules are less uniform and harder to encode without real policy documents.
4. **Public administration**: high value, but rules vary by authority and state.

## Decision

A fictional German household electricity supplier, *Musterwerk Energie*, with a policy simplified from StromGVV, EnWG, BGB and the EU AI Act.

## Consequences

- Policy clauses cite their legal source; the benchmark states that it is not legal advice.
- Dates and deadlines need a fixed simulated "today" per task.
- No real supplier's name, branding or tariffs are used.

## Confirmation

Every policy clause has a source and at least one task that exercises it.
