# ADR-0001: Record architecture decisions

- **Status:** Accepted
- **Date:** 2026-12-13

## Context

stromdesk is built in public and its results depend on many design choices (reward, splits, models, precision). Readers must be able to see why each choice was made and what it was compared against.

## Decision

Record every decision that affects the environment, the benchmark, training or reported results as an ADR in `docs/adr/`, in shortened MADR format. Decisions are superseded, never rewritten.

## Consequences

- Every result can be traced to the decisions it depends on.
- A small writing cost per decision.

## Confirmation

Each stage gate review checks that the stage's decisions have ADRs.
