# ADR-0010: Compute split between workstation and rented GPUs; €100 cap

- **Status:** Accepted
- **Date:** 2026-12-13
- **Related:** [COMPUTE](../COMPUTE.md)

## Context

The workstation GPU (RTX 2070, 8 GB, fp16 only) can run development and small runs but not 4B GRPO. Renting for everything would bill hours spent writing and debugging code.

## Options considered

1. **Everything rented**: simplest environment; estimated €150–350, more if runs are left on.
2. **Split**: workstation for development and debugging; rented GPU for reported runs; estimated €60–100.
3. **Workstation only**: free; restricts results to ≤ 2B and slows iteration.

## Decision

Split, with a €100 cap on rented compute and API calls.

## Consequences

- Comparisons are only made between runs on the same machine class with a frozen config.
- Same lockfile on every machine; precision fixed to fp16 everywhere.
- Every experiment record carries its cost; spending stops at the cap until an ADR revises it.

## Confirmation

Cost log in [COMPUTE](../COMPUTE.md) reviewed at each stage gate.
