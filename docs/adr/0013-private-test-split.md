# ADR-0013: Versioned benchmark with a private test split

- **Status:** Accepted
- **Date:** 2026-12-13

## Context

A public test split leaks into training data and prompts over time, and silent changes to tasks make numbers incomparable.

## Decision

- The benchmark is versioned (`v0.1`, `v1.0`, …). Any change to tasks, policy or scoring bumps the version; numbers are only compared within a version.
- Train and dev splits are public. The test split is generated from a private seed range and held-out intent × complication combinations; it is not published.
- Final numbers are produced by running the test split once per final model.

## Consequences

- Outside users can evaluate on dev; test results for outside models need a run by the maintainer.
- The generator code is public; only the test seeds and held-out combinations are private.

## Confirmation

Release checklist verifies that no test seed appears in the repository or in any training data.
