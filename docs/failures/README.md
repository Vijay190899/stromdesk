# Failures

Post-mortems for anything that broke, misled, or wasted more than an hour of work or compute: crashed or diverged runs, wrong results that were reported internally, environment bugs, reward hacks found after the fact.

Blameless format: what happened, why, how it was found, what changed so it does not happen again.

File name: `FAIL-NNN-short-slug.md`. Template: [TEMPLATE.md](TEMPLATE.md).

## Index

| ID | Title | Date | Severity | Fixed in |
|---|---|---|---|---|
| [001](FAIL-001-customer-audit-excused-inventions.md) | The audit of the model customer excused values that the agent had made up | 2026-12-17 | medium | `223422a` |
| [002](FAIL-002-failed-runs-logged-as-ok.md) | Crashed evaluation runs were logged as "exit 0" | 2026-12-17 | low | `037b6f8` |
| [003](FAIL-003-orphaned-engines-held-the-gpu.md) | Stopped evaluations left their inference engines on the GPU | 2026-12-18 | medium | scripts for the rented machine |
