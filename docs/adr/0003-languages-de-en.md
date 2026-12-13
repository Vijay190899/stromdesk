# ADR-0003: Languages: German and English

- **Status:** Accepted
- **Date:** 2026-12-13

## Context

German suppliers serve customers who do not speak German, and the benchmark should be usable and comparable outside German-speaking teams. German-only would limit both.

## Options considered

1. **German only**: simplest; narrower use and audience.
2. **German and English**: realistic for the market; enables cross-lingual transfer experiments; roughly 10–15% more authoring work.
3. **Many languages**: out of proportion to the project's size.

## Decision

German and English. The domain and the law stay German; customers may write or speak either language and may switch. The agent must reply in the customer's language (policy clause P8). Policy text, tool descriptions and customer templates are written natively in both languages, not machine-translated.

## Consequences

- Every template and policy clause exists in two languages, reviewed separately.
- Results are reported per language; cross-lingual transfer (train on one, test on the other) becomes a secondary experiment.
- Language of each reply is checked by code (language identification) as part of the communication gate.

## Confirmation

Per-language results in every evaluation; language-switch tasks in the test split.
