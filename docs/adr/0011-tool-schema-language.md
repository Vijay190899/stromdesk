# ADR-0011: Tool names and schemas in English; descriptions bilingual

- **Status:** Accepted
- **Date:** 2026-12-13

## Context

The agent sees tool names, argument keys and descriptions. Models' tool-calling training data is mostly English; customer-facing language is German or English.

## Options considered

1. **German tool names** (`zaehlerstand_erfassen`): consistent with the domain; unusual for models and for readers of the code.
2. **English names, English descriptions only**: simple; less realistic for German-language episodes.
3. **English names and keys; description in the episode's language**: models parse names reliably; descriptions match the conversation.

## Decision

Option 3. Domain values keep their German form where they are identifiers (e.g. `malo_id`).

## Consequences

- Each tool has two descriptions, kept in sync by a test.
- Cross-lingual experiments vary only the customer and description language, not the tool interface.

## Confirmation

A test fails if any tool lacks a description in either language.
