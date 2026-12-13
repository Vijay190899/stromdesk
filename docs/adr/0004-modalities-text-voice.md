# ADR-0004: Modalities: text and voice; images out of scope

- **Status:** Accepted
- **Date:** 2026-12-13

## Context

Customers contact suppliers by chat and by phone. Images (meter photos, bill scans) were considered.

## Options considered

1. **Text only**: smallest scope; misses phone contact, which is a large share of customer service.
2. **Text and voice**: matches real channels; voice is added as a cascade without retraining a speech model (ADR-0005).
3. **Text, voice and images**: vision RL needs GPUs beyond the development hardware for every run; published evidence shows small vision models read meters poorly and synthetic training transfers little to real photos.

## Decision

Text and voice. Images are out of scope.

## Consequences

- A voice track in the benchmark; ASR-noisy transcripts in training data.
- No vision model, no image generation, no image licensing questions.

## Confirmation

Revisit only after release; any change is a new ADR.
