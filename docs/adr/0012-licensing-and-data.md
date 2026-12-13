# ADR-0012: Licensing and data: Apache-2.0 code, CC-BY-4.0 data, synthetic only

- **Status:** Accepted
- **Date:** 2026-12-13

## Context

The repository, the benchmark data and the trained adapters will be public. They must not contain personal data and must not inherit restrictive licences from models or voices used to produce them.

## Decision

- Code: Apache-2.0.
- Tasks, splits and generated text data: CC-BY-4.0.
- All identities, contracts, meters and bank details are synthetic. IBANs are generated to fail the mod-97 checksum. No real supplier's name, brand or tariff is used.
- TTS voices and models come from an allow-list of permissive licences (CC0, CC-BY-4.0, MIT, Apache-2.0); each generated sample records its engine, voice and licence. Generated audio is not redistributed by default.
- Fine-tuned weights are published under the base model's licence terms, with its licence and notice files.
- Text generated with third-party APIs is checked against the provider's terms before release.

## Consequences

- An allow-list check in code blocks unlisted voices.
- The dataset card lists every source and licence.

## Confirmation

Licence audit at the stage 6 gate.
