# Build log

Dated, newest first. Decisions link to their ADRs; experiments to their records.

## 2026-12-13 · Project start

- Defined the project: an RL environment, a benchmark and a post-trained small model for customer service of a fictional German electricity supplier. See [PLAN](PLAN.md).
- Fixed scope: German and English ([ADR-0003](adr/0003-languages-de-en.md)); text and voice, no images ([ADR-0004](adr/0004-modalities-text-voice.md)); voice as an ASR → agent → TTS cascade ([ADR-0005](adr/0005-voice-cascade.md)).
- Fixed the scoring principle: rewards computed by code from database state and policy clauses, no LLM judge ([ADR-0006](adr/0006-rewards-by-code.md)); tools log policy breaches instead of blocking them ([ADR-0007](adr/0007-tools-do-not-enforce-policy.md)).
- Proposed Qwen3.5 as base model family with Qwen3 as fallback ([ADR-0008](adr/0008-base-model-family.md)) and TRL + Unsloth in fp16 as training stack ([ADR-0009](adr/0009-training-stack.md)); both to be confirmed by stage 0 hardware checks.
- Reviewed prior art: no energy-domain or voice customer-service agent benchmark with programmatic checks was found. See [PRIOR_ART](PRIOR_ART.md).
- Created the repository, documentation and CI.

Next: stage 0 hardware checks (issues in milestone *Stage 0*).
