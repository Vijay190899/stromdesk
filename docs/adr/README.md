# Architecture decision records

Format: [MADR](https://adr.github.io/madr/), shortened. One decision per file, numbered in order. A decision is never edited away: it is superseded by a later ADR that links back.

Statuses: **Proposed** (to be confirmed by evidence) · **Accepted** · **Superseded by ADR-NNNN** · **Rejected**.

| ADR | Title | Status | Date |
|---|---|---|---|
| [0001](0001-record-architecture-decisions.md) | Record architecture decisions | Accepted | 2026-12-13 |
| [0002](0002-domain-energy-supplier.md) | Domain: customer service of a fictional German electricity supplier | Accepted | 2026-12-13 |
| [0003](0003-languages-de-en.md) | Languages: German and English | Accepted | 2026-12-13 |
| [0004](0004-modalities-text-voice.md) | Modalities: text and voice; images out of scope | Accepted | 2026-12-13 |
| [0005](0005-voice-cascade.md) | Voice as an ASR → text agent → TTS cascade | Accepted | 2026-12-13 |
| [0006](0006-rewards-by-code.md) | Rewards computed by code as gates; no LLM judge | Accepted | 2026-12-13 |
| [0007](0007-tools-do-not-enforce-policy.md) | Tools log policy breaches instead of blocking them | Accepted | 2026-12-13 |
| [0008](0008-base-model-family.md) | Base model family: Qwen3.5, fallback Qwen3 | Accepted | 2026-12-13 |
| [0009](0009-training-stack.md) | Training stack: TRL + Unsloth, fp16, `environment_factory` | Accepted | 2026-12-13 |
| [0010](0010-compute-split.md) | Compute split between workstation and rented GPUs; €100 cap | Accepted | 2026-12-13 |
| [0011](0011-tool-schema-language.md) | Tool names and schemas in English; descriptions bilingual | Accepted | 2026-12-13 |
| [0012](0012-licensing-and-data.md) | Licensing and data: Apache-2.0 code, CC-BY-4.0 data, synthetic only | Accepted | 2026-12-13 |
| [0013](0013-private-test-split.md) | Versioned benchmark with a private test split | Accepted | 2026-12-13 |
| [0014](0014-development-environment.md) | Development environment: WSL2, uv, pinned lockfile | Accepted | 2026-12-13 |
| [0015](0015-tool-environments-and-gpl-boundary.md) | Separate tool environments for vLLM and voice; Piper only as a subprocess | Accepted | 2026-12-14 |
| [0016](0016-customer-turns-as-a-tool.md) | Customer turns as a tool in the TRL environment | Accepted | 2026-12-14 |
| [0017](0017-llm-simulated-customer.md) | The LLM-simulated customer | Accepted (design; customer model open) | 2026-12-14 |
| [0018](0018-voice-channel.md) | The voice track runs online through a cached voice channel | Accepted | 2026-12-14 |
| [0019](0019-ids-match-in-any-spelling.md) | Back-office tools match IDs in any spacing and punctuation | Accepted | 2026-12-14 |
| [0020](0020-v0-1-with-scripted-customer.md) | Benchmark v0.1 ships with the scripted customer; the model customer moves to v0.2 | Accepted | 2026-12-14 |
| [0021](0021-sft-data-and-training.md) | SFT data from a grounded demonstrator, trained with a plain PyTorch loop | Accepted | 2026-12-14 |
| [0022](0022-voice-training-data.md) | Voice training data from a demonstrator that only hears the transcript | Accepted | 2026-12-15 |
| [0023](0023-calculate-before-deciding.md) | The agent writes its calculation down before it acts on the result | Accepted | 2026-12-16 |
| [0024](0024-benchmark-v0-2.md) | Benchmark v0.2: rules that vary, contacts that go wrong, and attacks | Accepted | 2026-12-17 |
| [0025](0025-wording-from-a-model-decisions-from-the-script.md) | Training wording from a model, decisions from the script | Proposed | 2026-12-17 |
| [0026](0026-the-caller-ends-the-contact.md) | In v0.2 the caller answers every message of the agent | Accepted | 2026-12-17 |
| [0027](0027-a-refusal-needs-its-check.md) | In v0.2 a contact that rightly changes nothing must show the check behind it | Accepted | 2026-12-18 |
| [0028](0028-the-caller-answers-what-it-is-asked.md) | In v0.2 the caller answers what it is asked, not what is mentioned | Accepted | 2026-12-18 |
| [0029](0029-the-agent-thinks-and-talks-like-a-good-human-agent.md) | The v0.2 reference agent counts, thinks before it speaks and talks like a good human agent | Accepted | 2026-12-18 |

New ADR: copy [0000-template.md](0000-template.md).
