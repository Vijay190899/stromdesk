# ADR-0005: Voice as an ASR → text agent → TTS cascade

- **Status:** Accepted
- **Date:** 2026-12-13
- **Related:** [VOICE](../VOICE.md), ADR-0004

## Context

The voice track needs speech in and speech out, on hardware with 8 GB of GPU memory and no bf16, with permissively licensed components.

## Options considered

1. **Cascade** (ASR → text agent → TTS): trains only the text agent; ASR runs in about 2 GB in int8; published spoken tool-use benchmarks put cascades ahead of speech-native models, with the gap widest outside English (VoiceAgentBench, arXiv 2510.07978).
2. **Speech-native model** (audio in, tool calls out; e.g. Gemma 4 E4B, Voxtral Mini 3B): one model; but 10–17 GB for LoRA, known fp16 and vLLM failures on Turing, and no audio support in TRL's GRPO trainer.

## Decision

The cascade is the system under test. A speech-native model is an optional comparison run only on rented Ada GPUs, and is first on the cut list.

## Consequences

- Robustness to ASR errors becomes a training-data question (ASR-noisy transcripts), measurable as the text–voice gap.
- A licence allow-list for TTS voices is needed (ADR-0012).

## Confirmation

Stage 3 gate: text–voice gap measured for at least three baselines.
