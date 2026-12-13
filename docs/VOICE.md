# Voice pipeline

Status: **draft v0.1, 2026-12-13.** Implemented in stage 3. Architecture decision: [ADR-0005](adr/0005-voice-cascade.md).

## Design

The voice track is a **cascade**: the customer's speech is transcribed by an ASR model, the text agent answers, and the answer is spoken by a TTS voice. Only the text agent is trained. The benchmark's voice track measures how the agent copes with what ASR makes of a phone call: misheard numbers, dates, names and IBANs.

```mermaid
flowchart LR
    subgraph CS["Customer side (simulated)"]
        CT[Customer turn<br/>text, DE or EN] --> TTS[TTS voice<br/>from licensed pool]
        TTS --> PH[Phone line<br/>8 kHz, G.711 / AMR-NB,<br/>background noise]
    end
    PH --> ASR[ASR<br/>faster-whisper large-v3-turbo<br/>or Parakeet-TDT-0.6B-v3]
    ASR --> AG[Text agent]
    AG --> OUT[Agent reply]
    OUT --> RT[Runtime TTS<br/>Piper, CPU]
```

Why a cascade: published spoken tool-use benchmarks find cascades ahead of speech-native models, with the gap widest outside English (VoiceAgentBench, arXiv 2510.07978). A speech-native model is kept as an optional comparison that runs only on rented Ada-generation GPUs (first item on the [cut list](PLAN.md#cut-lines)).

## Components (planned)

| Stage of pipeline | Choice | Licence | Notes |
|---|---|---|---|
| ASR (primary) | faster-whisper large-v3-turbo, `int8_float16` | MIT | ~1.5–2.5 GB VRAM; bf16 is unavailable on the development GPU, so compute type is set explicitly |
| ASR (second) | NVIDIA Parakeet-TDT-0.6B-v3 | CC-BY-4.0 | Gives training transcripts a second error profile |
| TTS for customer turns, German | Piper voices `thorsten`, `thorsten_emotional`, `kerstin` (CC0); `mls` multi-speaker (CC-BY-4.0); Qwen3-TTS VoiceDesign (Apache-2.0) for speaker variety | per voice | A licence allow-list is enforced in code; every sample records engine, voice and licence |
| TTS for customer turns, English | To be selected in stage 3 under the same allow-list rule | — | Open item |
| Runtime TTS (agent's voice) | Piper | per voice | CPU |
| Phone line | ffmpeg / torchaudio codecs (G.711 µ-law/A-law, AMR-NB), resampling to 8 kHz | — | |
| Noise | MUSAN subset | CC-BY-4.0 (per file) | |

Excluded because their licences restrict use or outputs: XTTS-v2, F5-TTS German weights, Voxtral TTS, Fish Audio models, Piper `pavoque`.

## Data rules

- Only synthetic speech from allow-listed voices; no recordings of real customers, no voice cloning of real people.
- Published artefacts are the text, the scripts and the transcripts. Generated audio is not redistributed by default.
- One TTS engine and a subset of voices are held out for the test split, so the voice track does not reward memorising one voice.

## Metrics

| Metric | Definition |
|---|---|
| WER / CER | On customer turns, per language |
| Entity accuracy | Exact match of numbers that matter (meter readings, customer IDs, dates, amounts, IBANs) after normalisation |
| Task success (voice) | Benchmark reward with ASR transcripts as input |
| Text–voice gap | Task success on text minus task success on voice, same tasks |
| Latency (serving) | End of customer speech to first agent audio, P50 and P95; budget about 1 s |

## Robustness training

Training data for SFT and GRPO includes ASR-noisy customer turns produced by this pipeline, mixed with text-level number errors, because TTS→ASR errors alone are cleaner than errors on human speech. The share of noisy turns is an ablation in stage 5.
