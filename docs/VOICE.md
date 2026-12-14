# Voice pipeline

Status: **v0.1, implemented 2026-12-14** (stage 3). Architecture: [ADR-0005](adr/0005-voice-cascade.md) (cascade), [ADR-0018](adr/0018-voice-channel.md) (online voice channel). Code: `src/stromdesk/voice/`, `scripts/voice/worker.py`.

## Design

The voice track is a **cascade**: the customer's speech is transcribed by an ASR model, the text agent answers, and the answer is spoken by a TTS voice. Only the text agent is trained. The benchmark's voice track measures how the agent copes with what ASR makes of a phone call: misheard numbers, dates, names and IBANs.

```mermaid
flowchart LR
    subgraph CS["Customer side (simulated)"]
        CT[Customer turn<br/>text, DE or EN] --> SF[Spoken form<br/>IDs digit by digit]
        SF --> TTS[TTS voice<br/>from licensed pool]
        TTS --> PH[Phone line<br/>8 kHz, G.711 A-law,<br/>pink noise 20 dB]
    end
    PH --> ASR[ASR<br/>faster-whisper large-v3-turbo]
    ASR --> AG[Text agent]
    AG --> OUT[Agent reply]
    OUT --> RT[Runtime TTS<br/>Piper, CPU]
```

Why a cascade: published spoken tool-use benchmarks find cascades ahead of speech-native models, with the gap widest outside English (VoiceAgentBench, arXiv 2510.07978). A speech-native model is kept as an optional comparison that runs only on rented Ada-generation GPUs (first item on the [cut list](PLAN.md#cut-lines)).

## Components (v0.1)

| Stage of pipeline | Choice | Licence | Notes |
|---|---|---|---|
| ASR | faster-whisper large-v3-turbo (`mobiuslabsgmbh/faster-whisper-large-v3-turbo`, revision pinned), `int8_float16`, beam 5 | MIT | About 1 GiB on the GPU after warm-up, next to vLLM at 0.7; `--voice-device cpu` as fallback (0.7× real time) |
| ASR (second, planned) | NVIDIA Parakeet-TDT-0.6B-v3 | CC-BY-4.0 | Gives training transcripts a second error profile (stage 4) |
| TTS for customer turns, German | Piper `thorsten` and `thorsten_emotional` (moods amused, angry, neutral, sleepy) for train and dev; `kerstin` and `thorsten_emotional` "surprised" for test only | CC0 | `mls` (CC BY 4.0) is allowed but not used: too hard to understand even without the line (EXP-012). Qwen3-TTS VoiceDesign (Apache-2.0) for more speakers is a v0.2 item |
| TTS for customer turns, English | Piper `ljspeech` (public domain), `joe` (CC0), `alba` and `libritts_r` speakers 0–11 (CC BY 4.0) for train and dev; `cori` and `libritts_r` speakers 12–17 for test only | per voice | Licences from each voice's MODEL_CARD, checked 2026-12-14 |
| Spoken form | Identifiers character by character, postcodes digit by digit, "kWh" in words, English years as spoken | — | `stromdesk.voice.speech`; without it, entity accuracy over the phone line is 57 % instead of 91 %, and customer IDs survive in 22 of 87 turns instead of 87 (EXP-012) |
| Runtime TTS (agent's voice) | Piper | per voice | CPU; serving only (stage 6) |
| Phone line | 8 kHz, 300–3400 Hz band, G.711 A-law (default) or µ-law, in numpy/scipy | — | `stromdesk.voice.line`; AMR-NB not implemented in v0.1 |
| Noise | Seeded pink noise at 20 dB SNR | — | Synthetic, so nothing to license; MUSAN (real noise recordings) is a v0.2 option |

Excluded because their licences restrict use or outputs: XTTS-v2, F5-TTS German weights, Voxtral TTS, Fish Audio models, Piper `pavoque` and `ryan` (non-commercial), `northern_english_male` (share-alike), `lessac` (research-only), and `amy`, `eva_k`, `ramona`, `karlsson` (no licence stated on the model card).

## Data rules

- Only synthetic speech from allow-listed voices; no recordings of real customers, no voice cloning of real people.
- Published artefacts are the text, the scripts and the transcripts. Generated audio is not redistributed by default.
- One TTS engine and a subset of voices are held out for the test split, so the voice track does not reward memorising one voice.

## Metrics

| Metric | Definition |
|---|---|
| WER / CER | On customer turns, per language, after normalisation (lower case, no punctuation, spoken digit runs joined) |
| Entity accuracy | Of the task's values the customer said (customer ID, birth date, meter number, postcode, reading, amount, dates, IBAN), the share still found in the transcript: dates as dates, IDs as letters and digits, numbers as whole numbers (`stromdesk.voice.metrics`) |
| Task success (voice) | Benchmark reward with ASR transcripts as input |
| Text–voice gap | Task success on text minus task success on voice, same tasks |
| Latency (serving) | End of customer speech to first agent audio, P50 and P95; budget about 1 s |

## Robustness training

Training data for SFT and GRPO includes ASR-noisy customer turns produced by this pipeline, mixed with text-level number errors, because TTS→ASR errors alone are cleaner than errors on human speech. The share of noisy turns is an ablation in stage 5.
