# ADR-0018: The voice track runs online through a cached voice channel

- **Status:** Accepted
- **Date:** 2026-12-14
- **Related:** ADR-0005, ADR-0012, ADR-0015, ADR-0017, VOICE.md, issues #23–#27, EXP-012

## Context

The voice track asks: how well does an agent do when it hears the customer through a phone call instead of reading clean text? The cascade is fixed by ADR-0005: TTS for the customer, a phone line, ASR, then the text agent.

The customer reacts to the agent. The scripted customer's next words depend on what the agent asked, and its phrasing comes from a random generator that advances with every reply. So the audio cannot be generated ahead of time for a fixed list of sentences: it is known only during the conversation.

Constraints:

- Piper (GPL-3.0) must run as a separate program, and faster-whisper needs its own environment with CUDA 12 (ADR-0015). The evaluation harness runs in the vLLM environment.
- The harness steps all episodes in lockstep and batches every model call (EXP-008, ADR-0017).
- The development GPU has 8 GB, and vLLM normally takes 80 % of it.
- Piper's output varies slightly between runs (EXP-005), so the same text is not always heard the same way.

## Options considered

| Option | Pros | Cons |
|---|---|---|
| Pre-generate audio for every possible customer sentence | Simple, frozen | The sentences are not known in advance (see above) |
| Two passes: run text, then voice the transcripts | No live audio | The agent would answer the text, not what it heard: it measures nothing |
| **Online channel: the episode yields a voice request per customer turn; a worker process answers batches** | The agent really answers what it heard; batching as for the LLM customer; Piper and Whisper stay in their own process and environment | A second process to manage; GPU memory shared with vLLM |
| ASR on the CPU in the worker | No GPU memory needed | About 0.7× real time on the workstation CPU: around two hours of ASR per model run |

## Decision

- **Voice requests.** On the voice track, every customer turn, the opening included, becomes a `VoiceRequest` (text, language, voice, noise seed). The environment yields it like an LLM-customer request; `evaluate.run_batch` answers all pending voice requests of a round in one call. The agent sees only the transcript. The episode keeps both what was said and what was heard (`Message.heard`), and is scored exactly as on the text track.
- **Worker process.** `scripts/voice/worker.py` runs in the voice environment. It synthesises each batch with Piper as a subprocess, one call per voice, writing one WAV per line. It then sends the audio through the phone line (`stromdesk.voice.line`) and transcribes it with faster-whisper. Requests and transcripts travel as JSON lines over standard input and output. The worker announces its settings first, and those settings are part of the cache key.
- **Spoken form.** Before synthesis, text is rewritten as a caller would say it (`stromdesk.voice.speech`):
  - identifiers (customer IDs, meter numbers, IBANs) are read character by character;
  - postcodes after "Postleitzahl" or "postcode" are read digit by digit;
  - "kWh" becomes words;
  - English years are spoken the usual way ("nineteen seventy-seven").

  Without this, TTS read IDs as large numbers: in a development run, English WER on the oracle's conversations was 51 % instead of 13 % (EXP-012; a reproducible comparison is queued).
- **Cache.** Every transcript is stored by (text, language, voice, noise seed, worker settings) in a JSON-lines file. A rerun hears exactly the same thing despite Piper's variation, and models compared on the same tasks share most customer turns (the opening is always shared).
- **Fixed settings for benchmark v0.1:**
  - phone line: 8 kHz, 300–3400 Hz, G.711 A-law (European telephony), pink noise at 20 dB SNR;
  - ASR: faster-whisper large-v3-turbo, revision pinned, `int8_float16`, beam 5, on the GPU next to vLLM;
  - vLLM runs at 0.7 GPU memory utilisation on the voice track, and the worker warms the ASR model up before reporting ready, so vLLM sees the real free memory.
- **Voices.** The pool and its licence allow-list are in `stromdesk.voice.voices` (CC0, public domain, CC BY 4.0). Each task gets a fixed voice per language from its split's pool, and some voices are used only in test.
- The text track is unchanged and remains the default.

## Consequences

- One voice run of a model costs about twice a text run on the workstation (30 tasks: 136 s instead of 61 s).
- ASR on the GPU fits only because Whisper int8 needs about 1 GiB. A bigger agent model, or more concurrent sequences, needs the rented GPU or ASR on the CPU (`--voice-device cpu`).
- German speaker variety is thin. The usable German voices are Thorsten in five moods and Kerstin. The multi-speaker MLS voice is allowed by licence but too hard to understand: 31 % WER even on clean audio, against 7.5 % for the German pool (EXP-012). More German speakers are a v0.2 item (Qwen3-TTS VoiceDesign, VOICE.md).
- TTS audio is cleaner than human speech, even over the line: the voice track measures a lower bound of ASR trouble. Text-level number noise for training (VOICE.md, robustness training) stays planned for stage 4.
- English voices are mostly LibriTTS-R speakers, which lose the IBAN's country letters in most cases (EXP-012). English voice results therefore show more IBAN trouble than German ones; this is reported with every voice result.
- Results name the worker settings (`voice.settings` in every result file), so a change of TTS, line or ASR is visible as a different setting, never silently mixed.
