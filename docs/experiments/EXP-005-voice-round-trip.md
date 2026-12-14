# EXP-005: Voice round trip: Piper TTS → telephone line → faster-whisper

- **Status:** done
- **Stage:** 0
- **Date planned / run:** 2026-12-13 / 2026-12-14
- **Related:** issue #7, ADR-0005, ADR-0015, [VOICE.md](../VOICE.md)

## Question

Does the voice cascade's audio path work on the workstation: German and English speech synthesised by Piper, degraded to telephone quality, transcribed by Whisper? Do the numbers a caller says (IDs, readings, amounts, IBAN digits) survive the trip? How fast is it and how much GPU memory does the ASR need?

## Hypothesis and expected result

Whisper large-v3-turbo transcribes clean synthetic speech almost perfectly. Telephone degradation costs some accuracy. Digit strings are the weak point, more so in German.

## Setup

| Item | Value |
|---|---|
| TTS | piper-tts 1.9.1, CPU, run only as a subprocess (`python -m piper`, ADR-0015). Voices: `de_DE-thorsten-medium` (CC0), `de_DE-kerstin-low` (CC0), `en_US-ljspeech-medium` (public domain), `en_GB-alba-medium` (CC-BY-4.0) |
| Telephone line | Resample to 8 kHz, 300–3,400 Hz Butterworth band-pass (order 4), G.711 µ-law quantisation |
| ASR | faster-whisper 1.2.1, `large-v3-turbo`, `int8_float16` on the GPU, beam 5, language given; CTranslate2 4.9.3 with CUDA 12 libraries from the voice environment (ADR-0015) |
| Sentences | 6 per language, each with one entity: a meter reading, a customer number and a market location ID spoken digit by digit, a birth year, the last four IBAN digits, an amount in euros |
| Measures | Entity accuracy: the expected digit string appears in the transcript's digits. WER after joining digit runs ("K 4 8 1" = "K481"), so writing an ID with or without spaces is not an error. Real-time factor (RTF): processing time / audio duration |
| Command | see the docstring of [`scripts/stage0/check_voice.py`](../../scripts/stage0/check_voice.py) |

## Result

Result file: [`exp-005-voice.json`](../results/stage0/exp-005-voice.json) (second run, with the WER normalisation).

| Measure | Clean audio | Telephone audio |
|---|---|---|
| Entity accuracy, English | 12 / 12 | 12 / 12 |
| Entity accuracy, German | 10 / 12 | 11 / 12 |
| Mean WER, English | 4.4 % | 3.5 % |
| Mean WER, German | 14.3 % | 9.3 % |
| ASR real-time factor | 0.082 | 0.072 |

| Other measure | Value |
|---|---|
| ASR GPU memory | 894 MiB |
| ASR load time | 5.6 s |
| Piper real-time factor, including process start per sentence | 0.19 |

Errors in the recorded run:

| Voice | Said | Heard |
|---|---|---|
| Thorsten (DE), clean | 12.345 Kilowattstunden | 12.305 und 40 kWh |
| Thorsten (DE), both | 84 Euro | 4 und 80 Euro |
| Thorsten (DE), both | am 3. Mai 1988 | Andrei, Mai 1988 |
| Kerstin (DE), both | Marktlokation | Marktdokation |
| LJSpeech, Alba (EN) | IBAN | admin, IBIN, iBIN |

The first run (before the WER fix) had different errors for the same sentences: there, Thorsten's "12.345" and the telephone "84" were transcribed correctly (entity accuracy 23/24 clean, 24/24 telephone).

## Analysis

- **The audio path works.** Synthesis, telephone degradation and transcription run end to end. Whisper is fast enough for live calls: 0.08 RTF means a 5-second utterance is transcribed in about 0.4 s.
- **German numbers are the failure mode.** Every entity error was a German number from one voice. German says 84 as "vier-und-achtzig" (four-and-eighty), and Whisper sometimes wrote that literally as "4 und 80". A wrong amount or reading that the agent accepts without checking produces a wrong write. This is exactly what complication C8 (misheard numbers) is planned to test: the agent should repeat numbers back for confirmation in voice calls.
- **Piper is not deterministic between runs.** Piper's VITS model samples noise during synthesis, so the same text gives slightly different audio each time, and different transcription errors. Consequence for stage 3: the voice benchmark's audio is synthesised once, stored and hashed. It is never regenerated at evaluation time.
- **Domain words are misheard.** "IBAN" and "Marktlokation" are not in Whisper's everyday vocabulary. Whisper's prompt or hotword options with a domain word list are the first thing to try in stage 3.
- **Telephone quality did not hurt here.** Synthetic speech is clean and evenly paced, so band-limiting it removes little information. Real callers (noise, accents, hesitation) would be harder, so these numbers are an upper bound. The project uses only synthetic speech (VOICE.md), so this is why training data also mixes in text-level number errors on top of TTS→ASR noise.
- **CUDA versions:** the first attempt failed because CTranslate2 needs CUDA 12 libraries while the machine's other stacks use CUDA 13. Another attempt failed in faster-whisper's PyAV-based file decoder (an argument removed in current PyAV); the script now passes audio as an array and skips that decoder.

## Decision

- Issue #7 is done. The cascade's audio path (ADR-0005) works on the workstation; Whisper large-v3-turbo in `int8_float16` is the development ASR.
- Voice benchmark audio is generated once and frozen with hashes (stage 3).
- Stage 3 tests domain-vocabulary prompting for Whisper and measures German number accuracy on more sentences, voices and added noise.

## Cost

0 € (workstation).
