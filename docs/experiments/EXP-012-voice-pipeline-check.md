# EXP-012: Voice pipeline check: spoken form, voice quality and GPU sharing

- **Status:** done
- **Stage:** 3
- **Date planned / run:** 2026-12-14 / 2026-12-14
- **Related:** ADR-0005, ADR-0015, ADR-0018, VOICE.md, issues #23–#26, EXP-005

## Question

Before the voice track measures any agent, does the pipeline itself hear the customer well enough? Which voices can stay in the pool? What is the spoken form worth? Can Whisper share the 8 GB GPU with vLLM?

## Hypothesis and expected result

- Over the phone line, Whisper large-v3-turbo transcribes clean synthetic speech with a WER of a few percent, worse in German than in English (EXP-005: German numbers were the weak spot).
- Reading identifiers as a caller would (digit by digit) is needed: TTS reads "K-3386172" as a cardinal number, which no caller does.
- Every voice whose licence is allowed is also intelligible enough to use.
- Whisper int8 needs about 1 GiB (EXP-005), so it fits next to vLLM if vLLM takes a little less than its usual 0.8.

## Setup

| Item | Value |
|---|---|
| Git SHA | Transcripts made at `fe2f66e` (voice package and worker) with the first version of `compare_voices.py`; scored at `ba4105c` with `--rescore` |
| TTS | Piper 1.9.1 as a subprocess; every voice in `stromdesk.voice.voices.POOL` (DE 7, EN 22), plus `de_DE-mls-medium` speakers 0, 2, 4, 6 for comparison |
| Phone line | 8 kHz, 300–3400 Hz, G.711 A-law, pink noise at 20 dB SNR, seed 1 |
| ASR | `mobiuslabsgmbh/faster-whisper-large-v3-turbo` @ `0a363e9161cb`, `int8_float16` on the GPU, beam 5, language given, no VAD, no conditioning on previous text |
| Text | 8 German and 8 English customer turns with identifiers, dates, amounts, an IBAN and postcodes (`scripts/voice/compare_voices.py`) |
| Metrics | WER and CER against the written text after `voice.metrics.normalise`; entity accuracy with `voice.metrics.entity_hits` |
| Hardware | RTX 2070 8 GB, WSL2 |
| Commands | `python scripts/voice/compare_voices.py --out <report>`, then `--rescore <report> --out docs/results/stage3/voice-quality.json`; `--written --out docs/results/stage3/voice-quality-written.json` (at `810e247`); pilot: `run_eval.py --model Qwen/Qwen3.5-2B --split dev --limit 30 --voice --gpu-memory-utilization 0.7` |

## Result

Result files: [`voice-quality.json`](../results/stage3/voice-quality.json) and [`voice-quality-written.json`](../results/stage3/voice-quality-written.json) (every transcript included), [`pilot-voice-dev30-qwen3.5-2b.json`](../results/stage3/pilot-voice-dev30-qwen3.5-2b.json).

### Voice quality, pooled by group (8 turns per voice)

| Group | Voices | WER clean | WER phone line | CER phone line | Entity accuracy, phone line |
|---|---|---|---|---|---|
| German pool | 7 | 9.1 % | 7.5 % | 2.0 % | 96.1 % (74/77) |
| German MLS (excluded) | 4 | 30.6 % | 30.6 % | 18.7 % | 81.8 % (36/44) |
| English single-speaker voices | 4 | 7.1 % | 7.9 % | 2.6 % | 94.2 % (49/52) |
| English LibriTTS-R speakers | 18 | 13.2 % | 13.5 % | 4.7 % | 88.9 % (208/234) |

Per voice over the phone line: German pool 6.2–8.8 % WER, MLS speakers 28.7–35.0 %; English 6.5–18.5 %.

Entity misses over the phone line, by kind (pool voices):

| Group | IBAN | Reading date | Reading (kWh) | Others |
|---|---|---|---|---|
| German pool | 2/7 | 0/7 | 0/7 | 1/56 (an amount) |
| English single-speaker | 1/4 | 0/4 | 0/4 | 2/40 (a date, a postcode) |
| English LibriTTS-R | 15/18 | 6/18 | 3/18 | 2/180 (birth dates); customer IDs 0/54 |

### Spoken form against written text (phone line, same 29 pool voices)

The same turns, once rewritten by `speakable` (identifiers character by character, "kWh" in words) and once as written. Both over the phone line, both scored against the written text.

| Group | WER spoken / written | Entity accuracy spoken / written |
|---|---|---|
| German pool (7) | 7.5 % / 21.2 % | 96.1 % / 70.1 % |
| English single-speaker (4) | 7.9 % / 25.3 % | 94.2 % / 86.5 % |
| English LibriTTS-R (18) | 13.5 % / 16.2 % | 88.9 % / 45.3 % |
| All pool voices (29) | 11.4 % / 18.6 % | 91.2 % / 56.5 % |

By kind, all pool voices, spoken / written: customer IDs 87/87 / 22/87, IBANs 11/29 / 1/29, postcodes 28/29 / 7/29, birth dates 78/80 / 42/80. Amounts, readings and dates said as words in the text come through either way (28–29 of 29).

### Metric fix found by this check

The first scoring counted formatting as mishearing. Whisper writes digits read one by one as words ("nine, seven, five…"), writes "kWh" as "kilowatt hours", and spells the customer's "instalment" as "installment". The normalisation now treats these as equal (`ba4105c`, before any baseline used the metric). Effect on the same transcripts, phone line:

| Voice | WER before | WER after |
|---|---|---|
| `en_GB-alba-medium` | 33.7 % | 9.8 % |
| `en_US-ljspeech-medium` | 9.8 % | 6.5 % |
| English LibriTTS-R, range | 10.9–23.9 % | 9.8–18.5 % |
| German pool, range | 6.2–8.8 % | 6.2–8.8 % (unchanged) |

### Voice pilot (Qwen3.5-2B, first 30 dev tasks)

| Measure | Value |
|---|---|
| pass@1 | 13.3 % (text track, same tasks: 10.0 %) |
| Wall time | 136 s (text track: 61 s) |
| Customer turns heard | 61 (52 German, 9 English) |
| WER / CER, German | 8.4 % / 2.8 % |
| WER / CER, English | 9.5 % / 3.2 % |
| Entity accuracy | 98.7 % (74 of 75); the only miss is an IBAN |

### GPU sharing

| Setting | Outcome |
|---|---|
| vLLM at 0.65, worker loaded first | vLLM starts, but no memory is left for the KV cache |
| vLLM at 0.7, worker loaded but not yet used | Whisper runs out of GPU memory at its first batch: its working memory is allocated on first use, after vLLM has taken its share |
| vLLM at 0.7, worker transcribes 5 s of noise before reporting ready | Works. Worker ≈ 0.95 GiB after warm-up |
| Same, on 500 tasks, with 12 GB WSL memory | Windows stopped the WSL VM after about 25 minutes: out of commit memory (see analysis) |

## Analysis

- **The phone line costs little; the voice costs a lot.** Pooled WER is about the same clean and over the line in both languages (German 9.1 vs 7.5 %, English 12.1 vs 12.5 %). Piper synthesises each condition anew and is not deterministic (EXP-005), so per-voice differences between the two conditions are partly TTS variation. The spread between voices is far larger: 6 % for Thorsten, 13.5 % for the LibriTTS-R speakers, 31 % for MLS.
- **MLS stays excluded.** Its licence is fine, but Whisper gets 31 % of words wrong even on clean audio and misses every IBAN. A benchmark result would then measure this voice, not the agent.
- **LibriTTS-R stays in, with a known weakness.** Its speakers keep customer IDs (54 of 54 over the line) and birth dates, but lose the IBAN in 15 of 18 cases. In the transcripts, the letters "DE" come back as "DEA" or "D-A-E" while the digits mostly survive. They also turn the spoken year "twenty twenty-seven" into "2020, 7" in 6 of 18 cases. They are 18 of the 22 English voices, so English voice results will show more IBAN and date trouble than German ones. That is a property of the v0.1 voice pool, reported with every voice result; better English letter spelling is a v0.2 item.
- **Metrics must be checked like any other instrument.** Before the fix, Alba looked like an unusable voice (34 % WER); its transcripts were in fact correct, written differently. The rescoring reused the stored transcripts, so the fix changed only the metric, not the audio.
- **The spoken form is worth 35 points of entity accuracy.** Without it, Piper reads "K-3306172" as a large number, and Whisper writes back "K. 3.306.180.172": customer IDs survive in 22 of 87 turns instead of 87 of 87, postcodes in 7 of 29 instead of 28 of 29. WER understates this (18.6 vs 11.4 %) because an ID is one word among many. The effect is largest for the LibriTTS-R speakers, which lose every customer ID and postcode. Without the spoken form, the voice track would mostly measure how TTS reads numbers. (A development run before `speakable` existed had shown 51 % vs 13 % English WER on 20 oracle conversations; it was not saved, and this comparison replaces it.)
- **The pilot looks healthy.** WER 8–9 % and 74 of 75 values heard right in real conversations of the 2B agent. Its pass@1 of 13.3 % versus 10.0 % on text is one task on 30, far inside the noise; the text–voice gap is measured on 500 tasks in the next experiment (#27). The pilot ran before ADR-0019: a transcribed customer ID without its hyphen was not found by the tools then, which EXP-013 found and fixed.

- **GPU memory on WSL also costs Windows memory.** The 500-task voice run was lost when Windows ran out of commit memory (RAM plus page file) and stopped the WSL VM. Windows charged 20 GB to WSL, above the 12 GB Linux cap; most likely the GPU allocations of vLLM and Whisper made from inside WSL, plus pinned host memory that the run script had forced on. Other programs held about 31 GB of the 38.8 GB limit, and the page file could not grow because its drive is nearly full. This is a limit of the workstation, not of the design. The fix is more commit headroom (the page file has since moved to a drive with space: about 31 GB free commit); also the Linux cap is now 8 GB, pinned memory is left at vLLM's WSL default (off), and a guard stops an evaluation before Windows has to stop the VM. The voice transcripts finished before the loss were cached and are reused.

## Decision

- The voice pool stays as in `stromdesk.voice.voices`: MLS excluded, LibriTTS-R kept. Voice results are reported per language and per voice family, and the IBAN weakness of LibriTTS-R is stated with them.
- Phone line and ASR settings are fixed for v0.1 as in ADR-0018.
- Voice metrics normalise digit words, units and spelling variants (`ba4105c`). Every voice result is scored with this version or later.
- The workstation runs a voice evaluation only with enough Windows commit headroom (a guard stops it otherwise). With the page file on a drive with space, the three quick-dev voice runs fit.
- The spoken form stays part of the voice channel (ADR-0018).
- Next: voice baselines and the text–voice gap for Qwen3.5-2B, Qwen3.5-0.8B and Qwen3-0.6B on quick dev (#27, EXP-013).

## Cost

0 € (workstation, about 15 minutes of GPU time for the checks and the pilot; one 25-minute voice run lost to the memory limit).
