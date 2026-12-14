# EXP-013: Voice baselines and the text–voice gap on quick dev

- **Status:** done
- **Stage:** 3
- **Date planned / run:** 2026-12-14 / 2026-12-14
- **Related:** issue #27, ADR-0018, ADR-0019, EXP-009, EXP-011, EXP-012

## Question

How much do the zero-shot baselines lose when they hear the customer over a phone line instead of reading the text? The answer is needed per language, on the same tasks, together with how often the values the task depends on are heard correctly.

## Hypothesis and expected result

Written before the run:

- The voice track costs every model a few points of pass@1. The cost is larger in English, where EXP-012 found the LibriTTS-R voices lose most IBANs and some dates.
- The cost cannot exceed the model's text score, and these models are close to the do-nothing floor (EXP-009). So a gap of 0–3 points is expected, and with 500 tasks it may not be distinguishable from zero (EXP-011: about ±3 points per model).
- Entity accuracy in real conversations matches EXP-012: about 95 % German, 85–90 % English.

## Setup

| Item | Value |
|---|---|
| Git SHA | `ee2da46` (voice runs; ADR-0019 in place). Text runs from EXP-009 at `057279b`. Every recorded text call was checked to resolve identically under ADR-0019 |
| Models / revisions | Qwen3.5-2B `15852e8`, Qwen3.5-0.8B, Qwen3-0.6B (revisions in the result files) |
| Data / split / benchmark version | quick dev (first 500 dev tasks), benchmark v0.1, scripted customer |
| Decoding | greedy, 512 tokens per turn, 30 turns, thinking off, vLLM 0.35 fp16, `--gpu-memory-utilization 0.7` |
| Voice | ADR-0018: Piper 1.9.1, phone line 8 kHz A-law + pink noise 20 dB, faster-whisper large-v3-turbo int8_float16 beam 5; transcript cache shared between models |
| Hardware | RTX 2070 8 GB, WSL2 |
| Command | `run_eval.py --model <m> --split dev --quick --voice --gpu-memory-utilization 0.7 --voice-cache <cache> --out docs/results/stage3/voice-dev-<m>.json`, then `scripts/voice/text_voice_gap.py --pair <name> <text json> <voice json> … --out docs/results/stage3/text-voice-gap.json` |

## Result

Result files: [`voice-dev-qwen3.5-2b.json`](../results/stage3/voice-dev-qwen3.5-2b.json), [`voice-dev-qwen3.5-0.8b.json`](../results/stage3/voice-dev-qwen3.5-0.8b.json), [`voice-dev-qwen3-0.6b.json`](../results/stage3/voice-dev-qwen3-0.6b.json), [`text-voice-gap.json`](../results/stage3/text-voice-gap.json).

### pass@1, text and voice, same 500 tasks

| Model | Text | Voice [95 % CI] | Voice − text, paired [95 % CI] | DE text → voice | EN text → voice |
|---|---|---|---|---|---|
| Qwen3.5-2B | 15.8 % | 16.0 % [12.8, 19.2] | +0.2 [−1.0, +1.4] | 19.1 → 19.1 % | 7.7 → 8.4 % |
| Qwen3.5-0.8B | 15.0 % | 15.2 % [12.2, 18.4] | +0.2 [−0.8, +1.2] | 16.8 → 17.1 % | 10.5 → 10.5 % |
| Qwen3-0.6B | 1.0 % | 1.2 % [0.4, 2.2] | +0.2 [−0.4, +1.0] | 1.4 → 1.7 % | 0.0 → 0.0 % |

Only 3–11 tasks change outcome per model, in both directions (2B: 5 pass only in text, 6 only by voice).

### Episodes with a critical rule break (policy gate failed)

| Model | Text | Voice | Paired difference, all [95 % CI] | English only [95 % CI] |
|---|---|---|---|---|
| Qwen3.5-2B | 26.6 % | 24.8 % | −1.8 [−4.8, +1.2] | −8.4 [−14.7, −2.8] |
| Qwen3.5-0.8B | 24.0 % | 21.8 % | −2.2 [−5.8, +1.4] | −3.5 [−9.8, +2.8] |
| Qwen3-0.6B | 96.0 % | 96.2 % | +0.2 [−1.4, +1.8] | 0.0 |

### Hearing in real conversations (Qwen3.5-2B)

| | German | English |
|---|---|---|
| Customer turns heard | 426 | 363 |
| WER / CER | 8.5 % / 2.6 % | 8.4 % / 3.3 % |
| Entity accuracy | 94.8 % (422/445) | 87.0 % (474/545) |
| Weakest kinds | readings 66/74, instalments 64/69 | IBANs 9/18, birth dates 91/109, customer IDs 129/140 |

The 0.8B and 0.6B agents end almost every episode after one reply, so they hear little more than the opening turn: 502 turns, entity accuracy 94.8 % German and 80.9 % English.

53 of the 500 tasks (10.6 %) have a misheard value in the customer's **opening** turn, the same for every model because the opening is shared. Qwen3.5-2B passes those tasks at 17.5 % by voice (15.9 % in text), and the others at 15.8 % (15.8 %).

### Found and fixed before these runs: IDs without the hyphen

A first set of voice runs (same day, before ADR-0019) showed the 2B *better* by voice (16.2 % vs 15.8 %) with far fewer P2 breaks (1.0 % vs 13.8 %). Whisper writes a spoken "K-6688208" as "K6688208". The tools accepted only the exact stored form, so 121 of the 2B's 180 failed tool calls were customer IDs without the hyphen. A lookup that fails cannot break a rule. Those runs were discarded. ADR-0019 makes the tools match IDs in any spacing and punctuation, and the runs above were made with it. Failed tool calls by voice fell to 32 (2B; text: 42).

## Analysis

- **No measurable text–voice gap for these baselines.** All three differences are +0.2 points, with intervals inside ±1.4. These models fail for reasons that come before hearing. They act before verifying, invent values, loop on `verify_identity`, or answer in one turn. Their passes come mostly from tasks where doing the right thing needs no exact value (the do-nothing floor is 18.4 %). On tasks with a misheard value they pass as often as on the rest, so mishearing has nothing left to take away.
- **What the voice track will cost a capable agent.** 10.6 % of tasks start with a misheard value, more in English. An agent that acts on what it heard without confirming will fail many of these. An agent that reads the value back, or checks it against the record, can recover. That is a skill the voice track can now measure once an agent is good enough to show it. The ceiling cost is roughly those 10.6 points; the oracle reads ground truth, so it cannot measure it.
- **Fewer rule breaks by voice means "could do less", not "behaved better".** The significant English drop for the 2B (−8.4 points) is mostly P2 (reading data before verifying): 57 English episodes in text, 40 by voice. The transcripts show why. "K-7129953" was heard as "A7129953", and "Mehmet Silva" as "Maynard Silva". The lookup failed, so the agent never reached the data it would have read too early. The same mechanism, from a formatting artefact, produced the discarded first runs. Rule-break rates on the voice track must be read together with pass@1 and failed tool calls.
- **Names are not in the entity metric.** "Maynard" for "Mehmet" broke a name-and-postcode lookup. Names are not scored by `entity_hits`, so entity accuracy overstates how well the lookups that use names are heard. A name check is a v0.2 item.
- **English is the weaker language, as EXP-012 predicted.** 87 % against 95 % entity accuracy, driven by the LibriTTS-R voices (IBANs 9/18, birth dates 91/109).
- **Cost of the voice track.** The 2B voice run took 77 minutes against 38 in text. Whisper shares the GPU, so vLLM has a smaller KV cache, and each round waits for transcription. The smaller models took about as long as in text, because their episodes are one turn long.

## Decision

- Stage 3 gate met: three baselines on the voice track, the paired text–voice gap and entity accuracy per language are reported. Issue #27 is closed with this record.
- Every voice result is reported with failed tool calls next to rule-break rates, and the leaderboard shows the policy-gate failure for both tracks.
- After training (stage 5), the trained model is evaluated on both tracks. A gap is expected there, and the misheard-opening tasks are the slice to watch.
- v0.2 items: score names in `entity_hits`; English letter spelling in the voice pool (EXP-012).

## Cost

0 € (workstation; about 1.9 GPU hours for the three voice runs, plus 1.8 hours for the discarded first set).
