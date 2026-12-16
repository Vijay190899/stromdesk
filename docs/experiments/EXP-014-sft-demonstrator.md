# EXP-014: SFT on demonstrator conversations (stage 4 gate)

- **Status:** done
- **Stage:** 4
- **Date planned / run:** 2026-12-14 / 2026-12-14 to 2026-12-15
- **Related:** issues #28–#31, ADR-0021, EXP-002, EXP-008, EXP-011, EXP-013

## Question

Does LoRA SFT of Qwen3.5-2B on 3,000 grounded demonstrator conversations beat the zero-shot model on dev, with non-overlapping 95 % intervals (the stage 4 gate)? Where does the trained model still fail, and what does the voice track cost it?

## Hypothesis and expected result

Written before the run:

- **A large gain.** Train and dev tasks come from the same generator, and the demonstrator solves all of them. The zero-shot model fails mostly on procedure (acting before verifying, wrong tool format; EXP-008), which is exactly what the demonstrations show. Expected pass@1 on dev: 60–90 %, against about 16 % zero-shot. The gate should pass by a wide margin.
- **Where it will still fail:** copying values (long IDs, IBANs), converting spoken dates to ISO, computing limits (instalment band, earliest cancellation date: arithmetic over contract fields), and stating the required fact in the closing message in a form the checker reads.
- **Rule breaks** (critical violations) drop from about 27 % to a few percent, because the demonstrations always verify first and never read out full identifiers.
- **Voice:** unlike the zero-shot models (EXP-013), the trained model acts on what it hears, so misheard values now cost points. About 10.6 % of tasks open with a misheard value; a gap of several points against text is expected.

## Setup

| Item | Value |
|---|---|
| Base model | Qwen/Qwen3.5-2B @ `15852e8c`, fp16 |
| Data | 3,000 demonstrator conversations from the first 3,000 train seeds ([sft-data-demo-v1.json](../results/stage4/sft-data-demo-v1.json)): every one scores 1.0 and passes the grounding check. 2,931 tokens per conversation on average, 231 of them trained (7.9 %) |
| Validation | 100 demonstrator conversations from train seeds 3,000–3,099 ([sft-data-demo-v1-val.json](../results/stage4/sft-data-demo-v1-val.json)) |
| Training | LoRA r = 16, α = 32, all linear layers, no dropout; AdamW, lr 2·10⁻⁴, 20 warm-up steps, cosine decay to 10 %; 8 conversations per step, one epoch (375 steps); gradient clipping 1.0; fp16 autocast with GradScaler from 2^10; gradient checkpointing; logits only at trained positions (ADR-0021) |
| Merge | Adapter folded into a copy of the base checkpoint, merged weights in fp16, checked against base + adapter (`merge_adapter.py --verify`) |
| Evaluation | `run_eval.py` on full dev (1,000 tasks), text, greedy, thinking off, scripted customer, benchmark v0.1. Zero-shot Qwen3.5-2B rerun on the same 1,000 tasks for the paired comparison. Voice track on quick dev (500 tasks) |
| Hardware | RTX 2070 8 GB, WSL2 |

## Result

Files: training [sft-train-demo-v1.json](../results/stage4/sft-train-demo-v1.json), merge check [merge-demo-v1.json](../results/stage4/merge-demo-v1.json), evaluations [dev-sft-demo-v1.json](../results/stage4/dev-sft-demo-v1.json), [dev1000-qwen3.5-2b.json](../results/stage4/dev1000-qwen3.5-2b.json) and [voice-dev-sft-demo-v1.json](../results/stage4/voice-dev-sft-demo-v1.json), comparisons [gate-demo-v1.json](../results/stage4/gate-demo-v1.json) (`scripts/sft/gate_report.py`) and [text-voice-gap-sft.json](../results/stage4/text-voice-gap-sft.json) (`scripts/voice/text_voice_gap.py`). All evaluations ran on commit `1c9fe06`.

**Training.** 375 steps in 3.6 h (34.8 s per step), peak 5.23 GiB, no step skipped by the GradScaler. Loss on the 100 validation conversations: 0.513 before training, 0.027 at step 100, 0.018 at the end; training loss over the last 10 steps 0.017.

**Merge.** On 512 positions of a dev conversation the merged model picks the same next token as base + adapter at every position (largest logit difference 0.12, fp16 rounding); the untrained base agrees at 69 % (largest difference 20.0).

**Gate (text, full dev, 1,000 tasks, paired):**

| | SFT demo-v1 | Zero-shot | Difference (paired, 95 % CI) |
|---|---|---|---|
| pass@1, all | **98.2 %** [97.3, 99.0] | 16.6 % [14.3, 18.9] | +81.6 points [79.2, 84.0] |
| pass@1, German (708) | 98.3 % [97.3, 99.2] | 18.5 % [15.7, 21.3] | +79.8 [76.8, 82.6] |
| pass@1, English (292) | 97.9 % [96.2, 99.3] | 12.0 % [8.2, 15.8] | +86.0 [81.9, 89.7] |
| Critical violations | 1.0 % (P6 0.8, P5 0.2) | 24.6 % (P1 15.1, P2 12.3, …) | |
| Failed tool calls | 0.1 % | 2.8 % | |

The intervals do not overlap: **the gate is passed.** By intent the SFT model scores 100 % on I1, I3, I5, I6 and I7, 98.4 % on I2 (instalment) and 89.9 % on I4 (cancellation); by complication 100 % on C1, C2, C3 and C7, 98.9 % on C6 and 84.1 % on C4 (request outside the policy).

**Voice (quick dev, 500 tasks, same model):**

| | Text | Voice | Difference (paired, 95 % CI) |
|---|---|---|---|
| pass@1, all | 98.0 % | **72.8 %** [69.0, 76.6] | −25.2 points [−29.0, −21.6] |
| German (357) | 98.3 % | 78.4 % | −19.9 [−23.8, −15.7] |
| English (143) | 97.2 % | 58.7 % | −38.5 [−46.9, −30.8] |
| Critical violations | 1.0 % | 2.8 % | |

127 tasks pass as text and fail by voice; 1 passes only by voice. Entity accuracy of the transcripts is 93.7 % (EXP-012 measured the same pipeline).

## Analysis

**The gain is larger than predicted (98 % against the expected 60–90 %), and that says as much about the benchmark as about the model.** Train and dev tasks come from the same generator, and the scripted customer answers from a fixed set of phrasings, so a model that learns the demonstrator's procedure meets almost nothing new on dev. The result shows that a 2B model can learn the whole procedure (verify first, look up, check the policy limit, write, state the required facts) from 3,000 examples in one epoch on an 8 GB card. It does not show that the model handles real callers: benchmark v0.1 has no customer that rephrases, digresses or changes their mind. That is what the model-played customer of v0.2 (ADR-0020, #19) is for. The two held-out combinations (I4 × C7, I3 × C6) are excluded from train and dev and appear only in the test split, so they are not measured here.

**Text failures (18 of 1,000) are arithmetic, as predicted, and nothing else.** 15 are cancellations (I4) with a wrong end date and 3 are instalment changes (I2): the model has to add the notice period to today's date, compare with the minimum term and the requested date, and take the later one, or compute the 80–150 % band from the annual consumption and prices. In 10 of them the wrong value breaks a rule (P6 8, P5 2); that is the whole 1.0 % critical-violation rate. Copying values (IDs, IBANs, meter numbers), converting spoken dates and stating the closing facts did not fail once in text. Every failure is in a task where a number has to be computed, and the reward is checked by code, so this is a natural target for GRPO (stage 5), or for a tool that does the date arithmetic.

**The voice gap is far larger than predicted (−25 points against "several"), and it comes from behaviour the demonstrations taught.** The zero-shot models showed no gap (EXP-013) because they failed most tasks either way. The SFT model succeeds on text, so every misheard value now costs a task. Causes of the 127 voice-only failures (`gate_report.py`):

| Cause | Tasks |
|---|---|
| Identity check failed and the model ended the call after one try: all digits and the birth date readable, only the letter wrong or missing (`A9462643`, `6034714` for `K-6034714`) | 20 |
| Same, a digit of the ID or the birth date misheard | 14 |
| Wrong name searched (C6, the customer gives name and postcode instead of an ID) | 21 |
| Wrong postcode searched | 7 |
| Wrong value written: address of the new home (street, house number, postcode, city) | 28 |
| Wrong value written: IBAN or account holder | 15 |
| Wrong value written: meter reading, reading date or instalment | 13 |
| Other tool calls than in the text run, or a missing fact | 9 |

The text–voice gap report agrees: on the 84 tasks where a measured value (ID, date, number, IBAN, postcode) was misheard, voice pass@1 is 29.8 % against 95.2 % as text; on the other 416 it is 81.5 % against 98.6 %, because names, streets, cities and account holders are not in the entity metric but are misheard too. English is hit hardest (−38.5 points), where an English recogniser hears German names and street names.

Two behaviours explain most of it. First, in the demonstrations every value arrives correct, so the model copies what it hears and never checks it. Second, the only failed identity check in the training data is C1, where the caller really cannot verify and the correct move is to end the call; the model learned "one failed check, end the call" and applies it to misheard IDs too. Whether a repair can work under v0.1 is measured in [EXP-015](EXP-015-voice-ceiling.md).

*Corrected on 2026-12-15 (EXP-015).* The first version of this page split the failed identity checks 22 / 12, counting only IDs that began with a digit as "letter missing"; `A9462643` was counted as misheard although all its digits are right. The split above was recounted from the transcripts. It also said that a repeated answer is transcribed the same way. That is wrong: the line noise is seeded by the position in the conversation, so asking again gives a new transcript.

**Training was stable and cheap.** The validation loss follows the training loss to the end (0.018 vs 0.017), so one epoch over 3,000 conversations did not overfit in loss terms. The loss tells nothing about the arithmetic failures: 7.9 % of tokens are trained and the end dates are a handful of them.

**Added 2026-12-16:** a second training run on the same data reaches 96.1 % as text and 71.2 % by voice ([EXP-017](EXP-017-sft-training-variance.md)). The result above is the better of the two; the gate is met by both.

## Decision

- **Stage 4 gate passed** (issue #31): SFT demo-v1 beats zero-shot Qwen3.5-2B on dev by 81.6 points with non-overlapping intervals. ADR-0021 stands.
- **Do not read 98 % as solved.** With the scripted customer the v0.1 text track leaves 1.8 points for GRPO; the remaining headroom is in voice and, once it exists, in the model-played customer. #19 (the v0.2 customer, waiting on a rented GPU) moves up in priority.
- **Next (#32): make the model robust to what it mishears.** Before generating new data, measure the voice ceiling: the demonstrator played through the voice channel, which shows how many voice failures any agent that acts on the transcript would make under v0.1, and how many a re-ask or read-back could recover. Then train on ASR-noisy customer turns with demonstrations that recover where recovery is possible (ask again once after a failed identity check, restore the `K-` of a customer number, read back names and addresses).
- **Arithmetic failures** (end date, instalment band) are left to GRPO in stage 5, where the reward checks the computed value.

## Cost

€0 (workstation).
