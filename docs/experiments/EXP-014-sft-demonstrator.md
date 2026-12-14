# EXP-014: SFT on demonstrator conversations (stage 4 gate)

- **Status:** running
- **Stage:** 4
- **Date planned / run:** 2026-12-14 / 2026-12-14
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

Pending.

## Analysis

Pending.

## Decision

Pending.

## Cost

€0 (workstation).
