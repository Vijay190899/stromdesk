# ADR-0008: Base model family: Qwen3.5, fallback Qwen3

- **Status:** Accepted (2026-12-14, stage 0 gate)
- **Date:** 2026-12-13
- **Related:** ADR-0009, ADR-0010

## Context

The agent model must: be openly licensed for publishing fine-tuned weights; support tool calling in its chat template; write German and English; fit LoRA training at about 2B parameters in 8 GB on a Turing GPU (fp16) and at 4B on a 24 GB GPU; have a size ladder for fast iteration.

## Options considered

| Family | Licence | Notes |
|---|---|---|
| **Qwen3.5** (0.8B / 2B / 4B / 9B) | Apache-2.0 | Strongest published small-model tool-use numbers in the family's own reports; 0.8B writes weak German; uses Gated DeltaNet layers whose Triton kernels are unproven on Turing; Unsloth does not use vLLM for it, so GRPO rollouts are slower; 16-bit LoRA recommended over QLoRA |
| **Qwen3** (0.6B / 1.7B / 4B) | Apache-2.0 | Mature tooling; QLoRA and vLLM both work; Qwen3-1.7B scores 7.8% on τ-bench retail |
| **Gemma 4** (E2B / E4B) | Apache-2.0 | Good multilingual scores; fails in vLLM on Turing (attention head size); heavier |
| SmolLM3-3B, Phi-4-mini, Ministral 3B | Apache / MIT | Weaker or undocumented German |
| German-specific small models | various | No tool calling or research-only licences |

## Decision

Qwen3.5: 0.8B for pipeline debugging only, **2B as the main development model**, 4B as the main reported model on rented GPUs. Fallback: Qwen3 1.7B / 4B. Non-thinking mode throughout.

## Consequences

- If the fallback is taken, results are reported for Qwen3 and this ADR is superseded.
- Model revisions are pinned by commit hash.

## Confirmation

Stage 0 checks (see [PLAN](../PLAN.md#stage-0-hardware-checks)): Qwen3.5-2B generates correctly in fp16 on sm_75, a 200-step LoRA run shows no NaN, and peak memory leaves room for GRPO. Pass → Accepted. Fail → fallback.

### Evidence so far

| Criterion | Status | Source |
|---|---|---|
| Generates correctly in fp16 on sm_75 | met: correct tool calls in German and English; fp16 vs fp32 top-1 agreement 99.8 % | [EXP-002](../experiments/EXP-002-qwen35-fp16.md) |
| 200-step LoRA run without NaN | met: 0 NaN or inf losses, 2 of 200 steps skipped by the loss scaler | [EXP-002](../experiments/EXP-002-qwen35-fp16.md) |
| Peak memory leaves room for GRPO | met at toy scale: GRPO with Unsloth peaks at 4.85 GiB of about 7 GiB (completions of about 100 tokens); SFT at 560 tokens peaks at 5.34 GiB. Long episodes are re-measured in stage 5 (R05) | [EXP-006](../experiments/EXP-006-grpo-memory-qwen35-2b.md), [EXP-002](../experiments/EXP-002-qwen35-fp16.md) |

The linear-attention layers run on slow fallback paths in transformers and Unsloth on this GPU (17–19 tokens/s generation, 17 s per toy GRPO step). vLLM's kernels do run on sm_75 (83 tokens/s single, 782 for 32 sequences, [EXP-003](../experiments/EXP-003-vllm-sm75.md)), so evaluation is fast; training speed is a cost, not a failed criterion. All three criteria are met, so the ADR is Accepted; the fallback to Qwen3 stays available if long-episode memory fails in stage 5.
