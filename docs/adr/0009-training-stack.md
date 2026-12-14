# ADR-0009: Training stack: TRL + Unsloth, fp16, `environment_factory`

- **Status:** Accepted (2026-12-14, stage 0 gate)
- **Date:** 2026-12-13
- **Related:** ADR-0008, ADR-0010

## Context

Multi-turn GRPO with tool calls must run on one 8 GB Turing GPU for development and on one 24 GB GPU for reported runs.

## Options considered

1. **TRL `GRPOTrainer`** with `environment_factory` (stateful multi-turn environments), optionally accelerated by **Unsloth**: single-GPU, LoRA, fp16, vLLM colocate mode. Unsloth's multi-turn tool support was merged in late 2026 and is not yet proven in full runs.
2. **OpenPipe ART**: built on Unsloth and vLLM; documented multi-turn agent route.
3. **verl, SkyRL, rLLM, OpenRLHF, prime-rl**: Ray/FSDP multi-GPU designs; poor fit for one small GPU.

## Decision

TRL GRPO with the environment written as an `environment_factory` class; Unsloth for speed where it works; plain TRL as fallback with the same environment class. Settings fixed explicitly: `fp16=True`, `attn_implementation="sdpa"`, loss type `dapo` (TRL default), `mask_truncated_completions=True`, β = 0 initially. Versions pinned in `uv.lock`.

## Consequences

- The environment API is shaped by TRL's `environment_factory` interface; adapters for other formats (verifiers, OpenEnv) come later.
- Precision is never left to library defaults (TRL defaults to bf16, which Turing lacks).

## Confirmation

Stage 0 check: a toy `environment_factory` environment trains Qwen3-0.6B for 20 GRPO steps on the workstation, with peak memory and step time recorded. Pass → Accepted.

### Evidence

[EXP-004](../experiments/EXP-004-grpo-environment-factory.md): both backends completed 20 steps with no tool-call parse failures. Plain TRL took 12.4 s per step at 1.75 GiB peak; Unsloth took 2.5 s per step at 1.51 GiB. Findings that change how the stack is used:

- Unsloth must load models with `use_exact_model_name=True`, or it swaps in its own mirror and ignores the pinned revision.
- Unsloth changes some GRPO defaults (for example `epsilon_high = 0.28`); every run records the effective configuration, not only the script's arguments.
- On Turing, xformers and Unsloth's GRPO PrefixGrouper kernel are unavailable; the fallbacks are automatic.

[EXP-006](../experiments/EXP-006-grpo-memory-qwen35-2b.md): the same toy with Qwen3.5-2B under Unsloth peaks at 4.85 GiB, 17 s per step. [EXP-003](../experiments/EXP-003-vllm-sm75.md): vLLM runs on sm_75 but does not fit next to the training model in 8 GB, so on the workstation GRPO generates with Unsloth and vLLM is used for evaluation. The pass condition is met: **Accepted**.
