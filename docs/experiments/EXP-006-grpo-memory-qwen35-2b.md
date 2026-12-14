# EXP-006: GRPO memory with Qwen3.5-2B on the workstation

- **Status:** done
- **Stage:** 0
- **Date planned / run:** 2026-12-14 / 2026-12-14
- **Related:** issue #8, ADR-0008, ADR-0009, RISKS R01, R05

## Question

ADR-0008's last open criterion: does GRPO with the 2B development model leave room in 8 GB? EXP-002 measured SFT (5.34 GiB at 560 tokens), EXP-004 measured GRPO only at 0.6B.

## Hypothesis and expected result

With Unsloth and LoRA, the toy GRPO run fits in about 5 GiB. Step time is far slower than at 0.6B, because Qwen3.5's linear-attention layers use slow fallback paths on this GPU (EXP-002).

## Setup

As EXP-004 (same `MeterDesk` toy environment, script and GRPO settings), with these differences:

| Item | Value |
|---|---|
| Model | `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, fp16, LoRA r=16 on all linear layers (10.9 M trainable parameters) |
| Backend | Unsloth 2026.12.8 (the default from EXP-004) |
| Steps | 5 (memory and speed, not learning) |
| Command | `uv run --extra train python scripts/stage0/check_grpo_toy.py --backend unsloth --model Qwen/Qwen3.5-2B --steps 5 --out …` |

## Result

Result file: [`exp-006-grpo-qwen35-2b-unsloth.json`](../results/stage0/exp-006-grpo-qwen35-2b-unsloth.json).

| Measure | Value |
|---|---|
| Steps completed | 5 / 5 |
| Peak GPU memory | **4.85 GiB** |
| Step time | 67 s (first step, includes compilation), then 4.9 / 27.0 / 7.6 / 17.3 s; median 17.4 s |
| Wall time | 127 s |
| Completion length, mean per step | 82–126 tokens; none truncated |
| Tool calls per rollout, mean per step | 0.75–1.75; 0 tool failures |
| Mean reward per step | 0, 0, 0, 0.75, 0.25 |

Fallbacks logged: xformers does not load (PyTorch attention is used), and `causal_conv1d` is not installed, so Qwen3.5's short convolutions run on the reference PyTorch implementation.

## Analysis

- **The memory criterion is met at toy scale.** 4.85 GiB of about 7 GiB usable leaves about 2 GiB. Real stromdesk episodes are longer (the R05 mitigation caps them at 6 tool calls and about 3,000 tokens), and activation memory grows with sequence length, so this headroom is needed. If it runs out, the levers are fewer generations per prompt, shorter episodes, or the rented GPU (R05).
- **Qwen3.5-2B uses tools from the start.** Qwen3-0.6B in EXP-004 had any reward in only 1 of 20 steps with plain TRL and 5 of 20 with Unsloth. Here, the 2B model called tools in every step, and two of five steps had reward variance, so GRPO had a learning signal. Five steps are too few to say more.
- **Step time is the cost.** A median of 17 s per step is about 7× the 0.6B run. It varies with how many tool rounds the rollouts take. Installing `causal_conv1d` (a CUDA extension) may help; that is a speed task for stage 5, not a blocker.

## Decision

- ADR-0008's third criterion is met at toy scale: **ADR-0008 is Accepted** (Qwen3.5-2B as development model, Qwen3 as fallback).
- Long-episode memory is re-measured on the real environment in stage 5, before any reported run (R05 stays open).

## Cost

0 € (workstation).
