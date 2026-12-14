# EXP-004: Multi-turn GRPO with a TRL `environment_factory` toy

- **Status:** done
- **Stage:** 0
- **Date planned / run:** 2026-12-14 / 2026-12-14
- **Related:** issue #5, ADR-0009, RISKS R04

## Question

Does multi-turn GRPO with a stateful tool environment run on the development GPU, first with plain TRL and then with Unsloth? What are the step time and peak memory?

## Hypothesis and expected result

Both backends finish 20 steps with Qwen3-0.6B in fp16. Memory stays far below 7 GiB at this size. Unsloth is faster. With 20 steps and one prompt per step, no learning trend is expected.

## Setup

| Item | Value |
|---|---|
| Model | `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`, fp16, LoRA r=16 / alpha=32 on all linear layers |
| Environment | `MeterDesk` in [`scripts/stage0/check_grpo_toy.py`](../../scripts/stage0/check_grpo_toy.py): two tools (`verify_identity`, `submit_meter_reading`), one rule (verify before recording). The tool logs a rule break instead of blocking it (ADR-0007) |
| Reward | `get_reward()` from the environment's final state: 1 if the one correct reading was recorded with no rule break, else 0 |
| Prompts | Generated German and English requests with a reading, a customer number and a birth date. German numbers use German formatting (`12.345`) |
| GRPO | 20 steps, 1 prompt × 4 generations per step, temperature 1.0, max 512 completion tokens, at most 4 tool-calling iterations, loss `dapo`, beta 0, lr 1e-5, `mask_truncated_completions` on, non-thinking chat template |
| Versions | TRL 1.19.0, transformers 5.18.0, torch 2.14.1+cu130, Unsloth 2026.12.8 |
| Commands | `uv run --extra train python scripts/stage0/check_grpo_toy.py --backend trl\|unsloth --out …` |

## Result

Result files: [`exp-004-grpo-trl.json`](../results/stage0/exp-004-grpo-trl.json), [`exp-004-grpo-unsloth.json`](../results/stage0/exp-004-grpo-unsloth.json).

| Measure | Plain TRL | Unsloth |
|---|---|---|
| Steps completed | 20 / 20 | 20 / 20 |
| Step time, median | 12.4 s | **2.5 s** |
| Wall time for 20 steps | 251 s | 67 s |
| Peak GPU memory | 1.75 GiB | 1.51 GiB |
| Tool calls per rollout (mean over steps) | 0.89 | 1.04 |
| Tool-call parse failures | 0 | 0 |
| Steps with any non-zero reward | 1 of 20 | 5 of 20 |
| Mean reward, last 5 steps | 0.05 | 0.55 |

## Analysis

- **The plumbing works.** TRL parsed Qwen3's tool calls, ran the environment's methods as tools, fed results back, and scored each rollout from the environment's state. No tool-call parse failures occurred in either backend.
- **Unsloth is about 5× faster per step** at this size. Unsloth speeds up both generation and the training pass; this run did not time them separately.
- **Most groups had zero reward variance.** With plain TRL, 19 of 20 steps had all four rollouts score 0. GRPO's advantage is the reward minus the group mean, so such steps produce no gradient. Qwen3-0.6B usually called only one tool, or recorded the reading without verifying. This supports the plan to run SFT before GRPO (stage 4 before stage 5): RL needs a starting policy that sometimes succeeds.
- **The reward difference between backends is not a result.** Unsloth also changes defaults (it sets `epsilon_high = 0.28`, as the DAPO paper recommends), and 20 steps of one prompt each are far too few to compare learning. Both runs used the same seed and data.
- **Unsloth silently replaced the pinned model.** The first Unsloth run logged "Ignoring revision … resolved to `unsloth/Qwen3-0.6B`". The script now passes `use_exact_model_name=True`, and the reported Unsloth run used the pinned revision. The rewards were identical in both runs, so the mirror held the same weights, but every training script must set this option.
- **Unsloth turned some optimisations off on this GPU:** xformers does not load with torch 2.14.1+cu130, and the GRPO "PrefixGrouper" flex-attention kernel needs more shared memory than Turing has. Both fall back to slower paths automatically.
- Memory at 0.6B is not a constraint. The memory question for the 2B development model is answered separately (see the ADR-0008 evidence table).

## Decision

- Issue #5 is done. Multi-turn GRPO with `environment_factory` runs with both backends; **Unsloth is the default** for local GRPO, plain TRL remains the fallback (ADR-0009).
- Rule for all training scripts: load models with `use_exact_model_name=True` under Unsloth, and record the resolved revision.
- R04 (Unsloth multi-turn support untested) is retired for this toy scale; it is re-checked on the real environment in stage 5.

## Cost

0 € (workstation).
