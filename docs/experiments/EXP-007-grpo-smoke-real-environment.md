# EXP-007: GRPO smoke run on the real environment

- **Status:** done
- **Stage:** 1
- **Date planned / run:** 2026-12-14 / 2026-12-14
- **Related:** issue #14, ADR-0009, ADR-0016, RISKS R05, R07

## Question

Does `StromdeskEnv` work as TRL's `environment_factory`: are the twelve tools called, is the closing message captured, is every rollout scored? What do memory and step time look like with the real prompt (policy and tool schemas, about 2,400 tokens)? What does an untrained model do?

## Hypothesis and expected result

The plumbing works. Memory rises from 4.85 GiB (toy, EXP-006) because the prompt is about 20× longer. The untrained model scores 0 almost everywhere: it has never seen this policy or the `reply_to_customer` convention.

## Setup

| Item | Value |
|---|---|
| Model | `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, fp16, LoRA r=16 |
| Backend | Unsloth 2026.12.8, TRL 1.19.0 |
| Environment | `stromdesk.env.StromdeskEnv`, reward `stromdesk.env.reward`; task seeds 0–2 (one prompt per step) |
| GRPO | 3 steps, 4 generations, max 1,536 completion tokens, at most 12 tool-calling iterations, loss `dapo`, beta 0, non-thinking chat template |
| Command | `uv run --extra train python scripts/stage1/smoke_grpo.py --steps 3 --out docs/results/stage1/smoke-grpo-qwen35-2b.json` |

## Result

Result file: [`smoke-grpo-qwen35-2b.json`](../results/stage1/smoke-grpo-qwen35-2b.json) (every scored episode with its messages and calls).

| Measure | Value |
|---|---|
| Steps completed | 3 / 3 |
| Peak GPU memory | **6.31 GiB** |
| Step time | 221 s (first step, includes compilation), 82 s, 36 s |
| Episodes scored | 24 (6 groups of 4; TRL sampled the three prompts with repetition) |
| Completion length, mean per step | 81–151 tokens; none truncated |
| Tool calls per rollout, mean per step | 0.25 / 1.6 / 1.1; tool failures 0–11 % |
| Reward | 0 in all 24 episodes |
| Episodes that used `reply_to_customer` | 0 |
| Most common critical breaks | P1 (no AI disclosure) in 19, P2 (data read or written before verifying) in 6 |

A first attempt crashed together with WSL: it ran at the same time as two CPU-heavy sweeps, and Windows ran out of virtual memory. The run above ran alone.

## Analysis

- **The adapter works.** TRL found the twelve tools, ran them, passed the closing answer to the reward function, and the environment scored each rollout with all three gates. Each episode's log is complete enough to see why it failed.
- **The untrained model ignores the conversation.** It never called `reply_to_customer`. In 14 of 24 episodes it answered without any tool call, often asking the caller for their customer number: the right instinct, but a plain answer ends the contact. In the others it called back-office tools without asking the caller anything and then answered. Most answers did not say it was an AI. All 24 rewards were 0, so every group had zero variance and GRPO had nothing to learn from. This is R07 seen on the real task: **SFT on oracle-style conversations (stage 4) has to come before GRPO.**
- **Memory is tight.** 6.31 GiB of about 7 usable, with completions of only about 150 tokens. Real conversations with several customer turns will be longer. On the workstation the levers are 2 generations instead of 4, shorter tool schemas, or gradient checkpointing settings; reported GRPO runs go to the rented 24 GB GPU as planned (R05).
- Step time falls after the first step (compilation) and depends on how many tool rounds the rollouts take.

## Decision

- Issue #14 is done: `StromdeskEnv` is the TRL environment and the episode runner.
- R07 is confirmed on the real environment; the stage 4 SFT data uses the `reply_to_customer` format (ADR-0016).
- R05 stays open: memory on the workstation is close to the limit already at short completions.

## Cost

0 € (workstation).
