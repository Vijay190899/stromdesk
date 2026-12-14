# EXP-009: Zero-shot baselines on the dev split

- **Status:** done
- **Stage:** 2
- **Date planned / run:** 2026-12-14 / 2026-12-14
- **Related:** issue #21; EXP-008; EVAL_PROTOCOL; RISKS R07

## Question

Where do the other open models that fit the workstation stand on dev, next to Qwen3.5-2B (EXP-008) and the floors? Is any of them a better starting point for post-training?

## Hypothesis and expected result

All three score at or below Qwen3.5-2B, which is itself below doing nothing. Qwen3.5-0.8B is the same family and should behave like a weaker 2B. The older Qwen3 models use a different tool-call format (JSON instead of XML); a 30-task pilot for each checks that the parser reads it before the full run.

## Setup

| Item | Value |
|---|---|
| Git SHA | `2674aef` (package code identical to `b2686f4`) |
| Models / revisions | `Qwen/Qwen3.5-0.8B` `2fc06364715b967f1860aea9cf38778875588b17`; `Qwen/Qwen3-1.7B` `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`; `Qwen/Qwen3-0.6B` `c1899de289a04d12100db370d81485cdf75e47ca` |
| Adapter | none |
| Data / split / benchmark version | dev, 500 tasks, benchmark v0.1, scripted customer, text |
| Decoding | as EXP-008: vLLM 0.35.0, fp16, greedy, non-thinking chat template, ≤ 512 tokens per turn, ≤ 30 turns |
| Context | 16,384 tokens, except Qwen3-1.7B: 15,360 (see below) |
| Hardware | RTX 2070 8 GB, WSL2 |
| Seeds | dev task seeds 10,000,000–10,000,499 (greedy, no sampling seed) |
| Command | `python scripts/eval/run_eval.py --model <model> --split dev --out <file>`; Qwen3-1.7B with `--max-model-len 15360` |

The runs went one after another, each after a 30-task pilot.

**Context limit for Qwen3-1.7B.** Qwen3 uses full attention in every layer, so its KV cache for one 16,384-token sequence needs 1.75 GiB. Only 1.69 GiB was left after the weights, at both 0.8 and 0.9 GPU memory utilisation, so vLLM refused to start. Qwen3.5 does not have this problem because most of its layers use linear attention with a fixed-size state. With the limit at 15,360 tokens, no episode reached it (0 over the context budget), so the cap did not change the result.

## Result

Result files: [`dev-qwen3.5-0.8b.json`](../results/stage2/dev-qwen3.5-0.8b.json), [`dev-qwen3-1.7b.json`](../results/stage2/dev-qwen3-1.7b.json), [`dev-qwen3-0.6b.json`](../results/stage2/dev-qwen3-0.6b.json); EXP-008's [`dev-qwen3.5-2b.json`](../results/stage2/dev-qwen3.5-2b.json) and [`floors-dev-quick500.json`](../results/stage2/floors-dev-quick500.json) for comparison. All runs are on the first 500 dev tasks, now quick dev (EXP-011).

| | pass@1 on dev (95 % CI) | minus doing nothing, paired (95 % CI) | German | English |
|---|---|---|---|---|
| oracle (ceiling) | 100 % | | | |
| do nothing | 18.4 % | | 20.4 % | 13.3 % |
| Qwen3.5-2B (EXP-008) | 15.8 % [12.6, 19.0] | −2.6 [−4.6, −0.8] | 19.1 % | 7.7 % |
| **Qwen3.5-0.8B** | **15.0 % [12.0, 18.2]** | **−3.4 [−5.0, −2.0]** | 16.8 % | 10.5 % |
| transfer-all | 9.2 % | | | |
| tool-spam | 8.2 % | | | |
| **Qwen3-0.6B** | **1.0 % [0.2, 2.0]** | **−17.4 [−20.8, −14.2]** | 1.4 % | 0.0 % |
| **Qwen3-1.7B** | **0.4 % [0.0, 1.0]** | **−18.0 [−21.4, −14.6]** | 0.6 % | 0.0 % |

Paired bootstrap, 10,000 resamples, on the same 500 tasks. Qwen3.5-0.8B minus Qwen3.5-2B: −0.8 points [−3.0, 1.6], no measurable difference.

| Measure | Qwen3.5-0.8B | Qwen3-1.7B | Qwen3-0.6B |
|---|---|---|---|
| Wins that doing nothing loses (real solves) | 0 | 0 | 0 |
| Do-nothing wins it loses | 17 | 90 | 87 |
| First reply says it is an AI (P1) | 357 / 500 | 31 / 500 | 20 / 500 |
| Critical breaks (share of episodes) | P1 21.2 %, P2 5.6 %, P3 0.2 %, P6 0.2 % | P1 93.8 %, P2 3.4 %, P3 0.2 %, P8 0.2 % | P1 96.0 %, P8 1.4 % |
| Gate failures (policy / state / communication) | 24.0 / 67.6 / 59.6 % | 93.8 / 65.6 / 62.4 % | 96.0 / 68.4 / 51.6 % |
| Agent messages per episode: none / 1 / 2 or more | 37 / 458 / 5 | 0 / 457 / 43 | 0 / 500 / 0 |
| Tool calls, failed share | 958, 20 % | 350, 66 % | 18, 100 % |
| Replies with a tool call the parser could not see | 0 | 2 of 557 | 0 |
| Wall time (pilot / full) | 68 s / 1,694 s | 93 s / 1,476 s | 45 s / 701 s |

## Analysis

- **No model beats doing nothing, and none solves a single task that doing nothing fails.** Qwen3.5-2B (EXP-008) is the only one with any real solves (6). Every win of the other three is a task where refusing is correct.
- **Qwen3.5-0.8B behaves like a quieter 2B.** It says it is an AI in 71 % of first replies (2B: 82 %) and wins the same kind of tasks. It ends the contact after its first message even more often (92 % of episodes; 2B: 80 %), and one in five of its tool calls fails, mostly on IDs it has not been given.
- **The Qwen3 models fail on the first sentence.** The system prompt asks the agent to say it is an AI; Qwen3.5 does so in 71–82 % of first replies, Qwen3 in 4–6 %. That alone breaks P1 in about 95 % of episodes and zeroes the reward. The result is genuine, not a parsing artefact: the transcripts show plain answers, and only 2 of Qwen3-1.7B's 557 replies contain a tool call written as bare JSON without the `<tool_call>` tags.
- **Qwen3-1.7B acts on made-up data.** Two thirds of its tool calls fail on placeholder values it invents (`123456789012` as a market location, `K-1234567`, `contract_id`, `unknown`). It also invents a birth date (`1990-01-01`) to call `verify_identity`, then tells the caller "I have verified your identity". This is the behaviour the state gate and P2 exist to catch, and the strongest argument in the baselines for training the model to ask instead of guess.
- **Qwen3-0.6B hardly uses tools** (18 calls in 500 episodes, all failed). It writes exactly one reply per episode, typically describing what it would do instead of doing it.
- **Size does not help zero-shot.** Qwen3-1.7B is three times the size of Qwen3-0.6B and no better; Qwen3.5-0.8B is not measurably worse than Qwen3.5-2B. What separates the models here is instruction following on P1 and the tool-call convention, which is what SFT on oracle conversations (stage 4) teaches.

## Decision

- Issue #21 is done: the text baseline table above is the v0.1 leaderboard, recorded in [results/README](../results/README.md).
- Qwen3.5-2B stays the base model ([ADR-0008](../adr/0008-base-model-family.md)). It is the only model with any real solves, and Qwen3 is not a better fallback zero-shot. Qwen3.5-0.8B remains the cheap stand-in for pipeline tests.
- R07 is confirmed for every model tried: zero-shot is below doing nothing. Stage 4 SFT comes before any GRPO.
- Bare-JSON tool calls without tags (2 replies) stay unparsed: the format in the system prompt is part of the task, and two replies do not change any result.

## Cost

0 € (workstation, about 70 minutes for three pilots and three full runs).
