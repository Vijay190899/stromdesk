# EXP-002: Qwen3.5-2B in fp16 on a Turing GPU

- **Status:** done
- **Stage:** 0
- **Date planned / run:** 2026-12-14 / 2026-12-14
- **Related:** issue #2, ADR-0008, ADR-0009, RISKS R01, [EXP-001](EXP-001-gpu-environment.md)

## Question

Can Qwen3.5-2B, the proposed development model (ADR-0008), run on the RTX 2070 in fp16? Specifically:

1. Does it produce well-formed tool calls in German and English?
2. Does running in fp16 change its outputs? The checkpoint is stored in bf16, and fp16 has a smaller range.
3. Does LoRA training in fp16 stay numerically stable, and how much memory does it use?

## Hypothesis and expected result

- The model loads with plain transformers and produces correct tool calls in both languages.
- fp16 logits stay finite and agree with an fp32 reference on almost every token.
- LoRA training for 200 steps shows no NaN or inf losses and stays under the 7 GiB budget from EXP-001.
- The Gated DeltaNet (linear attention) layers may be slow, because their fast kernels are written in Triton and are not known to work on Turing (R01).

## Setup

| Item | Value |
|---|---|
| Hardware and environment | as in [EXP-001](EXP-001-gpu-environment.md) |
| Model | `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, loaded with `AutoModelForCausalLM` (text-only) |
| Precision / attention | fp16 weights, `attn_implementation="sdpa"` |
| Generation | Greedy decoding, max 160 new tokens, non-thinking mode (`enable_thinking=False`). Two tools in the prompt: `verify_identity` and `submit_meter_reading`. One German and one English request, each giving a meter reading, a customer number and a birth date |
| Numerics | One German text of 518 tokens. Logits from the fp16 model on GPU are compared with the fp32 model on CPU |
| Training | LoRA r=16, alpha=32, all linear layers, no dropout; gradient checkpointing; `torch.autocast` fp16 with `GradScaler`; AdamW lr 1e-4; gradient clipping at 1.0; batch size 1; 200 steps over 64 generated examples, each the correct `verify_identity` call for a random customer. The loss covers the answer tokens only |
| Linear-attention kernels | `flash-linear-attention` and `causal-conv1d` not installed, so transformers uses its PyTorch implementation of these layers |
| Command | `uv run --extra train python scripts/stage0/check_qwen35.py --out docs/results/stage0/exp-002-qwen35.json` |

## Result

Result file: [`docs/results/stage0/exp-002-qwen35.json`](../results/stage0/exp-002-qwen35.json).

| Part | Measure | Value |
|---|---|---|
| Load | model class | `Qwen3_5ForCausalLM` |
| Load | weights in GPU memory | 3.51 GiB |
| Load | load time | 503 s (includes the first download) |
| Generation | tool call, German | `verify_identity(customer_id="K-1234567", birth_date="1988-05-03")`, correct |
| Generation | tool call, English | same call, correct |
| Generation | speed, German / English | 9.3 / 18.4 tokens/s (60 new tokens each; German includes warm-up, see Analysis) |
| Generation | peak memory | 3.60 GiB |
| Numerics | fp16 logits finite | yes |
| Numerics | top-1 agreement, fp16 vs fp32 | 99.81 % (1 of 518 tokens differs) |
| Numerics | mean KL(fp32 ‖ fp16) | 2 × 10⁻⁶ |
| Numerics | max absolute log-prob difference | 0.36 |
| Training | trainable parameters | 16.8 M of 1.90 B (0.89 %), stored in fp32 |
| Training | sequence length, mean | 560 tokens |
| Training | NaN / inf losses | 0 |
| Training | steps skipped by the loss scaler | 2 of 200 |
| Training | step time, median | 1.25 s |
| Training | peak memory | 5.34 GiB |

## Analysis

- **Tool calling works in both languages.** The model chose the right tool and filled both arguments correctly. In German it also converted the date "03.05.1988" to ISO format. The output uses Qwen's XML tool-call format (`<tool_call><function=…><parameter=…>`), not JSON. The environment's tool-call parser must accept this format.
- **fp16 is safe for inference.** The outputs are practically the same as in fp32: the mean KL divergence is negligible, and the most likely next token differs at only 1 of 518 positions. The fp16 range was not exceeded on a long German input.
- **fp16 LoRA training is stable.** There were no NaN or inf losses. The two skipped steps were the loss scaler calibrating its scale, which is normal behaviour.
- **This run shows stability, not learning.** The base model already produced the target call, so the loss started at about 0.001 and fell to 0.0 within four steps. The run proves that fp16 training does not break; it says nothing about whether the setup learns a task the model cannot already do. That is tested on real environment data in stage 2.
- **Memory:** 5.34 GiB at 560 tokens and batch size 1 leaves about 1.7 GiB of the 7 GiB budget. GRPO needs several sampled answers per prompt and longer multi-turn sequences, so 2B GRPO on this card will be tight. Whether it fits is measured in issue #5. The plan (ADR-0010) already runs reported GRPO on rented GPUs.
- **Speed:** generation is slow for a 2B model, because the linear-attention layers use the PyTorch fallback (R01: slow, not failing). The German request ran first, so its lower speed included first-call warm-up. An ad-hoc follow-up measurement on the same day confirmed this: after two warm-up generations, 60 tokens ran at 17.5 tokens/s in German and 19.3 in English. In that measurement, reading the 514-token prompt (prefill) took 0.16 s, about 3,200 tokens/s. The time goes into generating new tokens one at a time, not into reading the prompt. The script now runs one warm-up generation before timing, so later runs measure warm speed; the result file above predates that change. Faster rollouts depend on vLLM (issue #4) or on installing the Triton kernels, which is untested on sm_75.

## Decision

- Issue #2 is done: Qwen3.5-2B runs correctly in fp16 on Turing for inference and LoRA training.
- ADR-0008 has three confirmation criteria. Generation and the 200-step run without NaN are met. The criterion "peak memory leaves room for GRPO" cannot be judged until the GRPO check (issue #5) runs. **ADR-0008 stays Proposed** until the stage 0 gate (issue #8); the evidence is recorded in the ADR.
- R01 changes from an unknown to a known cost: the model runs correctly but uses the slow linear-attention path.

## Cost

0 € (workstation). The model download is 4.3 GB, stored in the Hugging Face cache on the WSL2 filesystem.
