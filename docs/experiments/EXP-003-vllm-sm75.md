# EXP-003: vLLM on a Turing GPU (sm_75)

- **Status:** done
- **Stage:** 0
- **Date planned / run:** 2026-12-13 / 2026-12-14
- **Related:** issue #4, ADR-0008, ADR-0009, ADR-0015, RISKS R01, R02

## Question

Does vLLM serve the candidate models in fp16 on the development GPU (compute capability 7.5), with a working tool call? How fast are single-sequence and batched generation? GRPO rollouts and the evaluation harness both need fast batched generation.

## Hypothesis and expected result

Qwen3-0.6B runs with a Triton attention backend, since FlashAttention 2 needs compute capability 8.0. Qwen3.5-2B is uncertain: its 18 linear-attention (Gated DeltaNet) layers need kernels that may not support sm_75. If it fails, Qwen3 is the fallback (ADR-0008).

## Setup

| Item | Value |
|---|---|
| Models | `Qwen/Qwen3-0.6B` rev `c1899de289a04d12100db370d81485cdf75e47ca`; `Qwen/Qwen3.5-2B` rev `15852e8c16360a2fea060d615a32b45270f8a8fc` |
| Engine | vLLM 0.35.0 (pins torch 2.14.0+cu130), in its own environment `/root/.venvs/vllm` (ADR-0015), fp16, `max_model_len` 4096, `gpu_memory_utilization` 0.75, `max_num_seqs` 32 |
| Qwen3.5-2B | `language_model_only=True`: the checkpoint is a vision-language model, and loading the vision tower leaves no memory for the KV cache (first attempt below) |
| Tool call | One German request with a customer number and a birth date, the `verify_identity` schema, greedy decoding, non-thinking chat template |
| Speed | One warm-up call, then one sequence of 256 new tokens, then 32 sequences × 256 tokens at once |
| Command | `VLLM_WSL2_ENABLE_PIN_MEMORY=1 ~/.venvs/vllm/bin/python scripts/stage0/check_vllm.py --model … --out …` |

## Result

Result files: [`exp-003-vllm-qwen3-0.6b.json`](../results/stage0/exp-003-vllm-qwen3-0.6b.json), [`exp-003-vllm-qwen3.5-2b.json`](../results/stage0/exp-003-vllm-qwen3.5-2b.json). Memory and backend lines are from the vLLM logs.

| Measure | Qwen3-0.6B | Qwen3.5-2B |
|---|---|---|
| Runs on sm_75 | yes | yes, with `language_model_only=True` |
| Attention backends | `TRITON_ATTN` (28 layers) | `GDN_ATTN` (18 linear-attention layers), `TRITON_ATTN` (6 full-attention layers) |
| torch.compile | on | off (vLLM chose compilation mode NONE for this model; CUDA graphs still captured) |
| Weights in memory | 1.12 GiB | 3.56 GiB |
| KV cache available | 4.48 GiB | 1.78 GiB |
| Load time, incl. compile and graph capture | 62.3 s | 53.7 s |
| Correct `verify_identity` tool call | no (answered in prose) | **yes** |
| Single sequence | 165 tokens/s | 83 tokens/s |
| 32 sequences × 256 tokens | 755 tokens/s (10.9 s) | 782 tokens/s (10.5 s) |

First attempt with Qwen3.5-2B, without `language_model_only`: vLLM loaded the vision tower, profiled memory with a dummy image, and stopped with "No available memory for the cache blocks" (−1.06 GiB of KV cache).

## Analysis

- **R01 is retired for inference.** Qwen3.5-2B's linear-attention layers run on vLLM's Triton-based `GDN_ATTN` kernels on sm_75. In transformers they fall back to a slow PyTorch path (EXP-002: 17–19 tokens/s), while vLLM gives 83 tokens/s for one sequence and 782 tokens/s for 32.
- **Batched throughput is similar for both models** (755 vs 782 tokens/s), although the 2B model is 3× larger. At batch 32 the GPU is busy either way, and Qwen3.5's linear-attention layers keep a fixed-size state instead of a growing KV cache. The 0.6B number is from a compiled model and the 2B number is not, so this is not a clean comparison of architectures.
- **Qwen3-0.6B did not call the tool.** It answered in prose. This is a single greedy sample, but it fits EXP-004, where Qwen3-0.6B often skipped tools. It is not a candidate for the agent; it stays the fast smoke-test model.
- **Memory is the limit at 2B.** 1.78 GiB of KV cache is enough for development rollouts at 4,096 tokens, but GRPO with vLLM *and* the training model on one 8 GB GPU will not fit. On the workstation GRPO generates with the training model (Unsloth), and vLLM is for evaluation; colocated vLLM generation is for rented GPUs (ADR-0009).
- vLLM pins its own torch version, so it lives in its own environment (ADR-0015).

## Decision

- Issue #4 is done. vLLM works on sm_75 for both candidate families; Qwen3.5-2B needs `language_model_only=True`.
- The evaluation harness uses vLLM. On the workstation, GRPO generation stays with Unsloth (EXP-004); vLLM generation during GRPO is planned for rented GPUs.
- R01 (Qwen3.5 linear attention on Turing) is retired for inference; training speed with the PyTorch fallback remains part of R01 until the GRPO memory check at 2B.

## Cost

0 € (workstation).
