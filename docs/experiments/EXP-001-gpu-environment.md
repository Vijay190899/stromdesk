# EXP-001: GPU training environment on the development workstation

- **Status:** done
- **Stage:** 0
- **Date planned / run:** 2026-12-13 / 2026-12-14
- **Related:** issue #1, ADR-0009, ADR-0014, RISKS R03

## Question

Does the training stack install and run on the development workstation (RTX 2070, WSL2), and which floating-point formats does the GPU run natively?

## Hypothesis and expected result

PyTorch with CUDA works in WSL2; compute capability is 7.5; bf16 is not native (Turing), so fp16 is the only fast low-precision format. fp16 matrix multiplication should be several times faster than fp32 because it runs on tensor cores.

## Setup

| Item | Value |
|---|---|
| Hardware | NVIDIA GeForce RTX 2070 8 GB, driver 610.88; AMD Ryzen 5 5600; 32 GB RAM |
| OS | Windows 11, WSL2 Ubuntu 24.04 (memory limit 24 GB, swap 16 GB) |
| Python | 3.12.3, uv 0.13.15, packages from `uv.lock` (`train` extra) |
| Command | `uv run --extra train python scripts/stage0/check_gpu.py --out docs/results/stage0/exp-001-gpu.json` |
| Matmul benchmark | 4096 × 4096, 3 warm-up + 20 timed iterations |

Resolved versions: torch 2.14.1+cu130, transformers 5.18.0, peft 0.22.0, trl 1.19.0, accelerate 1.16.0, bitsandbytes 0.51.0, unsloth 2026.12.8. Unsloth constrains torch below 2.15 and TRL below 1.20.

## Result

Result file: [`docs/results/stage0/exp-001-gpu.json`](../results/stage0/exp-001-gpu.json).

| Measure | Value |
|---|---|
| CUDA available | yes (CUDA 13.0 build) |
| Compute capability | 7.5 |
| GPU memory total / free at start | 8.00 GiB / 6.98 GiB |
| bf16 native | **no** |
| fp16 matmul | **22.03 TFLOP/s** |
| fp32 matmul | 6.65 TFLOP/s |
| All training libraries import | yes |

## Analysis

- fp16 is 3.3× faster than fp32 on this GPU, confirming that training must run in fp16 (tensor cores) and never fall back to fp32 or emulated bf16.
- About 1 GiB of the 8 GiB is held by the Windows desktop, so **7 GiB** is the working budget for every memory estimate.
- Unsloth writes generated trainer code to `./unsloth_compiled_cache` unless `UNSLOTH_COMPILE_LOCATION` is set. On a repository mounted from Windows this pollutes the working tree; the variable is now documented in the README and the folder is ignored by git and ruff.
- Unsloth warns when it is imported after transformers, PEFT or TRL. Training scripts must import `unsloth` first.

## Decision

- Issue #1 is done. Precision rule in ADR-0009 (fp16 everywhere) is confirmed by measurement; R03 stays open as a configuration risk, not a hardware unknown.
- Memory budget for stage 0 checks: 7 GiB.

## Cost

0 € (workstation). About 6 GB of disk for the environment and the same for the uv cache, both on the WSL2 filesystem.
