# Compute

Status: **v0.1, 2026-12-13.** Decision: [ADR-0010](adr/0010-compute-split.md).

## Where each job runs

| Machine | Hardware | Used for |
|---|---|---|
| Development workstation | NVIDIA RTX 2070 8 GB (Turing, sm_75; fp16 only, no FlashAttention-2), 32 GB RAM, WSL2 Ubuntu | Environment code and tests, reward debugging, smoke runs, SFT and GRPO at ≤ 2B parameters for debugging, ASR, evaluation of small models |
| Kaggle (free tier) | 2 × T4 16 GB | Overflow for 2B runs; sessions are capped, so jobs checkpoint and resume |
| Rented GPU | RTX 4090 24 GB / L40S 48 GB (Ada) | Every reported GRPO run, every 4B run, Qwen3-TTS data generation, the speech-native comparison |

## Rules

- A run whose numbers are reported uses one machine class and one frozen config for every arm of its comparison.
- Debugging happens on the workstation; rented time is for runs that have already passed a smoke test.
- fp16 is set explicitly everywhere (`fp16=True`, `dtype=torch.float16`, `compute_type="int8_float16"`); library defaults are never trusted on precision.
- Dependencies are pinned in `uv.lock`; the rented machines use the same lockfile.
- Rented runs checkpoint at least every 30 minutes and push LoRA adapters to a private Hugging Face repository.
- Instances are stopped by a script at the end of each job; no instance runs unattended without an automatic shutdown. Procedure: [RENTED_GPU](RENTED_GPU.md).

## Budget

Cap: **€100** for rented GPUs and API calls. Spending stops at the cap until the plan is revised in an ADR.

## Cost log

Rented machines bill in US dollars; amounts are kept in dollars rather than converted at a guessed rate.

| Date | Experiment | Machine | Hours | Cost | Running total |
|---|---|---|---|---|---|
| 2026-12-17/18 | EXP-018, EXP-020, EXP-021, EXP-022, phrase writing (ADR-0025) | RunPod L40S 48 GB, $1.12/h, 19:07–02:56 UTC | 7.8 | $8.76 | $8.76 |
| 2026-12-18 | EXP-021 round 4: Qwen3.5-2B and Qwen3.5-9B zero-shot | RunPod L40S 48 GB, $1.12/h, about 03:35–05:04 UTC; the pod deleted itself after its results were copied and checked | about 1.5 | about $1.70 (to be replaced by the billed amount) | about $10.46 |
| 2026-12-19 | EXP-023: demo-v3 and demo-v4 on v0.2 dev and at limit 1, 9B judge | RunPod L40S 48 GB, $1.12/h, about 07:00–07:43 UTC; deleted after its results were copied and checked | about 0.7 | about $0.80 | about $11.26 |
