# Risk register

Status: **v0.1, 2026-12-13.** Reviewed at every stage gate. L = likelihood, I = impact (H/M/L).

| ID | Risk | L | I | Mitigation | Status |
|---|---|---|---|---|---|
| R01 | Qwen3.5 kernels (Gated DeltaNet / FLA Triton) fail or are slow on Turing | M | H | Stage 0 check; fallback to Qwen3 dense models (ADR-0008). EXP-002: runs correctly on the PyTorch fallback path, but slowly. EXP-003: vLLM's `GDN_ATTN` kernels run on sm_75 (83 tokens/s single, 782 batched). EXP-006: GRPO at 2B runs, 17 s per toy step on fallback paths. Remaining: training speed, tracked in stage 5 | mitigated (works, slow in training) |
| R02 | vLLM fails in WSL2 on sm_75 | M | M | Stage 0 check; `VLLM_WSL2_ENABLE_PIN_MEMORY=1`; fallback to transformers generation for rollouts. EXP-003: vLLM 0.35 serves Qwen3-0.6B and Qwen3.5-2B (with `language_model_only=True`) in WSL2 on sm_75 | retired |
| R03 | Libraries default to bf16, which Turing lacks | H | M | Explicit fp16 settings; a test asserts the training config's precision. EXP-001 confirmed bf16 is not native on the workstation | open |
| R04 | Multi-turn tool support in Unsloth is new and untested in full runs | M | M | Environment written as a TRL `environment_factory` class; plain TRL as fallback (ADR-0009). EXP-004: works at toy scale with both backends; re-check on the real environment in stage 5 | open (toy scale retired) |
| R05 | GPU memory: GRPO at 2B with multi-turn episodes does not fit 8 GB | M | M | Short episodes (≤ 6 tool calls, ≤ 3k tokens); fewer generations; rented GPU for reported runs. EXP-006: toy GRPO at 2B peaks at 4.85 GiB of about 7. EXP-007: the real prompt (about 2,400 tokens) raises it to 6.31 GiB with short completions | open (tight on the workstation) |
| R06 | Reward hacking: refuse-all, tool spam, early exit, format gaming | H | H | Hard gates; no reward for tool counts; floors published; audit before training; no-write share balanced | open |
| R07 | Small base model rarely succeeds, so GRPO groups have zero advantage | H | H | SFT first; curriculum from single-intent tasks; drop zero-variance groups. EXP-004: observed already on a two-tool toy (19 of 20 TRL steps had zero variance with Qwen3-0.6B). EXP-007: on the real environment, untrained Qwen3.5-2B scored 0 in all 24 episodes and never talked to the customer | open (confirmed; SFT first) |
| R08 | Policy text is ambiguous or has loopholes | M | H | Numbered clauses; every task validated by the oracle; loophole audit; issue template for task errors | open |
| R09 | LLM-simulated customer adds noise to evaluation | H | M | Scripted customer for training; pinned simulator with 3 seeds for evaluation; both numbers reported | open |
| R10 | TTS→ASR errors are cleaner than real phone audio | H | M | Phone-line codecs and noise; two ASR systems; text-level number errors; limits stated | open |
| R11 | Licence contamination from TTS voices or models | M | H | Allow-list enforced in code; licence column per sample; audio not redistributed | open |
| R12 | Synthetic templates are memorised; test scores overstate ability | M | H | Held-out templates and intent × complication combinations in test; paraphrase variation | open |
| R13 | Legal rules are simplified incorrectly | M | M | Each clause cites its source; "not legal advice" statement; fictional supplier | open |
| R14 | Budget overrun | M | M | €100 cap; cost logged per experiment; automatic instance shutdown | open |
| R15 | Schedule overrun | H | M | Stage gates; cut lines in PLAN | open |
| R16 | Kaggle session limits interrupt runs | H | L | Checkpoint and resume; adapters pushed to the Hub | open |
| R17 | Results are not reproducible across machines | M | M | Lockfile; provenance in every result file; comparisons within one machine class | open |
| R18 | fp16 training diverges (overflow, NaN) | M | M | Gradient clipping; loss scaling; monitor grad norm and KL; 16-bit LoRA where 4-bit diverges | open |
