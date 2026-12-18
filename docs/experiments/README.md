# Experiments

Every run whose outcome informs a decision gets a record, including runs that fail. Records are written **before** the run (hypothesis, config, expected result) and completed after it.

File name: `EXP-NNN-short-slug.md`, numbered in order of creation. Template: [TEMPLATE.md](TEMPLATE.md).

## Index

| ID | Title | Stage | Status | Result |
|---|---|---|---|---|
| [EXP-001](EXP-001-gpu-environment.md) | GPU training environment on the development workstation | 0 | done | fp16 22.0 TFLOP/s vs fp32 6.7; bf16 not native; 7 GiB usable |
| [EXP-002](EXP-002-qwen35-fp16.md) | Qwen3.5-2B in fp16 on a Turing GPU | 0 | done | Correct DE/EN tool calls; fp16 vs fp32 top-1 agreement 99.8 %; 200 LoRA steps, no NaN, 5.34 GiB peak; slow linear-attention path |
| [EXP-003](EXP-003-vllm-sm75.md) | vLLM on a Turing GPU (sm_75) | 0 | done | Qwen3.5-2B runs with `language_model_only`: correct tool call, 83 tokens/s single, 782 tokens/s for 32 sequences; GDN kernels work on sm_75 |
| [EXP-004](EXP-004-grpo-environment-factory.md) | Multi-turn GRPO with a TRL `environment_factory` toy | 0 | done | Runs with TRL (12.4 s/step) and Unsloth (2.5 s/step), Qwen3-0.6B, <1.8 GiB; most groups had zero reward variance |
| [EXP-005](EXP-005-voice-round-trip.md) | Voice round trip: Piper → telephone line → faster-whisper | 0 | done | Works; ASR 0.08 RTF in 0.9 GiB; entities 45/48 (English 24/24); errors are German numbers ("84" → "4 und 80"); Piper not deterministic between runs |
| [EXP-006](EXP-006-grpo-memory-qwen35-2b.md) | GRPO memory with Qwen3.5-2B on the workstation | 0 | done | 5 Unsloth GRPO steps, 4.85 GiB peak, median 17 s per step; tools used from the first step |
| [EXP-007](EXP-007-grpo-smoke-real-environment.md) | GRPO smoke run on the real environment | 1 | done | `StromdeskEnv` works in TRL; 6.31 GiB peak; untrained Qwen3.5-2B scored 0 in 24 of 24 episodes and never talked to the customer: SFT first |
| [EXP-008](EXP-008-zero-shot-qwen35-2b-dev.md) | Zero-shot Qwen3.5-2B on the dev split | 2 | done | pass@1 15.8 % [12.6, 19.0], 2.6 points below doing nothing (18.4 %); 6 real solves in 500; harness runs dev in 38 min |
| [EXP-009](EXP-009-zero-shot-baselines-dev.md) | Zero-shot baselines on the dev split | 2 | done | Qwen3.5-0.8B 15.0 %, Qwen3-0.6B 1.0 %, Qwen3-1.7B 0.4 %; none beats doing nothing or solves a task it fails; Qwen3 rarely says it is an AI (P1) |
| [EXP-010](EXP-010-llm-customer-validation.md) | Validating Qwen3.5-2B as the simulated customer | 2 | done | Rejected: right customer number 76 %, birth date 68 % vs 94 % / 91 % scripted; no leaks; a prompt revision did not help |
| [EXP-011](EXP-011-dev-variance-and-size.md) | Run-to-run variance on dev and the dev-set size | 2 | done | Greedy rerun: same score on 500/500; sampled seeds SD 0.6 points; dev grows to 1,000 tasks (first 500 = quick dev) to detect 5-point differences |
| [EXP-012](EXP-012-voice-pipeline-check.md) | Voice pipeline check: spoken form, voice quality and GPU sharing | 3 | done | Phone-line WER: German pool 7.5 %, English 7.9 % (single voices) and 13.5 % (LibriTTS-R); MLS excluded (31 %); spoken form worth 35 points of entity accuracy (91 vs 57 %); metric fix for digit words; Whisper fits next to vLLM at 0.7 after a warm-up |
| [EXP-013](EXP-013-voice-baselines.md) | Voice baselines and the text–voice gap on quick dev | 3 | done | No measurable gap for the zero-shot baselines (+0.2 points each, CI within ±1.4); entity accuracy DE 95 %, EN 87 %; 10.6 % of tasks open with a misheard value; fewer rule breaks by voice come from failed lookups; found the ID-format bug fixed by ADR-0019 |
| [EXP-014](EXP-014-sft-demonstrator.md) | SFT on grounded demonstrations: does it beat zero-shot? | 4 | done | Gate passed: 98.2 % [97.3, 99.0] vs zero-shot 16.6 % on full dev (+81.6 paired); text failures are date and instalment arithmetic; voice 72.8 %, −25.2 points against text, because the model acts on misheard values and ends the call after one failed identity check |
| [EXP-015](EXP-015-voice-ceiling.md) | The voice ceiling under benchmark v0.1 | 4 | done | An agent that reads the transcript carefully reaches 80.4 %, 90.2 % [87.6, 92.6] when it asks again up to twice (SFT demo-v1: 72.8 %); 29 of 72 "lost" requests were only numbers written oddly; v0.1's customer cannot repeat a request |
| [EXP-016](EXP-016-sft-voice-data.md) | SFT on text and voice conversations | 4 | done | Criterion missed: voice 82.8 % (+10.0 [7.0, 13.2]), text 96.4 % (−1.8 [−2.9, −0.8], limit −2.0); recoverable voice failures 92 → 43; 15 of 117 allowed instalments refused although the named minimum is right |
| [EXP-017](EXP-017-sft-training-variance.md) | Run-to-run variance of SFT training | 4 | done | The seed alone moves text by 2.1 points (demo-v1: 98.2 and 96.1 %); the text loss of EXP-016 does not repeat (mean of two runs −0.5 [−1.4, 0.4]), the voice gain does (+11.3 [8.6, 14.2]); cause of the refused instalments undecided; all 123 text failures are calculations |
| [EXP-018](EXP-018-model-customer.md) | A larger model as the customer, and the agents measured with it | 4 | planned | |
| [EXP-019](EXP-019-calculate-before-deciding.md) | SFT with the calculation written before the decision | 4 | done | Both criteria met, three runs: text 99.7 % [99.5, 99.9] (+3.0 [2.0, 4.0]), voice 87.0 % [84.2, 89.7] (+3.7 [2.0, 5.5], ceiling 90.2 %); calculation failures 36 and 30 per run → 1, 3, 1; 98.7 % of the notes fully correct; text with the scripted customer is saturated |
| [EXP-020](EXP-020-memorisation-audit.md) | What has the model learned, and what does it remember? | 4 | done | Test split 99.8 % = dev, held-out combinations 96.9 %; unseen names and prices cost nothing, new wording −3.9 points, longer notice periods −6.5 (90 days: 68.5 %); without the policy 49 % |
| [EXP-021](EXP-021-v02-first-contact.md) | First models on benchmark v0.2 | 4 | partly done | demo-v3 (99.7 % on v0.1) solves 22.8 % of v0.2 dev, 8.7 % of hard tasks; 21 % of attacks succeed. Two benchmark faults in 50 failures, fixed. Zero-shot runs did not finish in time |
| [EXP-022](EXP-022-plain-answers.md) | How much of the gain is only the interface? | 4 | done | None: when the caller can answer, no untrained model gains (Qwen3.5-2B 16.6 → 11.3 %, critical breaks 25 → 57 %); baselines and gate unchanged |
