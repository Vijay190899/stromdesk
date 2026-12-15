# Plan

Status: **v0.1, 2026-12-13.** Changes to this plan are recorded in the [build log](BUILD_LOG.md) and, where they change a decision, in an [ADR](adr/README.md).

## Objective

Build and publish three artefacts:

1. **`stromdesk-gym`**: a deterministic, seeded environment that simulates the customer service of a fictional German electricity supplier, in German and English, with code-checked rewards.
2. **`stromdesk-bench`**: a versioned benchmark on that environment, with a text track and a voice track, floors, and a leaderboard of open models.
3. **`stromdesk-agent`**: a small open model post-trained on the environment (SFT, then multi-turn GRPO), with ablations that answer the research question below.

## Research question

> For a small open model (about 2–4B parameters) acting as a bilingual customer-service agent under written policy, how much does multi-turn GRPO with code-checked rewards add over supervised fine-tuning on correct trajectories, on task success and on policy adherence, in text and under speech-recognition noise?

Secondary questions:

- Does a skill trained in one language transfer to the other (train DE → test EN, and the reverse)?
- How much does training on ASR-noisy transcripts recover of the drop from text to voice?
- Which policy clauses do small models break most, and does RL reduce those breaches or only raise task success?

A null result on the main question is a valid outcome and will be reported as such.

## Scope

In scope: text and voice (speech in, speech out through a cascade); German and English; one domain (electricity supply to households); single-agent conversations with one customer.

Out of scope: images and documents (ADR-0004); real customer data of any kind; production deployment; telephony integration beyond simulation.

## Stages and gates

Each stage ends at a gate. A stage is not closed until its gate is met or a decision to change the gate is recorded in an ADR.

| Stage | Deliverables | Gate |
|---|---|---|
| **0 · Foundations** | Repository, documentation skeleton, CI; WSL2 training environment; hardware checks (see below) | ADR-0008 (base model) and ADR-0009 (training stack) moved from *Proposed* to *Accepted* on measured evidence |
| **1 · Environment** | Database schema and seed data generator; tools; policy clauses (DE and EN); task generator; oracle solver; scorer; scripted user; floors | Oracle scores 1.0 on every generated task; each floor is measured; refuse-all ≤ 25%; reward-hacking audit recorded; ≥ 90% line coverage on the scorer |
| **2 · Benchmark v0.1** | Frozen train/dev/test splits; evaluation harness; pinned LLM-simulated user (moved to v0.2, [ADR-0020](adr/0020-v0-1-with-scripted-customer.md)); open-model leaderboard (text) | Seed-to-seed variance measured on dev; v0.1 tagged; test split kept private |
| **3 · Voice** | TTS voice pool with licence column; phone-line simulation; ASR; ASR-noisy transcripts; voice track of the benchmark | Text-vs-voice gap measured for at least three baselines; entity accuracy reported |
| **4 · SFT** | Trajectory dataset (grounded demonstrator, [ADR-0021](adr/0021-sft-data-and-training.md); then the SFT model's own filtered trajectories, clean + ASR-noisy); LoRA SFT runs | SFT model beats the zero-shot model of the same size on dev, 95% CIs not overlapping |
| **5 · GRPO** | Multi-turn GRPO runs; ablations (reward variants, group size, ASR-noise share, language mix) | Improvement over SFT with CIs, or a null result with its analysis |
| **6 · Release** | Final test-split evaluation; quantised serving; cost and latency per conversation; model card, dataset card, environment package; write-up | Artefacts published; every reported number traceable to a committed result file |

### Stage 0 hardware checks

These checks remove the known risks before any environment code depends on them. Each produces a short experiment record.

| Check | Pass condition |
|---|---|
| Qwen3.5-2B loads and generates in fp16 on the development GPU (Turing, sm_75) | Correct German and English generation; tokens/s recorded |
| LoRA SFT step on Qwen3.5-2B in 16-bit | Peak memory recorded; no NaN in fp16 over 200 steps |
| vLLM in WSL2 on sm_75 | Serves a Qwen3 model; throughput recorded; or documented failure and fallback |
| TRL GRPO with an `environment_factory` toy environment, Qwen3-0.6B, 20 steps | Runs to completion; peak memory and step time recorded |
| faster-whisper (`int8_float16`) and Piper in WSL2 | German and English round trip (TTS → ASR) works; real-time factor recorded |

If Qwen3.5 fails on the development hardware, the fallback in ADR-0008 (Qwen3 dense models) is used and the ADR is updated.

## Schedule

Part-time, about 15 hours a week, starting 2026-12-14. Dates are targets, not commitments; slips are logged.

```mermaid
gantt
    dateFormat  YYYY-MM-DD
    title stromdesk schedule (target)
    section Build
    0 Foundations           :s0, 2026-12-14, 7d
    1 Environment           :s1, after s0, 21d
    2 Benchmark v0.1        :s2, after s1, 7d
    3 Voice                 :s3, after s2, 14d
    4 SFT                   :s4, after s3, 7d
    5 GRPO                  :s5, after s4, 14d
    6 Release               :s6, after s5, 10d
```

Target completion: early March 2027; the holiday weeks may move this to mid-March. Stage due dates are tracked as GitHub milestones.

## Cut lines

If the schedule slips, scope is cut in this order, and each cut is recorded in an ADR:

1. Speech-native model comparison (voice stays as a cascade only).
2. 4B-parameter runs (results reported at 2B only).
3. Mid-conversation language switching tasks.
4. Cross-lingual transfer experiment.

The environment, the text benchmark, SFT, GRPO and the voice track through the cascade are not cut.

## Budget

Cap: **€100** for rented GPU time and API calls over the whole project. Expected: €60–100. Every experiment record carries its cost; the running total is in [COMPUTE](COMPUTE.md). Spending stops at the cap until the plan is revised.

## Definition of done

- Every number in the README and the write-up links to a result file in `docs/results/` produced by a tagged commit.
- Every decision that shaped the result has an ADR; every failed run that cost more than one hour has a post-mortem in `docs/failures/`.
- The environment installs with one command and runs its tests on CPU.
- The model card states the intended use, the limits, and the evaluation it was measured on.
