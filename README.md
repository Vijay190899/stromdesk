<p align="center">
  <img src="assets/banner.svg" alt="stromdesk: training small LLM agents with reinforcement learning to serve the customers of a German energy supplier, in German and English, by text and by voice" width="100%">
</p>

<p align="center">
  <a href="https://github.com/Vijay190899/stromdesk/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Vijay190899/stromdesk/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-2E7D5B"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776AB">
  <img alt="Status: building in public" src="https://img.shields.io/badge/status-building%20in%20public-F08A34">
  <img alt="Stage 4 of 6: SFT" src="https://img.shields.io/badge/stage-4%20of%206%20·%20SFT-173A5C">
  <img alt="Languages: German, English" src="https://img.shields.io/badge/languages-DE%20·%20EN-555">
  <img alt="Modalities: text, voice" src="https://img.shields.io/badge/modalities-text%20·%20voice-555">
  <a href="https://github.com/Vijay190899/stromdesk/commits/main"><img alt="Last commit" src="https://img.shields.io/github/last-commit/Vijay190899/stromdesk"></a>
</p>

<p align="center">
  <b>English</b> · <a href="README.de.md">Deutsch</a>
</p>

**stromdesk** is an open reinforcement-learning environment, a benchmark, and a small trained model for one job: serving the customers of a fictional German electricity supplier, by chat or by phone, in German or English, while following the rules a real supplier has to follow.

> [!NOTE]
> **Building in public.** The environment (stage 1), benchmark [v0.1](https://github.com/Vijay190899/stromdesk/releases/tag/v0.1) with its first baselines (stage 2) and the voice track with its baselines (stage 3) are done. Supervised fine-tuning (stage 4) has met its gate: a LoRA-trained Qwen3.5-2B passes 99.7 % of dev tasks as text and 87.0 % by voice (mean of three training runs), against 16.6 % and 16.0 % untrained. The caller in these tests is a scripted customer, the same one as in training. Next, a larger model plays the customer (v0.2); multi-turn RL (stage 5) follows. Every number here comes from a committed result file that names the code version, model revision, hardware and seed. The [build log](docs/BUILD_LOG.md) records progress, and every decision is an [ADR](docs/adr/README.md).

## Why

- **Small models, real rules.** Customer-service agents in regulated markets must verify identity before touching personal data, respect notice periods, disclose that they are an AI, and hand over to a person when they should. Large API models do this reasonably well. Small open models that a supplier could run on its own hardware mostly do not: Qwen3-1.7B completes 7.8% of τ-bench retail tasks. stromdesk measures how far post-training closes that gap.
- **No German energy-domain agent benchmark exists.** τ-bench and τ²-bench cover retail, airline and telecom; a German localisation of them exists, and Ticket-Bench covers ticket purchases in six languages. None covers an energy supplier, native German policy text grounded in German energy law, or spoken customer calls.
- **Rewards a program can check.** Every episode is scored by code against the final database state and a list of policy clauses. There is no LLM judge in the reward, so training cannot learn to please a judge.
- **One open question.** Recent work reports both large gains from multi-turn RL for small tool-use agents and almost none over a strong supervised baseline. stromdesk tests which holds for a German and English customer-service domain, and reports the answer either way.

## What it contains

| Part | Name | What it is | Status |
|---|---|---|---|
| Environment | `stromdesk-gym` | Simulated supplier back office: customers, contracts, meters, readings, instalments; tools; numbered policy clauses; seeded task generator; oracle solver; scorer | Built: spec v0.1 implemented, oracle solves every task ([spec](docs/ENVIRONMENT_SPEC.md), [reward audit](docs/REWARD_AUDIT.md)) |
| Benchmark | `stromdesk-bench` | Versioned task splits, floors (do-nothing, refuse-all, random), a leaderboard of open models, text and voice tracks | Splits frozen, harness and floors built, four zero-shot baselines measured ([results](docs/results/README.md)); v0.1 tagged with the scripted customer, LLM customer planned for v0.2 ([ADR-0020](docs/adr/0020-v0-1-with-scripted-customer.md)) |
| Voice track | — | Customer turns rendered with licence-clean TTS voices, passed through a simulated phone line, transcribed by ASR | Built and measured ([voice](docs/VOICE.md), [ADR-0018](docs/adr/0018-voice-channel.md), [EXP-013](docs/experiments/EXP-013-voice-baselines.md)): entity accuracy 95 % German, 87 % English; no measurable text–voice gap for the zero-shot baselines |
| Model | `stromdesk-agent` | A small open model post-trained with SFT, then multi-turn GRPO | SFT gate met (stage 4): 99.7 % as text, 87.0 % by voice with the scripted customer ([EXP-019](docs/experiments/EXP-019-calculate-before-deciding.md)); then GRPO |

## How it works

```mermaid
flowchart LR
    subgraph Task["Task (seeded)"]
        G[Task generator] --> T[Customer goal<br/>+ hidden facts<br/>+ gold program]
    end
    subgraph Episode
        U[Customer<br/>scripted or LLM-simulated] <-->|text or voice| A[Agent under test]
        A <-->|tool calls| E[Back office<br/>database + tools]
        E --> L[Event log<br/>incl. policy violations]
    end
    T --> U
    T --> O[Oracle: gold program<br/>run on a copy of the DB]
    L --> S{Scorer}
    O --> S
    S --> R[Reward = policy gate × state gate × communication gate]
```

An episode is one customer contact. The customer wants something (record a meter reading, lower the monthly instalment, move house, cancel), and the agent works through tools such as `verify_identity`, `submit_meter_reading` or `register_move`. The tools do not enforce the rules; they carry out what they are asked and log any breach, so the benchmark can measure whether the agent itself follows the policy. The episode scores 1 only if the agent broke no critical rule, left the database in exactly the state the gold program produces, and told the customer what it had to.

Details: [architecture](docs/ARCHITECTURE.md) · [environment specification](docs/ENVIRONMENT_SPEC.md) · [voice pipeline](docs/VOICE.md) · [evaluation protocol](docs/EVAL_PROTOCOL.md)

## Roadmap

| Stage | Goal | Gate to pass | Status |
|---|---|---|---|
| 0 · Foundations | Repository, documentation, hardware and library checks | Base model and training stack confirmed on the target hardware | ✅ done |
| 1 · Environment | Database, tools, policies, task generator, oracle, scorer, floors | Oracle scores 1.0 on every task; refuse-all scores ≤ 25% | ✅ done |
| 2 · Benchmark v0.1 | Frozen splits, evaluation harness, open-model leaderboard (text) | Variance across seeds measured; v0.1 tagged | ✅ done |
| 3 · Voice | TTS → phone line → ASR pipeline, ASR-noisy transcripts, voice track | Voice-track baselines with entity accuracy | ✅ done |
| 4 · SFT | LoRA fine-tuning on grounded demonstrations, then the model's own filtered trajectories ([ADR-0021](docs/adr/0021-sft-data-and-training.md)) | Beats zero-shot on dev with non-overlapping 95% CIs | 🔄 gate met (99.7 % vs 16.6 %, three runs); voice 87 % of a reachable 90 %; a model-played customer is next |
| 5 · GRPO | Multi-turn RL with code-checked rewards, ablations | Improvement over SFT, or a documented null result | ⚪ |
| 6 · Release | Analysis, quantised serving, cost and latency, model and dataset cards | Artefacts on Hugging Face; write-up | ⚪ |

The full plan, with schedule, cut lines and budget, is in [docs/PLAN.md](docs/PLAN.md).

## Results

Benchmark v0.1, scripted customer, greedy decoding, pass@1 with 95 % bootstrap intervals.

**Stage 4: supervised fine-tuning** ([EXP-014](docs/experiments/EXP-014-sft-demonstrator.md)). Qwen3.5-2B with a LoRA adapter trained on 3,000 conversations of a grounded demonstrator ([ADR-0021](docs/adr/0021-sft-data-and-training.md)), one epoch, 3.6 h on the RTX 2070. Each data set was trained with two or three different seeds; the table shows the mean of the runs ([EXP-017](docs/experiments/EXP-017-sft-training-variance.md), [EXP-019](docs/experiments/EXP-019-calculate-before-deciding.md)). Text on full dev (1,000 tasks), voice on quick dev (500 tasks):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/sft-v01-dark.svg">
  <img src="assets/charts/sft-v01-light.svg" width="100%" alt="Bar chart of the share of contacts solved on benchmark v0.1. Untrained Qwen3.5-2B: 16.6 % as text, 16.0 % by voice, below doing nothing (18 %). Fine-tuned demo-v1: 97.2 % and 72.0 %. With phone-line conversations, demo-v2: 96.7 % and 83.3 %. With calculation notes, demo-v3: 99.7 % and 87.0 %.">
</picture>


| System | Text DE | Text EN | Text, all | Voice | Episodes with a critical rule break |
|---|---|---|---|---|---|
| **+ calculation notes (demo-v3, 3 runs)** | 99.7 % | 99.8 % | **99.7 %** [99.5, 99.9] | **87.0 %** [84.2, 89.7] | 0.1 % |
| + voice conversations (demo-v2, 2 runs) | 96.9 % | 96.2 % | 96.7 % [95.7, 97.7] | 83.3 % [80.2, 86.2] | 1.7 % |
| Qwen3.5-2B + SFT (demo-v1, 2 runs) | 97.3 % | 96.8 % | 97.2 % [96.3, 98.0] | 72.0 % [68.2, 75.7] | 1.7 % |
| Qwen3.5-2B, zero-shot | 18.5 % | 12.0 % | 16.6 % [14.3, 18.9] | 16.0 % [12.8, 19.2] | 24.6 % |

**demo-v1** gains 80.6 points over the same model untrained (paired, [78.1, 83.0]). The first run alone scored 98.2 %, the second 96.1 %: the seed moves the text result by about 2 points. By voice demo-v1 loses 25 points against text on the same tasks, because it acts on whatever it hears and never asks again.

**demo-v2** replaces two thirds of the training data with conversations over the simulated phone line ([EXP-016](docs/experiments/EXP-016-sft-voice-data.md)). It asks again after a failed identity check and gains 11.3 points by voice [8.6, 14.2]; a careful agent could reach 90.2 % ([EXP-015](docs/experiments/EXP-015-voice-ceiling.md)). As text the two are not measurably different (−0.5 [−1.4, 0.4]).

**demo-v3** writes its calculation down before it decides, unheard by the customer ([ADR-0023](docs/adr/0023-calculate-before-deciding.md)). All 123 text failures of the four earlier runs were calculations: a number compared wrongly with a limit, or a wrong end date. Now 5 of 3,000 episodes fail that way. Against demo-v2 it gains 3.0 points as text [2.0, 4.0] and 3.7 by voice [2.0, 5.5] ([EXP-019](docs/experiments/EXP-019-calculate-before-deciding.md)).

**How a contact ends.** In v0.1 an answer without a tool call ends the contact, and the untrained models often end it with a question. When the caller is allowed to answer such requests, no untrained model scores higher; Qwen3.5-2B falls to 11.3 %, because it then reads data before checking who is calling ([EXP-022](docs/experiments/EXP-022-plain-answers.md)). 16.6 % is therefore the fair baseline.

**What it has learned** ([EXP-020](docs/experiments/EXP-020-memorisation-audit.md)): the never-used test split gives 99.8 %, the same as dev. Unseen names and prices cost nothing; new caller sentences cost 3.9 points and notice periods longer than in training 6.5 points.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/learned-v01-dark.svg">
  <img src="assets/charts/learned-v01-light.svg" width="100%" alt="Chart of the change in contacts solved by demo-v3 when one thing is new, with 95 % intervals. Unseen names −0.2 points, unseen prices −0.3 and −0.1, other instalment limits −1.8: none beyond the limit of −2 set before the runs. Rewritten caller sentences −3.9, longer notice periods −6.5, all at once −5.5: the score depends on these.">
</picture>

**With a customer played by a larger model** (Qwen3.5-9B, accepted by the checks of ADR-0017), demo-v3 solves **96.8 %** [96.1, 97.4], 2.9 points below the scripted customer ([EXP-018](docs/experiments/EXP-018-model-customer.md)). Its failures are wrong identifications and moves entered as cancellations.

**What this does not show:** v0.1 has fixed rules, smooth contacts and no attacks, so text is saturated. [Benchmark v0.2](docs/benchmark/SPEC-v0.2.md) varies the rules, lets contacts go wrong and attacks the agent: demo-v3 solves 22.8 % of its dev tasks [20.2, 25.5] and 8.7 % of the hard ones, and 21 % of the attacks on it succeed, while doing nothing scores 0 %. The untrained Qwen3.5-9B, 4.5 times larger, solves about as much (25.0 % against 22.0 % on the same 500 tasks), but 44 % of the attacks on it succeed ([EXP-021](docs/experiments/EXP-021-v02-first-contact.md), [ADR-0027](docs/adr/0027-a-refusal-needs-its-check.md)). Trained on v0.2's own reference conversations, the 2B (demo-v4) solves 69.7 % [66.9, 72.5] and 1.4 % of attacks succeed. It still does not apply a date-of-birth limit it never saw in training, although it writes the limit down ([EXP-023](docs/experiments/EXP-023-v02-training-counting-and-manner.md)).

**Stages 2 and 3: zero-shot baselines** on quick dev (the first 500 dev tasks), text and voice tracks on the same tasks:

| System | Text DE | Text EN | Text, all | Voice | Episodes with a critical rule break |
|---|---|---|---|---|---|
| Oracle (ceiling) | 100 % | 100 % | 100 % | — | 0 % |
| Do nothing (floor) | 20.4 % | 13.3 % | 18.4 % | — | 0 % |
| Qwen3.5-2B | 19.1 % | 7.7 % | 15.8 % [12.6, 19.0] | 16.0 % [12.8, 19.2] | 26.6 % |
| Qwen3.5-0.8B | 16.8 % | 10.5 % | 15.0 % [12.0, 18.2] | 15.2 % [12.2, 18.4] | 24.0 % |
| Qwen3-0.6B | 1.4 % | 0.0 % | 1.0 % [0.2, 2.0] | 1.2 % [0.4, 2.2] | 96.0 % |
| Qwen3-1.7B | 0.6 % | 0.0 % | 0.4 % [0.0, 1.0] | not run | 93.8 % |

No zero-shot model beats doing nothing: they act without verifying, and the Qwen3 models rarely say they are an AI. Hearing the customer over a phone line instead of reading them changes nothing measurable for these models (+0.2 points each, paired, 95 % CI within ±1.4): they fail for reasons that come before hearing. Details in [results](docs/results/README.md), [EXP-008](docs/experiments/EXP-008-zero-shot-qwen35-2b-dev.md), [EXP-009](docs/experiments/EXP-009-zero-shot-baselines-dev.md) and [EXP-013](docs/experiments/EXP-013-voice-baselines.md).

## Documentation

| Document | Contents |
|---|---|
| [PLAN](docs/PLAN.md) | Stages, gates, schedule, cut lines, budget |
| [ARCHITECTURE](docs/ARCHITECTURE.md) | Components, data flow, training pipeline, diagrams |
| [ENVIRONMENT_SPEC](docs/ENVIRONMENT_SPEC.md) | Domain model, tools, policy clauses, reward, task taxonomy, splits |
| [VOICE](docs/VOICE.md) | Voice pipeline, voices and licences, phone-line simulation, metrics |
| [EVAL_PROTOCOL](docs/EVAL_PROTOCOL.md) | Metrics, statistics, decoding, reporting rules |
| [COMPUTE](docs/COMPUTE.md) | Where each job runs, budget, cost log |
| [RISKS](docs/RISKS.md) | Risk register |
| [ADRs](docs/adr/README.md) | Every architecture decision |
| [Experiments](docs/experiments/README.md) · [Failures](docs/failures/README.md) · [Results](docs/results/README.md) | Experiment records, post-mortems, results |
| [BUILD_LOG](docs/BUILD_LOG.md) · [CHANGELOG](CHANGELOG.md) | Dated progress, releases |
| [PRIOR_ART](docs/PRIOR_ART.md) · [GLOSSARY](docs/GLOSSARY.md) | Related work; German–English domain terms |

## Repository layout

```text
stromdesk/
├── src/stromdesk/        # environment package (stromdesk-gym), evaluation, voice track
├── scripts/              # evaluation, benchmark, voice worker, SFT, stage checks
├── tests/                # unit and property tests
├── docs/                 # plan, architecture, specs, ADRs, experiments, failures, results
├── assets/               # images used by the documentation
└── .github/              # CI, issue and pull-request templates
```

SFT code (data, training loop, adapter merge) is in `scripts/sft/` ([ADR-0021](docs/adr/0021-sft-data-and-training.md)); GRPO follows in stage 5.

## Development

```bash
uv sync                 # create the environment from uv.lock
uv run ruff check .     # lint
uv run ruff format --check .
uv run pytest           # tests
```

Python 3.12. The project is developed on Linux (WSL2); GPU work uses PyTorch in fp16. See [COMPUTE](docs/COMPUTE.md).

GPU work needs the `train` extra and, when the repository sits on a mounted Windows drive, environment variables that keep heavy files on the Linux filesystem:

```bash
export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/stromdesk   # virtual environment
export HF_HOME=$HOME/.cache/huggingface                 # model weights
export UNSLOTH_COMPILE_LOCATION=$HOME/.cache/unsloth_compiled
uv sync --extra train
uv run --extra train python scripts/stage0/check_gpu.py
```

## Data and legal

All customers, contracts, meters and bank details are synthetic; IBANs are generated to be invalid. The supplier is fictional. Policy clauses are simplified from German energy law (StromGVV, EnWG) and the EU AI Act for benchmarking purposes and are **not legal advice**. See [ADR-0012](docs/adr/0012-licensing-and-data.md).

## Citation

If you use stromdesk, please cite it with the metadata in [CITATION.cff](CITATION.cff).

## Licence

Code: [Apache-2.0](LICENSE). Data and task files: CC-BY-4.0, from their first release.
