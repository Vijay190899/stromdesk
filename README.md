<p align="center">
  <img src="assets/banner.svg" alt="stromdesk: training small LLM agents with reinforcement learning to serve the customers of a German energy supplier, in German and English, by text and by voice" width="100%">
</p>

<p align="center">
  <a href="https://github.com/Vijay190899/stromdesk/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Vijay190899/stromdesk/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-2E7D5B"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776AB">
  <img alt="Status: building in public" src="https://img.shields.io/badge/status-building%20in%20public-F08A34">
  <img alt="Stage 0 of 6" src="https://img.shields.io/badge/stage-0%20of%206%20·%20foundations-173A5C">
  <img alt="Languages: German, English" src="https://img.shields.io/badge/languages-DE%20·%20EN-555">
  <img alt="Modalities: text, voice" src="https://img.shields.io/badge/modalities-text%20·%20voice-555">
  <a href="https://github.com/Vijay190899/stromdesk/commits/main"><img alt="Last commit" src="https://img.shields.io/github/last-commit/Vijay190899/stromdesk"></a>
</p>

<p align="center">
  <b>English</b> · <a href="README.de.md">Deutsch</a>
</p>

**stromdesk** is an open reinforcement-learning environment, a benchmark, and a small trained model for one job: serving the customers of a fictional German electricity supplier, by chat or by phone, in German or English, while following the rules a real supplier has to follow.

> [!NOTE]
> **Building in public.** This repository starts at the design stage. Nothing below is a result yet: every number will be added only when it has been measured, with the code version, model revision, hardware and seed that produced it. The [build log](docs/BUILD_LOG.md) records progress, and every decision is an [ADR](docs/adr/README.md).

## Why

- **Small models, real rules.** Customer-service agents in regulated markets must verify identity before touching personal data, respect notice periods, disclose that they are an AI, and hand over to a person when they should. Large API models do this reasonably well. Small open models that a supplier could run on its own hardware mostly do not: Qwen3-1.7B completes 7.8% of τ-bench retail tasks. stromdesk measures how far post-training closes that gap.
- **No German energy-domain agent benchmark exists.** τ-bench and τ²-bench cover retail, airline and telecom; a German localisation of them exists, and Ticket-Bench covers ticket purchases in six languages. None covers an energy supplier, native German policy text grounded in German energy law, or spoken customer calls.
- **Rewards a program can check.** Every episode is scored by code against the final database state and a list of policy clauses. There is no LLM judge in the reward, so training cannot learn to please a judge.
- **One open question.** Recent work reports both large gains from multi-turn RL for small tool-use agents and almost none over a strong supervised baseline. stromdesk tests which holds for a German and English customer-service domain, and reports the answer either way.

## What it will contain

| Part | Name | What it is | Status |
|---|---|---|---|
| Environment | `stromdesk-gym` | Simulated supplier back office: customers, contracts, meters, readings, instalments; tools; numbered policy clauses; seeded task generator; oracle solver; scorer | Specified ([spec](docs/ENVIRONMENT_SPEC.md)) |
| Benchmark | `stromdesk-bench` | Versioned task splits, floors (do-nothing, refuse-all, random), a leaderboard of open models, text and voice tracks | Planned |
| Voice track | — | Customer turns rendered with licence-clean TTS voices, passed through a simulated phone line, transcribed by ASR | Specified ([voice](docs/VOICE.md)) |
| Model | `stromdesk-agent` | A small open model post-trained with SFT, then multi-turn GRPO | Planned |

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
| 0 · Foundations | Repository, documentation, hardware and library checks | Base model and training stack confirmed on the target hardware | 🟡 in progress |
| 1 · Environment | Database, tools, policies, task generator, oracle, scorer, floors | Oracle scores 1.0 on every task; refuse-all scores ≤ 25% | ⚪ |
| 2 · Benchmark v0.1 | Frozen splits, evaluation harness, open-model leaderboard (text) | Variance across seeds measured; v0.1 tagged | ⚪ |
| 3 · Voice | TTS → phone line → ASR pipeline, ASR-noisy transcripts, voice track | Voice-track baselines with entity accuracy | ⚪ |
| 4 · SFT | Supervised fine-tuning on oracle and filtered teacher trajectories | Beats zero-shot on dev with non-overlapping 95% CIs | ⚪ |
| 5 · GRPO | Multi-turn RL with code-checked rewards, ablations | Improvement over SFT, or a documented null result | ⚪ |
| 6 · Release | Analysis, quantised serving, cost and latency, model and dataset cards | Artefacts on Hugging Face; write-up | ⚪ |

The full plan, with schedule, cut lines and budget, is in [docs/PLAN.md](docs/PLAN.md).

## Results

No results yet. This table will be filled from committed result files only.

| Model | Text DE | Text EN | Voice DE | Voice EN | Policy violations |
|---|---|---|---|---|---|
| *floors and baselines* | — | — | — | — | — |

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
├── src/stromdesk/        # environment package (stromdesk-gym)
├── tests/                # unit and property tests
├── docs/                 # plan, architecture, specs, ADRs, experiments, failures, results
├── assets/               # images used by the documentation
└── .github/              # CI, issue and pull-request templates
```

Training, evaluation and voice code will be added in their stages, each with its own ADRs.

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
