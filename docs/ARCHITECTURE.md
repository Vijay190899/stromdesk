# Architecture

Status: **v0.1, 2026-12-13 (design).** Components marked *planned* do not exist in code yet.

## Context

```mermaid
flowchart TB
    subgraph Users["Who uses stromdesk"]
        R[Researchers / engineers<br/>evaluating an agent]
        TR[Training pipelines<br/>SFT, GRPO]
    end
    subgraph SD["stromdesk"]
        GYM[stromdesk-gym<br/>environment package]
        BENCH[stromdesk-bench<br/>splits, harness, leaderboard]
        VOICE[Voice pipeline<br/>TTS → phone line → ASR]
    end
    subgraph Ext["External"]
        HF[(Hugging Face Hub<br/>models, datasets)]
        LLM[Model under test<br/>local or API]
        SIM[LLM-simulated customer<br/>evaluation only]
    end
    R --> BENCH --> GYM
    TR --> GYM
    BENCH --> VOICE --> GYM
    GYM <--> LLM
    BENCH --> SIM
    BENCH --> HF
```

## Components

| Component | Responsibility | Notes |
|---|---|---|
| **Domain model** | Customers, contracts, meter points, meter readings, instalments, bank details, cases | Plain dataclasses; the whole state serialises to canonical JSON for hashing |
| **Seed-data generator** | Builds a back-office database from a seed | Synthetic names, addresses, 11-digit market-location IDs, meter numbers, invalid IBANs |
| **Tools** | Functions the agent calls (`find_customer`, `verify_identity`, `submit_meter_reading`, …) | JSON-schema signatures; English names, bilingual descriptions (ADR-0011); never enforce policy (ADR-0007) |
| **Policy engine** | Checks numbered clauses against the event log | Runs after each tool call and at episode end; records violations with clause ID and severity |
| **Task generator** | Produces tasks from intent × complication × language × modality, from a seed | Each task carries the customer goal, hidden facts, and a gold program |
| **Oracle** | Runs the gold program on a copy of the database | Defines the target state; must score 1.0 on every task |
| **Scorer** | Computes the reward from the event log, the final state and the oracle state | Gates, not weighted sums (ADR-0006) |
| **Customer simulators** | Scripted customer for training; pinned LLM customer for evaluation | Scripted customer answers only from the task's hidden facts |
| **Voice pipeline** *(planned, stage 3)* | Renders customer turns to audio, degrades them like a phone line, transcribes them | Cascade (ADR-0005) |
| **Evaluation harness** *(planned, stage 2)* | Runs agents over splits, aggregates metrics with confidence intervals | Writes result files with provenance |
| **Training** *(planned, stages 4–5)* | SFT and GRPO on the environment | TRL / Unsloth, fp16 (ADR-0009) |

## Episode lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant H as Harness
    participant C as Customer (scripted / LLM)
    participant A as Agent
    participant T as Tools + DB
    participant P as Policy engine
    participant S as Scorer
    H->>T: reset(task.seed) — fresh DB copy, fixed "today"
    H->>C: task goal + hidden facts
    C->>A: first message (DE or EN; text or ASR transcript)
    loop until the agent ends the episode or the turn cap
        A->>T: tool call (JSON)
        T->>P: event (call, arguments, state change)
        P-->>T: violations recorded, call not blocked
        T-->>A: tool result
        A->>C: reply
        C->>A: next message
    end
    H->>S: event log + final DB + oracle DB + transcript
    S-->>H: reward, gate results, per-clause violations
```

## Reward

```mermaid
flowchart LR
    E[Event log] --> PG{Critical policy<br/>violation?}
    PG -->|yes| Z[reward 0]
    PG -->|no| SG{Final DB hash ==<br/>oracle DB hash?}
    SG -->|no| Z
    SG -->|yes| CG{Required facts<br/>communicated?<br/>right language?}
    CG -->|no| Z
    CG -->|yes| ONE[reward 1]
```

Non-critical breaches, partial progress and efficiency are logged as diagnostics. They are not added to the reward except as a small shaping term that may be used early in GRPO and is reported per run (ADR-0006).

## Training pipeline (planned)

```mermaid
flowchart LR
    TG[Task generator<br/>train split] --> OR[Oracle trajectories]
    TG --> TE[Teacher trajectories<br/>filtered by the scorer]
    OR --> DS[(SFT dataset<br/>clean + ASR-noisy)]
    TE --> DS
    DS --> SFT[LoRA SFT]
    SFT --> GRPO[Multi-turn GRPO<br/>reward from scorer]
    GRPO --> EV[Evaluation harness<br/>dev during training, test once]
    SFT --> EV
```

## Repository layout (target)

```text
src/stromdesk/
├── domain/        # dataclasses, canonical serialisation, hashing
├── data/          # seed-data generator, synthetic identities
├── tools/         # tool functions and their JSON schemas
├── policy/        # clause definitions (DE/EN text + checks)
├── tasks/         # task generator, gold programs, splits
├── scoring/       # scorer, gates, diagnostics
├── users/         # scripted and LLM-simulated customers
├── voice/         # TTS, phone-line simulation, ASR (stage 3)
└── env.py         # environment API (reset / step), TRL environment_factory adapter
```

## Cross-cutting rules

- **Determinism.** Same seed and same agent actions give the same state, the same events and the same score. "Today" is fixed per task.
- **Provenance.** Every result file records git SHA, package version, model and revision, decoding settings, hardware, seed and cost.
- **No real personal data.** Generated identities only; IBANs fail the checksum on purpose.
- **Precision.** All GPU work in fp16 on the development GPU; settings are explicit, never library defaults (ADR-0009).
