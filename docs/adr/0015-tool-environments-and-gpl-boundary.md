# ADR-0015: Separate tool environments for vLLM and voice; Piper only as a subprocess

- **Status:** Accepted
- **Date:** 2026-12-14
- **Related:** ADR-0005, ADR-0012, ADR-0014

## Context

Two stage 0 findings do not fit the single `uv.lock` environment of ADR-0014:

1. **vLLM pins torch exactly.** vLLM 0.35.0 requires `torch==2.14.0`; the training stack (Unsloth) resolved `torch 2.14.1`. One environment cannot hold both without downgrading the training stack.
2. **Piper is now GPL-3.0.** `piper-tts` 1.9.1 (the maintained OHF-Voice fork) is licensed GPL-3.0-or-later. Its phonemizer, espeak-ng, is GPL-3.0 as well. The Piper *voices* we use have their own licences (CC0, public domain, CC-BY-4.0). This repository is Apache-2.0 (ADR-0012). Importing a GPL library into our Python code would make the licence of the combined work unclear.
3. **CTranslate2 needs CUDA 12.** faster-whisper runs on CTranslate2 4.9, which is built against CUDA 12 and cuDNN 9; the training stack uses CUDA 13. The voice environment therefore carries its own CUDA 12 cuBLAS and cuDNN wheels, put on `LD_LIBRARY_PATH` only for voice scripts.

## Options considered

| Option | Pros | Cons |
|---|---|---|
| One environment; pin torch to vLLM's version | One lockfile | Unsloth and vLLM move at different speeds; every vLLM upgrade forces a training-stack change |
| **Separate tool environments** | Each tool keeps the torch build it was tested with | Two extra environments, installed by documented commands rather than `uv.lock` |
| Import Piper as a library | Simplest code | GPL code linked into Apache-2.0 code |
| **Run Piper as a separate program (CLI)** | Communicates over files and pipes only, the usual arm's-length boundary; Apache-2.0 code stays clean | Process start cost per call; batch synthesis needed later |
| Different TTS engine | No GPL | Loses the CC0 German voices the voice plan is built on (VOICE.md) |

## Decision

- **vLLM** runs in its own environment (`~/.venvs/vllm`), pinned to an exact vLLM version. The training environment is unchanged.
- **Voice tools** (faster-whisper, Piper) run in their own environment (`~/.venvs/voice`).
- **Piper is never imported** by code in this repository. It is invoked as `python -m piper` in a subprocess. No Piper or espeak-ng code is vendored or redistributed.
- Install commands and exact versions are recorded in each script's docstring and in the experiment records. When stage 3 makes voice part of the package, the voice environment gets its own lockfile.

## Consequences

- Reproducing a rollout or voice experiment needs the extra environment, documented next to the script.
- Generated audio is not redistributed by default (ADR-0012). If it ever is, the voice licence (not the engine licence) applies to it, and the licence audit at the stage 6 gate checks this.
- If an Apache/MIT TTS engine with comparable German voices appears, this decision can be revisited.

## Confirmation

The stage 0 voice check (EXP-005) runs Piper only through the CLI; a repository search for `import piper` stays empty (checked at each stage gate).
