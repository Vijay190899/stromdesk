# ADR-0014: Development environment: WSL2, uv, pinned lockfile

- **Status:** Accepted
- **Date:** 2026-12-13

## Context

The training libraries (vLLM, Unsloth, bitsandbytes, faster-whisper) are built for Linux. The workstation runs Windows. Results must be reproducible on rented Linux machines.

## Decision

- All Python, GPU and model work runs in WSL2 Ubuntu; Windows is used for editing and git only.
- Python 3.12, managed by uv; dependencies locked in `uv.lock`; heavy dependencies grouped as optional extras added in their stages.
- The virtual environment, caches, model weights and checkpoints live on the WSL2 filesystem, not on the Windows-mounted repository path.
- CI runs lint and tests on Ubuntu with the same lockfile, CPU only.

## Consequences

- Same commands on the workstation, CI and rented machines.
- `UV_PROJECT_ENVIRONMENT` points to a WSL2 path when the repository sits on a Windows drive.

## Confirmation

CI green on every push; rented runs install from `uv.lock` without changes.
