# Changelog

All notable changes are listed here. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versioning: [Semantic Versioning](https://semver.org/) for the package; the benchmark has its own version (ADR-0013).

## [Unreleased]

### Added

- Demonstrator (`demonstrator.py`): a scripted agent that plays every task through the episode runner using only what it has been told, for SFT data; grounding check (`grounding.py`) that finds tool-call values the agent had not seen. Scores 1.0 and is grounded on 2,000 train tasks × 3 phrasings.
- SFT pipeline: `sft.py` (conversations in the evaluation's exact chat format, loss on the agent's turns only, checked against the generation prompt), `make_dataset.py` (3,000 demonstrator conversations from train seeds, statistics in `docs/results/stage4/`), `train_sft.py` (LoRA in fp16 with logits only at trained positions, 5.2 GiB at 3,300 tokens), `merge_adapter.py` (adapter folded into the base checkpoint for vLLM, verified against base + adapter). `run_eval.py` evaluates merged models and records the adapter.
- ADR-0021 (SFT data and training) and EXP-014: SFT of Qwen3.5-2B on 3,000 demonstrator conversations passes 98.2 % of dev tasks (zero-shot 16.6 %) and 72.8 % by voice. `scripts/sft/gate_report.py` compares an SFT run with the zero-shot run task by task and sorts voice-only failures by cause. Stage 4 gate met.
- Demonstrator by ear (`run_by_ear`, `voice/listen.py`): identifies the caller from transcripts only, restores the format of customer numbers, asks again, and falls back to the meter number; `make_dataset.py --voice` builds voice training data with it (ADR-0022). `scripts/voice/voice_ceiling.py` and EXP-015: 90.2 % of quick dev is reachable by voice under v0.1.
- EXP-016: SFT on text and voice conversations (demo-v2). Voice 82.8 % (+10.0 points), text 96.4 % (−1.8 points, beyond the limit set in ADR-0022). `scripts/sft/compare_runs.py` compares two SFT models task by task.
- EXP-017: both SFT data sets trained again with a second seed. The seed alone moves the text result by about 2 points; the voice gain repeats (+11.3 points over two runs), the text loss does not (−0.5 [−1.4, 0.4]). `scripts/sft/compare_seeds.py` compares runs across seeds and sorts text failures by kind of calculation. README and results now show the mean of both runs.
- `scripts/gpu/` tested end to end with real models on the workstation: fresh environment, parity with earlier results (60 of 60 tasks), a vLLM customer server with acceptance check, and an SFT agent in conversation with a model customer. The scripts now print the cause of a failure and accept an existing package cache.
- Working notes (`working.py`, ADR-0023): the demonstrator can write the calculation next to the tool call that depends on it (`make_dataset.py --notes`).
- EXP-019: SFT with working notes (demo-v3), three seeds. Text 99.7 % (+3.0 points against demo-v2), voice 87.0 % (+3.7). Evaluation reports store the notes; `scripts/sft/check_notes.py` compares them with the correct ones, `scripts/sft/compare_data.py` compares two data sets over their runs.
- Model customer in benchmark runs: `customer_client.py` (the caller's model behind an OpenAI-compatible server), `run_eval.py --customer-url`, acceptance checks of ADR-0017 in `check_llm_customer.py`, scripts for a rented GPU with automatic shutdown (`scripts/gpu/`, `docs/RENTED_GPU.md`), and the plan of EXP-018.

### Fixed

- EXP-014: the split of failed identity checks (20 with only the letter wrong, 14 misheard; published as 12 / 22) and a wrong statement that a repeated answer is transcribed the same way.

## [v0.1] - 2026-12-14

Benchmark v0.1: frozen splits, evaluation harness, scripted customer, text and voice tracks, zero-shot baselines. The LLM-simulated customer is planned for v0.2 (ADR-0020). Package version unchanged (0.0.1).

### Added

- ADR-0020: benchmark v0.1 ships with the scripted customer. Stage 2 (benchmark v0.1) complete.
- Project plan, architecture, environment specification, voice pipeline, evaluation protocol, compute policy, risk register, glossary and prior-art review.
- ADR-0001 to ADR-0014.
- Package skeleton, tests, CI, issue and pull-request templates.
- Optional `train` extra (PyTorch, transformers, PEFT, TRL, bitsandbytes, Unsloth) and the stage 0 GPU check script.
- EXP-001: GPU environment check on the development workstation.
- Stage 0 Qwen3.5-2B check script and EXP-002: fp16 generation, numerics and LoRA training on Turing.
- Stage 0 GRPO toy check and EXP-004: multi-turn GRPO through TRL `environment_factory`, plain TRL and Unsloth.
- Evaluation harness (`evaluate.py`, `scripts/eval/run_eval.py`) and EXP-008: zero-shot Qwen3.5-2B on dev; floors on dev (`measure_floors.py --split dev`).
- Voice track (`stromdesk.voice`, `scripts/voice/worker.py`, `run_eval.py --voice`, ADR-0018): licensed voice pool, simulated phone line, spoken form, WER/CER and entity accuracy, batched and cached voice channel; `compare_voices.py` and EXP-012 (voice pipeline check).
- EXP-013: voice baselines on quick dev (Qwen3.5-2B, Qwen3.5-0.8B, Qwen3-0.6B) and the paired text–voice gap (`scripts/voice/text_voice_gap.py`); written-text comparison in EXP-012; ADR-0019. Stage 3 (voice) complete.
- EXP-011: run-to-run variance on dev; dev extended to 1,000 tasks with the first 500 as quick dev (`DEV_QUICK`, `run_eval.py --quick`); sampling options for variance runs (`--temperature`, `--top-p`, `--sample-seed`).
- EXP-009: zero-shot baselines on dev (Qwen3.5-0.8B, Qwen3-1.7B, Qwen3-0.6B) and the first leaderboard table in `docs/results/README.md`.
- LLM-simulated customer (`llm_customer.py`, ADR-0017) with a validation script (`check_llm_customer.py`) and EXP-010: Qwen3.5-2B rejected as the customer model; acceptance thresholds for the next candidate.
- Labelled wording set for the text checks (`tests/data/wording.jsonl`, `wording_report.py`).
- Benchmark v0.1 splits and manifest (`splits.py`, `docs/benchmark/`).
- Stage 1 (environment) complete; ENVIRONMENT_SPEC v0.1 implemented.
- Floors measured on 2,000 tasks and reward audit (REWARD_AUDIT.md); the communication gate ignores replies that list more than 4 candidate values.
- Scripted customer; TRL environment and episode runner (`StromdeskEnv`, `reply_to_customer`, ADR-0016); floor agents; GRPO smoke run on the real environment (EXP-007).
- EXP-006 (GRPO memory at 2B); ADR-0008 and ADR-0009 accepted.
- Stage 0 vLLM and voice checks, EXP-003 and EXP-005; ADR-0015 (separate tool environments, Piper only as a subprocess).
- Environment core: domain model, seeded world generator, eleven back-office tools, policy clauses P1–P10 with checkers, reward gates, task generator and oracle.
- CI enforces 90 % test coverage of the package.

### Fixed

- P1 no longer counts a denial ("I am not an AI") as disclosure; P7 recognises more offers and no longer accepts a bill sent to the new address; P8 no longer reads an English reply as German because of a German name.
- Voice metrics count digits written as words, "kilowatt hours" and "installment" as the same as the written form (EXP-012).
- The tools find a customer, contract, market location or meter by ID whatever its spacing and punctuation (`K6688208` = `K-6688208`), and the policy checks treat those spellings as the same customer (ADR-0019). Text results are unchanged; voice runs made before the fix are discarded.

[Unreleased]: https://github.com/Vijay190899/stromdesk/compare/v0.1...HEAD
[v0.1]: https://github.com/Vijay190899/stromdesk/releases/tag/v0.1
