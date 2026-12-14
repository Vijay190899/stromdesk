# Evaluation protocol

Status: **v0.1, 2026-12-13.** Fixed before any model is evaluated. Changes are versioned and recorded in the build log.

## Metrics

| Metric | Definition | Reported for |
|---|---|---|
| **pass^1** (headline) | Mean reward over tasks, one greedy run per task | every model, split, language, modality |
| **pass^k** | Probability that all k sampled runs of a task succeed, estimated as C(c,k)/C(n,k) over n = 4 runs | final models |
| Critical-violation rate | Share of episodes with at least one critical violation | overall and per clause |
| Gate breakdown | Share failing each gate (policy, state, communication) | every evaluation |
| Entity accuracy | See [VOICE](VOICE.md) | voice track |
| Efficiency (diagnostic) | Tool calls and turns per successful episode | every evaluation |

## Statistics

- 95% confidence intervals by bootstrap over tasks (10,000 resamples).
- Model comparisons on the same tasks use the paired bootstrap of the difference.
- Seed-to-seed variance of training runs: at least 3 seeds for any configuration whose result is claimed.
- Dev has 1,000 tasks, chosen from the measured variance so that a 5-point paired difference is detectable (EXP-011). The first 500 (quick dev) serve development loops and early stopping; a claimed difference between models uses full dev.
- Greedy reruns agree in score but not bit for bit: vLLM batches differ between runs and fp16 rounding depends on the batch (EXP-011).

## Decoding

- pass^1: temperature 0 (greedy), fixed max tokens per turn and turn cap.
- pass^k: temperature 0.7, top-p 0.95.
- Thinking or reasoning modes are off unless a run states otherwise.
- The same inference engine and settings are used for every model in one comparison.

## Customer simulation

- Training and quick checks: scripted customer (deterministic).
- Benchmark numbers: pinned LLM-simulated customer (model and revision recorded), 3 seeds, results averaged. The scripted-customer number is reported alongside.
- Until a customer model passes the acceptance check in [ADR-0017](adr/0017-llm-simulated-customer.md#validation), benchmark v0.1 numbers use the scripted customer only, and every result file says so (`customer_simulator`). Qwen3.5-2B did not pass ([EXP-010](experiments/EXP-010-llm-customer-validation.md)).

## Splits and hygiene

- The test split is evaluated once per final model. Model selection and early stopping use dev only.
- The test split is kept private; the benchmark publishes train and dev.
- No task, template or seed from test is used in training data, prompts or examples.

## Reporting

Every result file (`docs/results/*.json`) records:

`git_sha`, `package_version`, `benchmark_version`, `model`, `model_revision`, `adapter` (if any), `decoding`, `customer_simulator`, `split`, `language`, `modality`, `n_tasks`, `seeds`, `hardware`, `date`, `cost_eur`, and the metrics with their intervals.

A number appears in the README or the write-up only if it links to such a file.
