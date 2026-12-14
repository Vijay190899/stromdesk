# Results

Machine-readable result files (`*.json`) written by the evaluation harness, and the figures made from them. Each file carries the provenance fields listed in the [evaluation protocol](../EVAL_PROTOCOL.md#reporting).

## Summary

pass@1 on quick dev (the first 500 dev tasks, EXP-011), zero-shot, scripted customer. On full dev (1,000 tasks) doing nothing scores 17.9 % ([floors-dev.json](stage2/floors-dev.json)). Overall pass@1 with 95 % bootstrap intervals and the paired comparison with doing nothing are in [EXP-008](../experiments/EXP-008-zero-shot-qwen35-2b-dev.md) and [EXP-009](../experiments/EXP-009-zero-shot-baselines-dev.md). No voice baselines yet; the voice pipeline check is in [stage3/](stage3/) ([EXP-012](../experiments/EXP-012-voice-pipeline-check.md)).

| Model | Benchmark version | Split | Text all | Text DE | Text EN | Voice DE | Voice EN | Critical violations | File |
|---|---|---|---|---|---|---|---|---|---|
| oracle (ceiling) | 0.1 | quick dev | 100 % | 100 % | 100 % | — | — | 0 % | [floors-dev-quick500.json](stage2/floors-dev-quick500.json) |
| do nothing (floor) | 0.1 | quick dev | 18.4 % | 20.4 % | 13.3 % | — | — | 0 % | [floors-dev-quick500.json](stage2/floors-dev-quick500.json) |
| Qwen3.5-2B | 0.1 | quick dev | 15.8 % | 19.1 % | 7.7 % | — | — | 26.6 % | [dev-qwen3.5-2b.json](stage2/dev-qwen3.5-2b.json) |
| Qwen3.5-0.8B | 0.1 | quick dev | 15.0 % | 16.8 % | 10.5 % | — | — | 24.0 % | [dev-qwen3.5-0.8b.json](stage2/dev-qwen3.5-0.8b.json) |
| Qwen3-0.6B | 0.1 | quick dev | 1.0 % | 1.4 % | 0.0 % | — | — | 96.0 % | [dev-qwen3-0.6b.json](stage2/dev-qwen3-0.6b.json) |
| Qwen3-1.7B | 0.1 | quick dev | 0.4 % | 0.6 % | 0.0 % | — | — | 93.8 % | [dev-qwen3-1.7b.json](stage2/dev-qwen3-1.7b.json) |
