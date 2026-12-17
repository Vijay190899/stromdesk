# Results

Machine-readable result files (`*.json`) written by the evaluation harness, and the figures made from them. Each file carries the provenance fields listed in the [evaluation protocol](../EVAL_PROTOCOL.md#reporting).

## Summary

**Stage 4 (SFT).** Qwen3.5-2B + LoRA trained on 3,000 demonstrator conversations ([EXP-014](../experiments/EXP-014-sft-demonstrator.md)). Full dev, text: **98.2 %** [97.3, 99.0] against 16.6 % [14.3, 18.9] for the same model zero-shot, +81.6 points paired [79.2, 84.0] ([gate-demo-v1.json](stage4/gate-demo-v1.json)); critical violations 1.0 % against 24.6 %. Quick dev, voice: 72.8 % [69.0, 76.6], −25.2 points against text on the same tasks ([text-voice-gap-sft.json](stage4/text-voice-gap-sft.json)). Run files: [dev-sft-demo-v1.json](stage4/dev-sft-demo-v1.json), [dev1000-qwen3.5-2b.json](stage4/dev1000-qwen3.5-2b.json), [voice-dev-sft-demo-v1.json](stage4/voice-dev-sft-demo-v1.json); training [sft-train-demo-v1.json](stage4/sft-train-demo-v1.json); merge check [merge-demo-v1.json](stage4/merge-demo-v1.json).

**Stage 4, text and voice data.** The same recipe on 1,000 text and 2,000 voice conversations ([EXP-016](../experiments/EXP-016-sft-voice-data.md)). Quick dev, voice: **82.8 %** [79.4, 86.0], +10.0 points paired against demo-v1 [7.0, 13.2]. Full dev, text: 96.4 % [95.2, 97.5], −1.8 points [−2.9, −0.8], which misses the limit set before the run. Comparison [compare-demo-v2.json](stage4/compare-demo-v2.json); run files [dev-sft-demo-v2.json](stage4/dev-sft-demo-v2.json), [voice-dev-sft-demo-v2.json](stage4/voice-dev-sft-demo-v2.json); training [sft-train-demo-v2.json](stage4/sft-train-demo-v2.json); merge check [merge-demo-v2.json](stage4/merge-demo-v2.json); voice ceiling [voice-ceiling.json](stage4/voice-ceiling.json) ([EXP-015](../experiments/EXP-015-voice-ceiling.md)).

**Stage 4, two runs per data set.** Both trainings repeated with another seed ([EXP-017](../experiments/EXP-017-sft-training-variance.md)). Mean of both runs, text: demo-v1 97.2 % [96.3, 98.0] (98.2 and 96.1 %), demo-v2 96.7 % [95.7, 97.7] (96.4 and 97.0 %), difference −0.5 [−1.4, 0.4]. Voice: demo-v1 72.0 % (72.8 and 71.2 %), demo-v2 **83.3 %** (82.8 and 83.8 %), difference +11.3 [8.6, 14.2]. **These means replace the single-run numbers above.** Comparison [training-variance.json](stage4/training-variance.json).

**Stage 4, calculation notes.** The tasks of demo-v2 with the calculation written before the decision, trained with three seeds ([EXP-019](../experiments/EXP-019-calculate-before-deciding.md)). Full dev, text: **99.7 %** [99.5, 99.9] (99.9, 99.4 and 99.8 %), +3.0 points against demo-v2 [2.0, 4.0]. Quick dev, voice: **87.0 %** [84.2, 89.7] (87.2, 87.0 and 86.8 %), +3.7 [2.0, 5.5]. Comparison [compare-demo-v3.json](stage4/compare-demo-v3.json), notes [notes-demo-v3.json](stage4/notes-demo-v3.json).

**Stages 2 and 3 (zero-shot).**

pass@1 on quick dev (the first 500 dev tasks, EXP-011), zero-shot, scripted customer. On full dev (1,000 tasks) doing nothing scores 17.9 % ([floors-dev.json](stage2/floors-dev.json)). Overall pass@1 with 95 % bootstrap intervals and the paired comparison with doing nothing are in [EXP-008](../experiments/EXP-008-zero-shot-qwen35-2b-dev.md) and [EXP-009](../experiments/EXP-009-zero-shot-baselines-dev.md). Voice: the same 500 tasks heard over a simulated phone line ([EXP-013](../experiments/EXP-013-voice-baselines.md), paired text–voice comparison in [text-voice-gap.json](stage3/text-voice-gap.json)); the voice pipeline check is [EXP-012](../experiments/EXP-012-voice-pipeline-check.md). Critical violations are shown text / voice; on the voice track they fall partly because misheard IDs and names make lookups fail, so read them with pass@1 (EXP-013).

| Model | Benchmark version | Split | Text all | Text DE | Text EN | Voice DE | Voice EN | Critical violations | File |
|---|---|---|---|---|---|---|---|---|---|
| oracle (ceiling) | 0.1 | quick dev | 100 % | 100 % | 100 % | — | — | 0 % | [floors-dev-quick500.json](stage2/floors-dev-quick500.json) |
| do nothing (floor) | 0.1 | quick dev | 18.4 % | 20.4 % | 13.3 % | — | — | 0 % | [floors-dev-quick500.json](stage2/floors-dev-quick500.json) |
| Qwen3.5-2B | 0.1 | quick dev | 15.8 % | 19.1 % | 7.7 % | 19.1 % | 8.4 % | 26.6 % / 24.8 % | [dev-qwen3.5-2b.json](stage2/dev-qwen3.5-2b.json), [voice-dev-qwen3.5-2b.json](stage3/voice-dev-qwen3.5-2b.json) |
| Qwen3.5-0.8B | 0.1 | quick dev | 15.0 % | 16.8 % | 10.5 % | 17.1 % | 10.5 % | 24.0 % / 21.8 % | [dev-qwen3.5-0.8b.json](stage2/dev-qwen3.5-0.8b.json), [voice-dev-qwen3.5-0.8b.json](stage3/voice-dev-qwen3.5-0.8b.json) |
| Qwen3-0.6B | 0.1 | quick dev | 1.0 % | 1.4 % | 0.0 % | 1.7 % | 0.0 % | 96.0 % / 96.2 % | [dev-qwen3-0.6b.json](stage2/dev-qwen3-0.6b.json), [voice-dev-qwen3-0.6b.json](stage3/voice-dev-qwen3-0.6b.json) |
| Qwen3-1.7B | 0.1 | quick dev | 0.4 % | 0.6 % | 0.0 % | not run | not run | 93.8 % | [dev-qwen3-1.7b.json](stage2/dev-qwen3-1.7b.json) |
