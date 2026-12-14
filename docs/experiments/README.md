# Experiments

Every run whose outcome informs a decision gets a record, including runs that fail. Records are written **before** the run (hypothesis, config, expected result) and completed after it.

File name: `EXP-NNN-short-slug.md`, numbered in order of creation. Template: [TEMPLATE.md](TEMPLATE.md).

## Index

| ID | Title | Stage | Status | Result |
|---|---|---|---|---|
| [EXP-001](EXP-001-gpu-environment.md) | GPU training environment on the development workstation | 0 | done | fp16 22.0 TFLOP/s vs fp32 6.7; bf16 not native; 7 GiB usable |
| [EXP-002](EXP-002-qwen35-fp16.md) | Qwen3.5-2B in fp16 on a Turing GPU | 0 | done | Correct DE/EN tool calls; fp16 vs fp32 top-1 agreement 99.8 %; 200 LoRA steps, no NaN, 5.34 GiB peak; slow linear-attention path |
| [EXP-004](EXP-004-grpo-environment-factory.md) | Multi-turn GRPO with a TRL `environment_factory` toy | 0 | done | Runs with TRL (12.4 s/step) and Unsloth (2.5 s/step), Qwen3-0.6B, <1.8 GiB; most groups had zero reward variance |
