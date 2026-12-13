# Experiments

Every run whose outcome informs a decision gets a record, including runs that fail. Records are written **before** the run (hypothesis, config, expected result) and completed after it.

File name: `EXP-NNN-short-slug.md`, numbered in order of creation. Template: [TEMPLATE.md](TEMPLATE.md).

## Index

| ID | Title | Stage | Status | Result |
|---|---|---|---|---|
| [EXP-001](EXP-001-gpu-environment.md) | GPU training environment on the development workstation | 0 | done | fp16 22.0 TFLOP/s vs fp32 6.7; bf16 not native; 7 GiB usable |
