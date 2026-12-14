# EXP-011: Run-to-run variance on dev and the dev-set size

- **Status:** done
- **Stage:** 2
- **Date planned / run:** 2026-12-14 / 2026-12-14
- **Related:** issue #22; EVAL_PROTOCOL (statistics); EXP-008; EXP-009

## Question

The stage 2 gate asks for two things. How much does a dev result move when nothing but chance changes? And how many dev tasks are needed so that a 5-point difference between two models is detectable?

## Hypothesis and expected result

- A greedy rerun gives the same result: same code, same weights, temperature 0.
- Sampled runs (temperature 0.7) differ by a point or two between seeds.
- The dev size depends mostly on how many tasks two compared models disagree on, not on run noise. 500 tasks may be too few once trained models disagree on many tasks.

## Setup

| Item | Value |
|---|---|
| Git SHA | `0f701bf` (the original greedy run, EXP-008: `057279b`) |
| Model / revision | `Qwen/Qwen3.5-2B`, `15852e8c16360a2fea060d615a32b45270f8a8fc` |
| Data | dev, first 500 tasks, benchmark v0.1, scripted customer, text |
| Decoding | as EXP-008; sampled runs at temperature 0.7, top-p 0.8, engine seeds 0, 1, 2 |
| Hardware | RTX 2070 8 GB, WSL2 |
| Command | `python scripts/eval/run_eval.py --model Qwen/Qwen3.5-2B --split dev [--temperature 0.7 --top-p 0.8 --sample-seed S] --out <file>` |

Top-p 0.8 is Qwen's recommended setting without thinking; EVAL_PROTOCOL's pass^k uses 0.95. These runs measure variance and are not reported as pass^k.

Sample size for a paired comparison: to detect a difference Δ with 80 % power at a two-sided 5 % level, n = (1.96 + 0.84)² · Var(d) / Δ². Here d is the per-task difference of the two models' rewards. For pass/fail rewards, Var(d) is close to the share of tasks the two models disagree on.

## Result

Result files: [`var-2b-greedy-rerun.json`](../results/stage2/var-2b-greedy-rerun.json), [`var-2b-t07-s0.json`](../results/stage2/var-2b-t07-s0.json), [`var-2b-t07-s1.json`](../results/stage2/var-2b-t07-s1.json), [`var-2b-t07-s2.json`](../results/stage2/var-2b-t07-s2.json).

| Run | pass@1 (95 % CI) |
|---|---|
| greedy (EXP-008) | 15.8 % [12.6, 19.0] |
| greedy rerun | 15.8 % [12.6, 19.0] |
| sampled, seed 0 | 14.0 % [11.0, 17.2] |
| sampled, seed 1 | 12.8 % [10.0, 15.8] |
| sampled, seed 2 | 13.4 % [10.4, 16.4] |

| Measure | Value |
|---|---|
| Greedy rerun vs original: same reward | 500 of 500 tasks |
| Greedy rerun vs original: identical transcript | 484 of 500 tasks |
| Sampled seeds: mean, standard deviation | 13.4 %, 0.6 points |
| Sampled seeds: tasks two seeds disagree on | 5.4–6.4 % |
| Sampled seeds: pairwise differences | −0.6 to +1.2 points; every 95 % CI includes 0 |
| Sampled (mean of 3) minus greedy | −2.4 points [−4.0, −0.9] |
| Tasks solved by at least one seed / by all three | 88 / 44 |
| Tasks two different models disagree on | Qwen3.5-2B vs 0.8B: 7.2 %; Qwen3.5-2B vs Qwen3-1.7B: 15.4 % |

Tasks needed to detect a 5-point paired difference (80 % power, 5 % level):

| Var(d) (≈ share of tasks the two models disagree on) | 0.05 | 0.10 | 0.15 | 0.20 | 0.30 | 0.40 |
|---|---|---|---|---|---|---|
| Tasks needed | 157 | 314 | 471 | 628 | 942 | 1,256 |
| 95 % CI half-width at 500 tasks | 2.0 | 2.8 | 3.4 | 3.9 | 4.8 | 5.5 |

## Analysis

- **Greedy is reproducible in score but not bit for bit.** The rerun has the same reward on every task. But 16 of 500 transcripts differ from the agent's second message on. vLLM batches different conversations together on each turn, and fp16 rounding depends on the batch, so a near-tie between two tokens can go either way. A rerun therefore reproduces the number. It does not guarantee the same conversation, and a single task can flip.
- **Sampling noise is small next to task noise.** Three sampled seeds have a standard deviation of 0.6 points. The standard error from the choice of 500 tasks is 1.6 points (the ±3.2-point bootstrap interval). Which tasks are in dev matters almost three times more than the sampling seed.
- **Sampling costs 2.4 points here.** Greedy decoding is the better choice for this untrained model, which supports greedy for the headline pass^1.
- **Consistency is the real gap.** 88 tasks are solved by at least one of the three sampled seeds, but only 44 by all three. Half the "successes" are luck. This is what pass^k measures, and why final models report it.
- **Today's models disagree on few tasks; trained ones will disagree on many.** All current models sit at or below the floor and fail the same tasks, so they disagree on 6–15 % of tasks. For those, 500 tasks detect 5 points. A trained model near 50 % compared with a variant will disagree on far more tasks. At 30 % disagreement, 942 tasks are needed; 500 would leave a ±4.8-point interval, not enough to see 5 points reliably.

## Decision

- **Dev has 1,000 tasks** (`splits.DEV_SIZE`): enough to detect a 5-point paired difference when two models disagree on up to about 32 % of tasks. The first 500 dev tasks are unchanged, because seeds are scanned in order. They are now **quick dev** (`DEV_QUICK`, `run_eval.py --quick`), for development loops and early stopping. A claim of a difference between models uses full dev.
- The manifest is regenerated: dev covers seeds 10,000,000–10,001,057, and the do-nothing floor on full dev is 17.9 %. Train and test are unchanged.
- Results recorded before this change (EXP-008, EXP-009, EXP-010) are on quick dev and are labelled so. They are not rerun: every model is below the floor and the conclusions do not depend on the extra tasks.
- Cost: a greedy evaluation of full dev takes about 75 minutes on the workstation, or less on a rented GPU. Development loops use quick dev.
- Sampling variance is measured. The variance across training seeds (EVAL_PROTOCOL: three seeds per claimed configuration) is measured when there is something to train, in stage 4.
- Greedy reruns agree in score but not bit for bit. Every reported number names its engine and batch settings (already in the result files).

## Cost

0 € (workstation, about 2.2 hours for four runs, plus two runs stopped by the C: free-space guard).
