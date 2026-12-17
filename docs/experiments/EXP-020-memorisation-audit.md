# EXP-020: What has the model learned, and what does it remember?

- **Status:** running
- **Stage:** 4 (audit of benchmark v0.1 and of demo-v3)
- **Date planned / run:** 2026-12-17 / 2026-12-17
- **Related:** EXP-018, EXP-019, ADR-0013, ADR-0023, [REWARD_AUDIT](../REWARD_AUDIT.md)

## Question

demo-v3 passes 99.7 % of dev as text. How much of that is skill, and how much is recall of things that are the same in training and in the test?

## What is already known

**No task leaks.** The 3,000 training tasks and the 1,000 dev tasks share no seed, no world, no customer number and no identical task. The held-out combinations do not occur in training ([overlap-demo-v3.json](../results/audit/overlap-demo-v3.json), `scripts/audit/overlap.py`).

**The content overlaps a lot**, because the generator draws from small pools:

| In dev | Also in the training data |
|---|---|
| Pair of price and consumption instalment (all numbers of the P5 calculation) | 100 % of tasks |
| Full customer name | 96 % |
| Sentence pattern of the opening | 90 % |
| Identical opening, word for word | 100 sentences |

v0.1 has two tariffs with one pair of prices each, and the policy text never changes. A model can pass every instalment task by recalling a calculation it has seen. [EXP-019](EXP-019-calculate-before-deciding.md) could not tell this from arithmetic.

## Method

Each test changes **one thing** and keeps the rest of the task: the same seed gives the same customer, request and complications ([`shift.py`](../../src/stromdesk/shift.py)). The oracle and the demonstrator solve every changed task, so a loss belongs to the model.

| Test | Change | Tasks |
|---|---|---|
| train | Tasks the model was trained on, for comparison with dev | 500 |
| names | Names, streets and cities that occur in no training task | quick dev, 500 |
| wording | Every sentence of the caller written anew | quick dev, 500 |
| prices, round | Unseen prices in whole cents and euros | 400 instalment tasks |
| prices, cents | Unseen prices with two decimals, as on real contracts | the same 400 |
| band | Other limits than 80 % and 150 % in the policy text | the same 400 |
| notice | Special contracts with 21 to 90 days' notice instead of 30 | 400 cancellations |
| all | names, wording, prices in cents, notice and band together | quick dev, 500 |
| no policy | The policy text removed from the prompt | quick dev, 500 |

The instalment and cancellation tasks are the first 400 of their kind in the dev range; most lie beyond the 1,000 dev tasks and were never used. Each is also run unchanged.

- **Models:** demo-v3, training seeds 0, 1 and 2. Greedy, scripted customer, text.
- **Statistics:** each task's score averaged over the three runs, paired bootstrap over tasks.
- **The test split of v0.1** is evaluated once with the three demo-v3 runs, on the workstation. It was never used, and it contains the held-out combinations. This closes v0.1.

## Rule, fixed before the run

The model **depends on recall** for the thing changed if the 95 % interval of the paired difference lies entirely below −2 points. Such a thing has to vary in benchmark v0.2 and in the next training data.

The no-policy test has no pass or fail. A high score there means that the rules are stored in the weights, and that the benchmark cannot tell reading from remembering.

## Expected result

| Test | Prediction |
|---|---|
| train against dev | Within 1 point |
| names | 97–99.5 % |
| wording | 90–97 % |
| prices, round | 75–95 % |
| prices, cents | 50–80 % |
| band | 30–70 %: the model keeps using 80 % and 150 % |
| notice | 85–97 % |
| all | 50–75 % |
| no policy | Above 95 % |
| v0.1 test split | 98.5–99.8 %, held-out combinations at least 95 % |

## Result

Pending.

## Analysis

Pending.

## Decision

Pending.

## Cost

Pending.
