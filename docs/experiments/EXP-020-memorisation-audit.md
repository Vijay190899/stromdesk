# EXP-020: What has the model learned, and what does it remember?

- **Status:** done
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

Three training runs each, scripted caller, text, greedy. Differences are paired by task.

| Test | Changed tasks | Same tasks unchanged | Difference | Depends on it? | Prediction |
|---|---|---|---|---|---|
| train (other tasks, not paired) | 99.7 % | dev 99.7 % | – | – | met |
| names | 99.5 % | 99.7 % | −0.2 [−0.6, 0.1] | no | met |
| **wording** | 95.7 % | 99.7 % | **−3.9 [−5.3, −2.7]** | **yes** | met |
| prices, round | 99.1 % | 99.4 % | −0.3 [−1.1, 0.4] | no | better than predicted |
| prices, cents | 99.3 % | 99.4 % | −0.1 [−0.8, 0.6] | no | better than predicted |
| band | 97.6 % | 99.4 % | −1.8 [−3.0, −0.8] | no, but a measurable loss | much better than predicted |
| **notice** | 92.7 % | 99.2 % | **−6.5 [−8.6, −4.5]** | **yes** | met |
| **all together** | 94.2 % | 99.7 % | **−5.5 [−7.2, −3.8]** | **yes** | much better than predicted |
| no policy | 49.2 % | 99.7 % | −50.5 [−54.0, −47.0] | reads it | wrong: predicted above 95 % |

Cancellation by notice period in the contract (notice test, 1,200 contacts; in 159 no contract was opened, because the caller could not be identified or was not the customer, and all of them were solved):

| Notice | Contacts | Solved |
|---|---|---|
| 14 days (basic supply) | 372 | 98.4 % |
| 21 and 28 days | 258 | 100 % |
| 42 and 45 days | 210 | 85.2 % |
| 60 days | 93 | 81.7 % |
| 90 days | 108 | 68.5 % |

Table: [`summary.json`](../results/audit/summary.json), written by [`report.py`](../../scripts/audit/report.py). The run files next to it hold the score of every contact and the transcripts of the failed ones.

**Test split of v0.1** (private, evaluated once, on the workstation): **99.8 % [99.5, 100]** over the three runs (99.8, 99.7, 99.9 %), 6 failures in 3,000 contacts, one with a critical rule break. Dev: 99.7 %. The two combinations held out of train and dev: **96.9 % [92.6, 100]** on 54 tasks; cancellation with a language switch 15 of 15 in every run, move with a namesake 97.4, 92.3 and 97.4 %. Only aggregates are published: [`test-v01-demo-v3.json`](../results/audit/test-v01-demo-v3.json).

## Analysis

- **No sign of overfitting to dev or of memorised tasks.** Train, dev and the never-used test split give the same score, and names and prices it has never seen cost nothing measurable. The held-out combinations are solved too, a little less reliably (96.9 %, prediction: at least 95 %).
- **It calculates.** Prices with two decimals occur nowhere in its training data, and it handles them like the known ones.
- **It reads the policy.** It uses limits such as 65 % and 180 % although its 3,000 training conversations only contain 80 % and 150 %, and without the policy text half of the contacts fail. Most of the remaining band errors are small slips in the multiplication (4,400 kWh: "65 % = 82" instead of 84).
- **It learned the date calculation only for the spans it has seen.** Training has 14 and 30 days, which rarely cross more than one month boundary. Longer periods need the same subtraction two or three times; there it skips a step, subtracts the wrong month or miscounts. This is the clearest gap between a learned pattern and the general rule.
- **Wording is the largest practical risk.** With new sentences it takes "I'd like to leave you" for a move and registers one with an invented address, or answers "money has been taken twice" by storing an invented IBAN. The correct contacts hide this: when the model does not understand, it does not ask, it acts.

## Decision

- Wording and notice periods vary in benchmark v0.2 (already built in) and have to vary in the next training data: many more sentences per situation ([ADR-0025](../adr/0025-wording-from-a-model-decisions-from-the-script.md)), notice periods up to 90 days.
- The README says next to the 99.7 % that the caller's sentences are the ones from training, and gives the 95.7 % for new ones.

## Cost

Nine tests and three unchanged runs, three models, on a rented L40S: about 1.5 hours including two repeated runs ([FAIL-002](../failures/FAIL-002-failed-runs-logged-as-ok.md)), two runs at a time.
