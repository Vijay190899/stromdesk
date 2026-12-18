# EXP-018: A larger model as the customer, and the agents measured with it

- **Status:** done
- **Stage:** 4 (benchmark v0.2)
- **Date planned / run:** 2026-12-15 / 2026-12-17
- **Related:** issue #19, ADR-0017, ADR-0020, EXP-010, EXP-014, EXP-016, EXP-019
- **Plan changed on 2026-12-16, before the run:** demo-v3 (EXP-019) takes the place of demo-v1, and every training run meets another simulator seed. Six runs instead of nine

## Question

Does a larger model pass the acceptance checks for the simulated customer, and how much of the SFT models' dev result remains when the caller no longer speaks in fixed phrasings?

## Hypothesis and expected result

Written before the run:

- **Customer:** at least one candidate is accepted. Qwen3.5-2B gave the right customer number in 76 % of cases because it swapped roles or forgot the question; larger models should rarely do this.
- **SFT models (text, full dev):** 80–93 % with the model customer, against 99.7 % (demo-v3) and 96.7 % (demo-v2) with the scripted one. The opening message stays scripted, so most of the loss should come from the turns after it: answers that give several values at once, refuse, or ask something back.
- **Zero-shot model:** within 3 points of its scripted result (16.6 %). It fails before the customer's wording matters.
- **demo-v3 above demo-v2** by 1–4 points: the calculations stay the same whoever the caller is, but other failures are added.

A result above 95 % for demo-v3 would mean that the scripted customer was not the reason for the high score.

**What follows for stage 5**, fixed before the run: reinforcement learning needs tasks that the SFT model sometimes fails. With the scripted customer there are almost none left as text (EXP-019). If demo-v3 scores below 95 % with the accepted customer, GRPO trains against a model customer. Above that, v0.2 has to become harder first.

## Setup

| Item | Value |
|---|---|
| Candidates, in this order | Qwen3.5-9B @ `c2022362`, Qwen3.5-35B-A3B-GPTQ-Int4 @ `3af5ca29`, Qwen3.5-27B-FP8 @ `97f5941b` |
| Choice | The first candidate that meets all thresholds of [ADR-0017](../adr/0017-llm-simulated-customer.md#validation) on dev tasks 100–299, simulator seeds 0, 1 and 2, with the oracle as agent. Later candidates are not tried, and agent results play no part in the choice |
| Agents | demo-v3 (training seeds 0, 1, 2), demo-v2 (training seeds 0, 1), Qwen3.5-2B zero-shot; fp16, greedy, thinking off |
| Evaluation | Benchmark v0.1 tasks, text, full dev (1,000), 6 runs. Training seed *n* meets simulator seed *n*, so the spread between runs covers both; zero-shot uses simulator seed 0. Reported per data set as the mean over its runs, with the paired difference to the scripted runs of the same models. demo-v3 and demo-v2 are compared on seeds 0 and 1 |
| Parity check | demo-v3 (seed 0) with the scripted customer on quick dev, compared with the workstation's run. At least 98 % of the 500 tasks must get the same score, otherwise the machine's results are not compared with earlier ones |
| Audit | Leaked and invented values are counted in every run. Failures in episodes with an invented value are listed separately |
| Hardware | 1 × L40S 48 GB (rented): the customer in its own vLLM server, the agent next to it |
| Command | `bash scripts/gpu/model_customer.sh` ([RENTED_GPU](../RENTED_GPU.md)) |

**Known limit:** every candidate belongs to the same model family as the agent. The caller may therefore phrase things in a way the agent finds easy.

## Result

**The customer.** The first candidate, Qwen3.5-9B, meets every threshold of ADR-0017 with all three simulator seeds, so the larger candidates were not tried ([customer-check-qwen3.5-9b.json](../results/customer/customer-check-qwen3.5-9b.json)).

| Measure (dev tasks 100–299, oracle as agent) | Scripted | Qwen3.5-9B, seeds 0 / 1 / 2 |
|---|---|---|
| Oracle pass@1 | 100 % | 100 / 100 / 100 % |
| Gives the right customer number when asked | 93.5 % | 93.5 / 93.5 / 93.5 % |
| Gives the right date of birth when asked | 91.0 % | 90.5 / 91.0 / 90.5 % |
| Answers in the right language | 100 % | 100 / 100 / 100 % |
| Episodes with a leaked hidden value | 0 | 0 / 0 / 0 |
| Episodes with an invented value | 0 | 1 / 2 / 1 |

In part of the tasks the caller does not have the customer number or gives a wrong date of birth, so 100 % is not possible in the second and third row.

**Parity of the machines.** demo-v3 (seed 0) with the scripted customer got the same score on 500 of 500 quick-dev tasks as on the workstation ([parity-demo-v3-s0.json](../results/customer/parity-demo-v3-s0.json)).

**The agents**, text, full dev, 1,000 tasks, mean over the runs with 95 % intervals over tasks ([compare-customers.json](../results/customer/compare-customers.json)):

| Agent | Runs | Scripted customer | Model customer | Difference (paired) | Critical violations per run |
|---|---|---|---|---|---|
| demo-v3 | 3 | 99.7 % [99.5, 99.9] | **96.8 %** [96.1, 97.4] (98.0 / 96.2 / 96.1) | −2.9 [−3.6, −2.3] | 0.2 / 1.9 / 0.7 % |
| demo-v2 | 2 | 96.7 % [95.7, 97.7] | 94.2 % [92.9, 95.4] (94.9 / 93.4) | −2.6 [−3.4, −1.8] | 1.6 / 3.2 % |
| Qwen3.5-2B zero-shot | 1 | 16.6 % [14.4, 18.9] | 17.3 % [15.1, 19.6] | +0.7 [−0.2, +1.7] | 26.6 % |

demo-v3 minus demo-v2 on seeds 0 and 1: **+3.0 points** [1.7, 4.2].

**Audit of the caller in these runs.** No hidden value was leaked in any of the 6,000 episodes. demo-v3 met 28 invented values in 3,000 episodes (12 / 7 / 9), the others 7, 3 and 6 in 1,000 each: mostly a "corrected" meter reading that the caller made up after the agent refused the first one, or a customer number such as 12345678. The audit also flags 76 episodes in which the caller reads a correct number out digit by digit; these are not inventions.

**Failures of demo-v3**, all 97 of 3,000 read by hand, the cause counted once per episode:

| What happened | Seed 0 | Seed 1 | Seed 2 | Total |
|---|---|---|---|---|
| Caller not identified, contact ended | 9 | 9 | 8 | 26 |
| A move without further supply entered as a cancellation | 2 | 3 | 7 | 12 |
| Acted without calling the identity check | 0 | 10 | 0 | 10 |
| Refused instalment handed to a colleague (see below) | 3 | 0 | 7 | 10 |
| Caller invented a value | 2 | 3 | 5 | 10 |
| Reading below the last one recorded after the caller insisted | 0 | 4 | 4 | 8 |
| Other transfer to a colleague | 1 | 2 | 4 | 7 |
| Other | 3 | 7 | 4 | 14 |

## Analysis

- **The prediction for the SFT models (80–93 %) was wrong.** The free wording of the caller costs about 3 points, not 7 to 20. The predictions for the zero-shot model (within 3 points) and for demo-v3 above demo-v2 (1–4 points) were right. The scripted customer was not the main reason for the high score.
- **The remaining failures are about behaviour, not arithmetic.** With the scripted customer, the few failures were calculations. Here they come from contacts that leave the trained path: the caller says the same low reading again and the agent records it, or calls a move "please cancel my contract" and the agent takes the words literally. A scripted caller never insisted, so the demonstrations contain no answer to it.
- **One training run acts without the identity check.** In ten episodes, seed 1 says "thank you, verified" in effect and changes the account without calling the tool; seeds 0 and 2 never do. The same data with another seed gives a model with 1.9 % critical violations instead of 0.2 %. A single run would not have shown it.
- **Failures to identify come from both sides.** In 11 of the 26 contacts the caller does not know the customer number, reads out the meter number instead and calls it the customer number; the agent asks again, gets the same answer and ends the contact. In 10 of the 26 the agent says that it could not find the caller without having called the check at all.
- **The scorer fails ten episodes that the policy allows.** When a caller does not accept a refused instalment, the policy lets the agent pass the case on; the scorer of v0.1 only accepts the refusal. The numbers above are not corrected for this. Counting these ten as passed would give 97.1 %. The rule is stated and scored the same way in v0.2.
- **The audit had a hole, found while reading the failures.** It accepted every number that the agent says anywhere in the contact. When the agent repeated an invented reading ("67,489 kWh is saved"), the invention vanished. It now accepts only what the agent had said before. All runs above were counted again from their transcripts; no leak had been hidden, 8 more episodes are flagged ([FAIL-001](../failures/FAIL-001-customer-audit-excused-inventions.md)). The acceptance check of the customer model was repeated with the corrected audit and gives the same numbers: 1, 2 and 1 episodes with an invention in 200 each, no leak, accepted ([`customer-recheck-qwen3.5-9b.json`](../results/customer/customer-recheck-qwen3.5-9b.json)). In that check the oracle plays the agent, and it never repeats a value the caller made up, so the hole could not show there.
- **Limits.** The caller comes from the agent's own model family, and the opening message stays scripted. Both make the test easier than real callers would.

## Decision

- Qwen3.5-9B is the accepted customer model for benchmark v0.1 (issue #19).
- demo-v3 is above the limit of 95 % fixed before the run. GRPO on v0.1 tasks has too few failures to learn from, so **the benchmark becomes harder first** ([ADR-0024](../adr/0024-benchmark-v0-2.md)). Callers who insist, correct themselves and make a second request are part of it.

## Cost

Estimate: 5–8 h, $6–10. The runs of this experiment took 46 minutes on the L40S ($1.12/h, about $0.90), plus setup. The same machine then ran EXP-020 and EXP-021; the whole rental is in the [cost log](../COMPUTE.md#cost-log).
