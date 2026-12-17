# EXP-022: How much of the gain is only the interface?

- **Status:** done
- **Stage:** 4 (audit of the v0.1 results)
- **Date planned / run:** 2026-12-17 / 2026-12-17
- **Related:** [ADR-0016](../adr/0016-customer-turns-as-a-tool.md), EXP-008, EXP-009, EXP-014, EXP-019, EXP-021

## Question

In benchmark v0.1 an answer without a tool call ends the contact. An agent that wants to hear the caller again has to use `reply_to_customer`. The system prompt says so, and the trained models do it every time. The untrained Qwen3.5-2B mostly does not: in its full dev run (16.6 %), **639 of 1,000 contacts end with a question of the agent that nobody answers**.

EXP-008 and EXP-009 noted this, but the comparison "99.7 % against 16.6 %" does not mention it. Part of that gap may be a lesson about our interface and not about customer service. How large is it?

## Method

A second contact mode, `--plain-answers reply`: an answer without a tool call reaches the caller as a message, and the caller answers. The contact ends when the caller hangs up, after a handover, on an empty answer, or at the turn limit. Prompt, tools, tasks, caller and scorer stay the same.

- **Check of the mode:** the demonstrator (v0.1) and the reference agent (v0.2) are replayed with every `reply_to_customer` call turned into a plain answer. They must still solve every task (`tests/test_evaluate.py`, 150 tasks each).
- **Runs on v0.1, text, scripted caller, greedy:** Qwen3.5-2B zero-shot and demo-v3 (training seeds 0, 1, 2) on full dev; the other zero-shot baselines on quick dev.
- **Comparison:** paired by task with the published runs of the same models in the old mode, 95 % bootstrap interval. The old runs were made on the workstation, the new ones on a rented L40S with the same engine settings.

## Rule, fixed before the run

- For each untrained model, the **higher** of its two scores is the baseline that the README and the results page compare against, with the mode named.
- The gain of the fine-tuning is stated against that baseline.
- The stage 4 gate (trained above untrained, intervals apart) is judged again with it.
- Benchmark v0.2 uses the new mode whatever comes out: it is meant to measure service, and an agent should not fail because it answered in the wrong channel.

## Changed after the first result

The first run in the new mode was demo-v3, seed 2: 93.2 % instead of 99.8 %, with 52 of its 68 failures in house moves. Reading them showed a fault of the mode, not of the model. The script of the v0.1 caller has no lines for what comes after a closing message. Told "the move is registered, we continue to supply you", it answers "Yes, please continue to supply me", every time, until the turn limit. After a refusal it says "Yes, that's right", and the agent then hands over where nothing should be handed over.

The mode for v0.1 was therefore narrowed: a plain answer reaches the caller **if it asks for something** (a question mark, "please provide", "ich brauche", "gib mir" and similar, `env._ASKS`). A closing statement ends the contact as before. The list of phrases was extended after reading 25 random messages of the untrained model that it had missed.

Applied to the stored transcripts of the published runs, this means:

| Agent | Contacts that ended on a request nobody answered |
|---|---|
| Qwen3.5-2B, zero-shot (full dev) | 864 of 1,000 |
| Qwen3.5-0.8B / Qwen3-1.7B / Qwen3-0.6B, zero-shot (quick dev) | 342 / 338 / 203 of 500 |
| demo-v3, three training runs (full dev) | 0 of 3,000 |

So demo-v3 cannot change in this mode, and its three runs were not repeated. Only the untrained models run again. The caller of v0.2 reacts to closing messages and hangs up after a goodbye; there every plain answer reaches it.

## Expected result

| Agent | Old mode | Prediction |
|---|---|---|
| Qwen3.5-2B, zero-shot | 16.6 % | 20–35 % |
| demo-v3, mean of three | 99.7 % | Within 0.5 points |

## Result

v0.1, text, scripted caller, greedy, the same tasks in both modes. The new runs used `--max-num-seqs 64` instead of 32; greedy reruns of v0.1 give the same score whatever the batch ([EXP-011](EXP-011-dev-variance-and-size.md)).

| Agent | Tasks | Plain answer ends the contact | The caller answers requests | Difference (paired) | Critical breaks, old → new |
|---|---|---|---|---|---|
| Qwen3.5-2B | full dev, 1,000 | **16.6 %** | 11.3 % [9.4, 13.3] | −5.3 [−7.3, −3.3] | 24.6 % → 56.8 % |
| Qwen3.5-0.8B | quick dev, 500 | 15.0 % | 15.2 % [12.2, 18.4] | +0.2 [−0.4, 1.0] | 24.0 % → 26.0 % |
| Qwen3-1.7B | quick dev, 500 | 0.4 % | 0.2 % [0.0, 0.6] | −0.2 [−0.6, 0.0] | 93.8 % → 94.2 % |
| Qwen3-0.6B | quick dev, 500 | 1.0 % | 1.0 % [0.2, 2.0] | 0.0 | 96.0 % → 96.4 % |
| demo-v3, three runs | full dev, 3,000 | 99.7 % | unchanged by construction: none of its closing messages asks for anything | – | – |

Result files: [`docs/results/plain/`](../results/plain/) (transcripts of the failed contacts only).

## Analysis

- **The prediction was wrong in direction.** No untrained model gains when the caller can answer, and Qwen3.5-2B loses 5.3 points. Ending the contact after one question was a cheap way to break no rule.
- **Given the chance, the untrained 2B breaks the rules that protect customers.** It reads personal data before checking who is calling (P2 in 37 % of contacts), reads out full bank details or dates of birth (P3, 10 %), and gives an account holder's data to their son (P10, 4 %). In 128 of 1,000 contacts it reads the date of birth from the record and then "verifies" the caller with it. Nine of the 79 contacts it lost were read by hand: all nine were faults of the agent.
- **The gain of the fine-tuning is not an artefact of the interface.** By the rule fixed before the run, the higher score of each untrained model stays the baseline, which is the published one in every case. The stage 4 gate does not change.
- **Benchmark v0.2 still uses the new mode** ([ADR-0026](../adr/0026-the-caller-ends-the-contact.md)). Its scores then show the untrained model's real behaviour, including the dangerous parts, instead of rewarding it for leaving early.

## Decision

- README and results page keep 16.6 % as the baseline and say how the contact ends in v0.1.
- The fine-tuned models are not run again; their closing messages never reach the caller in either mode.

## Cost

About 1.3 hours of a rented L40S shared with other runs, plus one run discarded after the change of the mode (demo-v3 seed 2, 10 minutes).
