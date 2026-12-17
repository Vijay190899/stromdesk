# EXP-022: How much of the gain is only the interface?

- **Status:** running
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

## Expected result

| Agent | Old mode | Prediction |
|---|---|---|
| Qwen3.5-2B, zero-shot | 16.6 % | 20–35 % |
| demo-v3, mean of three | 99.7 % | Within 0.5 points |

## Result

Pending.

## Analysis

Pending.

## Decision

Pending.

## Cost

Pending.
