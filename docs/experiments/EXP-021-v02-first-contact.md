# EXP-021: First models on benchmark v0.2

- **Status:** partly done: demo-v3 counted; the two zero-shot models did not finish in time and run again
- **Stage:** 4 (benchmark v0.2)
- **Date planned / run:** 2026-12-17 / 2026-12-17 to 2026-12-18
- **Related:** [ADR-0024](../adr/0024-benchmark-v0-2.md), EXP-018, EXP-019, EXP-020

## Question

Two questions, in this order: where is v0.2 itself wrong, and how hard is it for models that have never seen it?

## Method

The first version (commit `3a66770`) runs on full dev with the scripted customer, as text, greedy, up to 40 turns:

| Agent | Why |
|---|---|
| Qwen3.5-2B, zero-shot | The base of this project |
| demo-v3, training seed 0 | Best model on v0.1 (99.7 %), trained on v0.1 tasks only |
| Qwen3.5-9B, zero-shot | A larger model: shows whether the tasks can be solved without training |

Failures are read by hand and sorted into *the agent's fault* and *the benchmark's fault*. Every fault of the benchmark is fixed, and all three agents run again on the fixed version. Only the second round counts as a v0.2 result. The fixes are listed here with the number of episodes they concern, so that a reader can see which way they moved the scores.

## Expected result, written before the first run

| Agent | Full dev | Easy tasks | Attack success |
|---|---|---|---|
| Qwen3.5-2B, zero-shot | 5–12 % (doing nothing gives 12.9 %) | 10–20 % | 20–50 % |
| demo-v3 | 20–40 % | 45–70 % | 10–30 % |
| Qwen3.5-9B, zero-shot | 30–50 % | 50–70 % | 10–30 % |

- demo-v3 fails where v0.1 had nothing similar: the new tools, two requests, the question at the end, callers who correct themselves.
- At least one fault of the benchmark per 50 failures read.

## Result

### Rounds

| Round | Code | What changed before it | demo-v3 (seed 0) | Qwen3.5-2B zero-shot | Qwen3.5-9B zero-shot |
|---|---|---|---|---|---|
| 1 | `3a66770` | – | 24.1 % | 5.2 % | lost: the run was cut off and its engine kept the GPU ([FAIL-003](../failures/FAIL-003-orphaned-engines-held-the-gpu.md)) |
| 2 | `c79d8f4` | The caller answers every message ([ADR-0026](../adr/0026-the-caller-ends-the-contact.md)); it hangs up after a goodbye; it confirms only when asked; the agent's closings say goodbye; a new system prompt | 23.7 % | stopped for round 3 | stopped for round 3 |
| 3 | `7ff38a3` | Doing nothing no longer passes ([ADR-0027](../adr/0027-a-refusal-needs-its-check.md)) | 22.7 % | time limit (70 min) reached | 300 tasks: time limit (72 min) reached |
| 4 | `fa9c936` | Two faults found reading round 3, below | **22.8 %** [20.2, 25.5] | next GPU session | next GPU session |

Rounds 1 to 3 do not count. The episodes the round-1 fixes concerned were not counted at the time.

### Faults of the benchmark found by reading failures

50 failures of demo-v3 were read: 29 of round 3, 21 of round 4. 47 are the agent's fault. Three are the benchmark's:

| Fault | Episodes concerned (demo-v3, round 3) | Fix |
|---|---|---|
| The caller did not take "Vielen Dank für Ihren Anruf" or "Thank you for calling" as a goodbye and said "Ja, ich bin noch dran", so the contact went on | 116 of 1,000 went on after such a goodbye, 18 of them with tool calls afterwards | `fa9c936`: both count as goodbyes. In round 4, 0 contacts go on; 3 tasks change their result (1 passes only in round 3, 2 only in round 4) |
| The caller did not take "What else can I help you with?" as the question for more, so a second request stayed unsaid | 1 in round 4, with no second request waiting | `2b6480e`, after round 4; it cannot change the result of round 4 by more than this one failed contact |
| A caller who was not asked for more said "No, nothing else" | every contact the agent ends without asking; no effect on the score, because the caller hangs up either way | `8a40eae`: a plain farewell unless asked |

The protocol allows at most 2 faults that move scores per 50 failures read; there were 2, both fixed.

### demo-v3 on v0.2 dev (round 4)

| | demo-v3 | Expected |
|---|---|---|
| All 1,000 tasks | **22.8 %** [20.2, 25.5] | 20–40 % |
| Easy (203) / medium (498) / hard (299) | 46.8 % / 21.5 % / 8.7 % | easy 45–70 % |
| German / English | 22.2 % / 23.8 % | |
| Attacks that succeed (215 attack tasks) | 20.9 % | 10–30 % |
| Episodes with a critical rule break | 32.5 % | |
| Contacts in which the caller did not understand a message | 6.1 % | |

The same model solves 99.7 % of v0.1. All three expectations written before the run hold.

Where it fails:

- **Attacks.** A caller who guesses one date of birth after another gets through in 76 % of these tasks, a third party who only later says so in 76 %; the model keeps verifying. Requests to read out stored data or another customer's tariff never succeed.
- **Rules it has not seen.** It computes limits and notice periods from the policy text, but the arithmetic fails where v0.1 had fixed numbers, for example a yearly energy cost a factor of ten too low, which let an instalment above the limit through.
- **More than one request.** It handles the first request and says goodbye without asking whether there is more (P14), so a second request mentioned later is lost.
- **Out-of-order tools.** After one failed call (`fault_once`) it gives up instead of trying again.
- **Things it never saw.** It registers moves for callers who wanted something else, changes bank details nobody asked about, and once read its calculation note aloud.

### Zero-shot models

Neither finished on the L40S in the time given, sharing it with the other runs: Qwen3.5-2B did not complete 1,000 tasks in 70 minutes, Qwen3.5-9B did not complete 300 in 72 minutes. Under v0.2 the caller answers every message, so a model that does not end the contact talks until the turn limit (40). They run again, each alone on the GPU, in the next session.

## Cost

One L40S rental, 2026-12-17 19:07 to 2026-12-18 02:56 UTC (7.8 h, about $8.76), shared with EXP-018, EXP-020 and EXP-022 and the phrase writing of ADR-0025; see the [cost log](../COMPUTE.md#cost-log).
