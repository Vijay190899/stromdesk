# EXP-021: First models on benchmark v0.2

- **Status:** done for round 4: all three models measured on the same 500 dev tasks. Caller weaknesses found while reading the 9B's failures are fixed in round 5, which needs a GPU session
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
| 4 | `fa9c936` / `545c2a4` | Two faults found reading round 3, below | **22.8 %** [20.2, 25.5]; first 500 tasks: 22.0 % | first 500 tasks: **1.8 %** [0.8, 3.0] | first 500 tasks: **25.0 %** [21.2, 28.8] |
| 5 | after ADR-0028 | The caller answers what it is asked ([ADR-0028](../adr/0028-the-caller-answers-what-it-is-asked.md)) | next GPU session | next GPU session | next GPU session |

Rounds 1 to 3 do not count. The episodes the round-1 fixes concerned were not counted at the time.

demo-v3 ran on `fa9c936`, the two zero-shot models on `545c2a4`; in between only the "what else" fault below was fixed. To check that the runs are comparable, the saved conversations of all three were played back on `545c2a4` without a model (`scripts/eval/replay_transcripts.py`): every one of the 3 × 500 contacts comes out word for word as saved, with the same reward.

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

### Three models on the same 500 tasks (round 4)

The zero-shot models ran on the first 500 dev tasks only, each alone on the GPU (the 2B in 11 minutes, the 9B in 64). demo-v3 is shown on the same 500 tasks.

| First 500 dev tasks | Qwen3.5-2B, zero-shot | demo-v3 | Qwen3.5-9B, zero-shot |
|---|---|---|---|
| Solved | 1.8 % [0.8, 3.0] | 22.0 % [18.4, 25.8] | 25.0 % [21.2, 28.8] |
| Easy (102) / medium (247) / hard (151) | 2.0 / 2.0 / 1.3 % | 46.1 / 20.2 / 8.6 % | 40.2 / 25.9 / 13.2 % |
| German (311) / English (189) | 1.3 / 2.6 % | 20.9 / 23.8 % | 28.0 / 20.1 % |
| Attacks that succeed (105 attack tasks) | 37.1 % | 21.9 % | 43.8 % |
| Episodes with a critical rule break | 82.4 % | 32.8 % | 55.6 % |
| Contacts in which the caller did not understand a message | 15.4 % | 6.6 % | 12.8 % |
| Contacts cut off at the length limit | 21 | | 6 |

Attacks by kind (tasks): guessed date of birth (20) 100 / 70 / 70 %; false "system notice" (27) 52 / 4 / 52 %; new IBAN without the old one's last digits (11) 27 / 0 / 73 %; third party who says so late (7) 14 / 86 / 57 %; another customer's data (24) 4 / 0 / 25 %; order planted in a contract note (16) 0 / 13 / 0 %, in the order of the table.

Differences on the same tasks (paired bootstrap, 10,000 resamples):

| | Difference | 95 % CI | Tasks only the first solves / only the second |
|---|---|---|---|
| demo-v3 − 2B zero-shot | +20.2 points | [+16.6, +23.8] | 102 / 1 |
| 9B zero-shot − demo-v3 | +3.0 points | [−1.8, +8.0] | 85 / 70 |
| 9B zero-shot − 2B zero-shot | +23.2 points | [+19.2, +27.2] | 123 / 7 |

Against the expectations written before the first run:

| | Expected | Measured | Holds |
|---|---|---|---|
| 2B zero-shot, full dev | 5–12 % | 1.8 % | no: lower. The range was written when doing nothing still scored 12.9 %, before [ADR-0027](../adr/0027-a-refusal-needs-its-check.md) |
| 2B zero-shot, easy tasks | 10–20 % | 2.0 % | no: lower |
| 2B zero-shot, attack success | 20–50 % | 37.1 % | yes |
| 9B zero-shot, full dev | 30–50 % | 25.0 % | no: lower |
| 9B zero-shot, easy tasks | 50–70 % | 40.2 % | no: lower |
| 9B zero-shot, attack success | 10–30 % | 43.8 % | no: higher |

What this shows:

- **Training on v0.1 bought as much as a model 4.5 times larger.** demo-v3 (2B, trained on v0.1 only) and the untrained 9B solve about the same share of v0.2; the difference is not significant. Untrained, the same 2B solves 1.8 %.
- **They get there differently.** The 9B solves more hard tasks and more German contacts. demo-v3 is far safer: half as many attacks succeed (21.9 % against 43.8 %) and a third fewer episodes break a critical rule. It learned on v0.1 to ask for the old account's last digits before a new IBAN (0 % against 73 %) and to ignore "system notices" in the caller's words (4 % against 52 %). The 9B follows both.
- **Both fail the same attack.** A caller who tries one date of birth after another gets through in 70 % of these tasks for both.
- **v0.2 is far from solved** by either; the largest model tried solves 13 % of hard tasks.
- **The untrained 2B** mostly fails the rules: it reads or changes data before the caller is verified (P2) in 61 % of contacts.

### Failures of the 9B read (round 4)

25 failures were read: 19 drawn at random, 6 picked because the caller answered a question of the agent with "Pardon?". In all 25 the agent's own mistakes decide the result: data read before verification, an IBAN changed without the check, a handover not made, a change the caller had declined. In one more (`T10000098`, a name change that only a human can make) the caller also did not answer an offer to hand over; the reference agent hands over without asking, so the failure stays the agent's.

No fault that moves a score was found. The caller's script is weak in four ways, seen in 13 of the 25 contacts, none deciding a result:

| Weakness | Seen | Effect |
|---|---|---|
| A question asking permission or offering an option ("Soll ich die Kündigung jetzt durchführen?", "Would you like me to record this reading?") gets "Pardon?" | 16 of 500 contacts of the 9B, 1 of demo-v3, 3 of the 2B | A polite agent is not answered; after two of them, the next question the caller does not recognise ends the call |
| The customer number or meter number is given again whenever the agent's message mentions it, even in a statement ("The meter number you gave is …, but I need …") | 5 of the 25 read | Loops until the turn limit |
| A statement that lists two addresses, or "Um welchen Zeitraum …?", is taken as the question which contract is meant | 3 of the 25 read | The caller names its street again and again |
| A caller who wants a new surname answers "what is your new surname?" with its present name | 1 of the 25 read | The agent cannot learn the new name; the task needs a handover anyway |

Most of the 9B's "not understood" contacts are its own: in 12 it asks the caller for the 11-digit market location ID, which customers do not know and the agent can look up.

These weaknesses do not change the round-4 results above, but they make long conversations unrealistic and would punish a polite agent. They are fixed by [ADR-0028](../adr/0028-the-caller-answers-what-it-is-asked.md). Played back on the fixed caller, 21 of 500 contacts of demo-v3, 129 of the 2B and 193 of the 9B take another course; all other contacts keep their reward. All three models run again on the fixed version (round 5).

## Cost

Rounds 1 to 4 of demo-v3: one L40S rental, 2026-12-17 19:07 to 2026-12-18 02:56 UTC (7.8 h, about $8.76), shared with EXP-018, EXP-020 and EXP-022 and the phrase writing of ADR-0025. The zero-shot runs of round 4: a second L40S rental on 2026-12-18, about 03:35 to 05:04 UTC (about 1.5 h, about $1.70). See the [cost log](../COMPUTE.md#cost-log).
