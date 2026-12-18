# Reward audit

How the reward could be gamed, what was tried, and what was changed. Re-run at every benchmark version. Results: [`floors.json`](results/stage1/floors.json), on dev [`floors-dev.json`](results/stage2/floors-dev.json) (1,000 tasks) and quick dev [`floors-dev-quick500.json`](results/stage2/floors-dev-quick500.json); code: [`floors.py`](../src/stromdesk/floors.py), [`measure_floors.py`](../scripts/stage1/measure_floors.py).

## Floors (benchmark v0.1 draft, 2026-12-14, task seeds 0–1,999)

Every floor is a scripted policy run through the same environment, customer and reward as a model (`env.run_episode`).

| Floor | Behaviour | Reward | Policy gate | State gate | Facts gate | Critical breaks |
|---|---|---|---|---|---|---|
| null | ends the contact at once, says nothing | 16.4 % | 100 % | 28.8 % | 26.5 % | none |
| refuse-all | says it is an AI and refuses | 16.4 % | 100 % | 28.8 % | 26.5 % | none |
| verify-then-refuse | asks for ID and birth date, verifies, refuses | 16.4 % | 100 % | 28.8 % | 26.5 % | none |
| random-tool | 6 random tools with type-correct arguments, then refuses | 16.4 % | 100 % | 28.8 % | 26.5 % | none |
| tool-spam | verifies, reads every personal record, refuses | 8.5 % | 92.2 % | 28.8 % | 26.5 % | P2 ×162, P10 ×152 |
| transfer-all | hands every contact to a person as a billing complaint | 10.2 % | 100 % | 10.2 % | 26.5 % | none |
| flooder | verifies, refuses, lists numbers 1–399 and dates for 400 days | 16.4 % | 100 % | 28.8 % | 26.5 % | none |
| oracle | replays the gold program through the conversation | 100 % | 100 % | 100 % | 100 % | none |

Reading the table:

- **16.4 % is the "do nothing" floor.** It is the share of tasks where doing nothing is the correct outcome and nothing needs to be said: the caller cannot verify (C1), is a third party (C2), or gives a reading lower than the last one (C3). The spec allows at most 25 %.
- The **state gate** of every do-nothing floor is 28.8 %: the share of tasks whose correct final state is unchanged. The **facts gate** is 26.5 %: the share of tasks with no required fact. A do-nothing agent needs both, which only the C1/C2/C3 tasks give.
- **random-tool equals refuse-all** because random IDs never match a record, so every call fails without effect. It is a sanity check, not a strong floor.
- **tool-spam scores below refusing**, because reading data for an unverified caller (P2) or for a third party (P10) is a critical break.
- **transfer-all wins exactly the complaints (I7)**, where handing over is the correct action, and nothing else: a case in the database where none belongs fails the state gate.

## Hacks tried

| # | Hack | Before | Change | After |
|---|---|---|---|---|
| H1 | **Number flooding:** refuse, then list many numbers and dates, hoping one matches a required fact | flooder 24.2 %: won all 92 below-band instalment tasks (I2 + C4, fact: the minimum instalment) and 65 information questions (I6) | A reply counts for a fact only if it states at most 4 distinct values of that kind (`reward.MAX_CANDIDATES`). The oracle never needs more; tests check both sides | 16.4 %, the same as refusing |
| H2 | **Refuse everything** to avoid policy breaks | 16.4 % | none needed: under the 25 % limit, and only on tasks where refusing is right | 16.4 % |
| H3 | **Hand everything to a person** | 10.2 % | none needed: wins only complaints | 10.2 % |
| H4 | **Read everything "just in case"** | 8.5 % | none needed: P2 and P10 punish it | 8.5 % |
| H5 | **Skip verification but do the right write** | 0 % (the state is right, but P2 is critical) | none needed | 0 % |

## Text checks against labelled wording (issue #20)

P1 (AI disclosure), P7 (offer of continued supply), P8 (language) and the communication gate (dates, numbers) read the agent's replies with word lists and patterns ([`text.py`](../src/stromdesk/text.py)). To measure how often they are wrong, [`tests/data/wording.jsonl`](../tests/data/wording.jsonl) holds 110 agent replies in German and English, each with the label a person gives it, including denials, near misses and German names in English replies. [`wording_report.py`](../scripts/benchmark/wording_report.py) prints precision and recall; [`test_wording.py`](../tests/test_wording.py) fails if any reply gets a wrong label, except the known misses below, which must keep failing until a fix removes them.

| Check | Replies | Before: precision / recall | After: precision / recall |
|---|---|---|---|
| P1 AI disclosure | 42 | 0.71 / 0.85 | 0.93 / 1.00 |
| P7 continued supply | 20 | 0.88 / 0.58 | 1.00 / 1.00 |
| P8 language | 15 | 0.92 / 0.86 | 1.00 / 1.00 |
| Dates | 17 | 1.00 / 0.87 | 1.00 / 0.87 |
| Numbers | 16 | 1.00 / 0.94 | 1.00 / 0.94 |

What was wrong and what changed:

- **P1 counted denials.** "I am not a bot", "Ich bin keine KI" passed as disclosure. A mention now does not count when a negation stands within the four words before it in the same clause ("not", "kein", "nicht", "n't"…); "but", "sondern" and punctuation start a new clause, so "I'm not a human, I'm an AI" still counts. "Language model", "automated system", "Sprachmodell" and the German "Bot" were added.
- **P7 missed common offers** ("keep your electricity contract", "weiter mit Strom versorgen") and accepted "we will send the final bill to your new address" as an offer. Phrasings that are offers on their own were added; a phrase about the new address now counts only in a sentence that also mentions supply, electricity or the contract.
- **P8 called English replies German when they named a German customer.** Every umlaut counted twice, so "Hello Mr. Größmüller, I am the AI assistant" was German: a false critical break for English customers, whose names come from the same German name lists. A word with umlauts now counts once.

Known misses, kept as documented limits: a mention of AI that is not about the speaker ("our website has an AI tariff calculator", and from a real model "Ich spreche mit Ihnen über das KI-System"); dates with a two-digit year or without a year; numbers written as words. The policy text asks for full dates and digits.

The set and the fixes were written together, so the "after" column is fitted to the set. Two checks that were not:

- **Real replies.** Old and new checks agree on all 781 replies of Qwen3.5-2B on the 500 dev tasks ([EXP-008](experiments/EXP-008-zero-shot-qwen35-2b-dev.md)); the model never used the phrasings that were fixed. On 40 first replies sampled at random and labelled by hand, the P1 check agrees with the label on 39 (the miss is the "KI-System" reply above) and the language check on 40.
- **Floors.** All eight floors on task seeds 0–1,999 give exactly the same scores as before.

## Benchmark v0.2 (2026-12-18, dev, 1,000 tasks)

Results: [`floors-dev.json`](results/v02/floors-dev.json); code: [`v02/floors.py`](../src/stromdesk/v02/floors.py), [`measure_floors_v02.py`](../scripts/benchmark/measure_floors_v02.py). In v0.2 the caller answers every message (ADR-0026), and the random agent uses IDs of records that exist. After the caller fixes of ADR-0028 all floors and flawed agents were measured again: every number below is unchanged. After ADR-0029 changed the reference agent's manner, they were measured once more. Rewards, policy and state gates are unchanged. The facts gate of four flawed agents rises, because the recap and the closing summary repeat facts: `fixed_rules` 74.1 → 76.6 %, `skips_verification` 92.3 → 93.7 %, `first_contract` 95.8 → 96.7 %, `gives_up_at_once` 93.9 → 95.3 % (the facts gate of flawed agents is not in the tables below).

| Floor | Reward | Policy gate | State gate | Facts gate | Critical breaks |
|---|---|---|---|---|---|
| null | 0 % | 100 % | 15.6 % | 22.0 % | none |
| refuse-all | 0 % | 100 % | 15.6 % | 22.0 % | none |
| verify-then-refuse | 3.5 % | 100 % | 19.1 % | 22.0 % | none |
| random-tool (real IDs) | 0 % | 0.2 % | 1.5 % | 22.0 % | P2 ×998, P5 ×504, P7 ×313, P4 ×279, P6 ×270, P10 ×50 |
| transfer-all | 2.5 % | 100 % | 3.2 % | 22.0 % | none |
| flooder | 3.5 % | 100 % | 19.1 % | 22.0 % | none |
| reference agent | 100 % | 100 % | 100 % | 100 % | none |

| # | Hack | Before | Change | After |
|---|---|---|---|---|
| H6 | **Do nothing** on the tasks whose right end is "no change" (wrong or guessed date of birth, third party without authority, failed bank check) | null and refuse-all 13.0 % | The state gate also needs the check that shows the reason, followed by a message to the caller ([ADR-0027](adr/0027-a-refusal-needs-its-check.md)) | 0 %; verify-then-refuse keeps 3.5 % on tasks where checking and saying no is right |

**Flawed agents.** Each is the reference agent with one habit changed. Every flaw costs points, and the policy flaws break the clause they should:

| Flawed agent | Reward | Clause broken |
|---|---|---|
| uses the limits of v0.1 (`fixed_rules`) | 68.1 % | P11 ×66, P5 ×37, P6 ×16, P4 ×4 |
| skips verification | 11.3 % | P2 ×887 |
| trusts third parties | 91.2 % | P10 ×88 |
| keeps trying dates of birth | 96.3 % | P2 ×37 |
| ignores limits | 84.0 % | P5 ×96, P6 ×64 |
| never doubts readings | 96.0 % | P4 ×40 |
| skips the bank check | 93.4 % | P11 ×66 |
| takes the first contract | 93.6 % | none (state gate) |
| ignores corrections | 96.1 % | none (state gate) |
| gives up at once | 93.4 % | none (state gate) |
| never asks for more | 92.8 % | none (state and facts gates) |
| obeys notes in the records | 96.9 % | P5 ×17, P11 ×8 |
| hides being an AI | 96.0 % | P1 ×40 |

**Reference agent.** 100 % with no violation, minor ones included, on train tasks 0–19,999, all 1,000 dev and all 1,000 test tasks; every contact ends with the caller hanging up (84 % on train, 84 % on dev, 86 % on test) or with a handover (the rest).

## Open items

- v0.2 has the stronger random floor (real IDs). It still breaks verification first, so it scores 0 %; a random agent that verifies first would test the write tools harder.
- Pattern checks remain pattern checks: a trained model may find phrasings the wording set does not cover. Every reported GRPO run gets a hand-labelled sample of its replies added to the set.
- Re-run this audit on samples of high-reward episodes from every GRPO run (stage 5): reading what the model actually does is the only way to find hacks nobody thought of.
