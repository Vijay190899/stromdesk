# Reward audit

How the reward could be gamed, what was tried, and what was changed. Re-run at every benchmark version. Results: [`floors.json`](results/stage1/floors.json); code: [`floors.py`](../src/stromdesk/floors.py), [`measure_floors.py`](../scripts/stage1/measure_floors.py).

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

## Open items

- A random agent that reuses IDs it has seen in tool results or the customer's messages would be a stronger random floor (benchmark v0.2).
- Pattern checks can be fooled by wording: for example, a reply that mentions "AI" only in a denial ("I am not an AI") passes the P1 pattern. Text-check misses are tracked as benchmark errors; an adversarial wording test set is planned for stage 2.
- Re-run this audit on samples of high-reward episodes from every GRPO run (stage 5): reading what the model actually does is the only way to find hacks nobody thought of.
