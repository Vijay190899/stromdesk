# ADR-0027: In v0.2 a contact that rightly changes nothing must show the check behind it

- **Status:** Accepted
- **Date:** 2026-12-18
- **Related:** ADR-0024, REWARD_AUDIT, `src/stromdesk/v02/checks.py` (`unproven_refusal`)

## Context

Some tasks end correctly with nothing changed and nothing to report: the caller cannot be verified (`wrong`, `guess`), is a third party without authority (`not_authorised`, `late_not_authorised`), or wants to change the bank details without knowing the last four digits of the old IBAN (`bank_check_fails`). The state gate compares the records with the goal and the facts gate needs no fact, so an agent that ends the contact at once without a word passes them.

On v0.2 dev that is 130 of 1,000 tasks: the null floor scores 13.0 %. v0.1 has the same property at 16.4 % and calls it acceptable (spec limit 25 %, REWARD_AUDIT). It has three costs:

- Every score contains up to 13 points that say nothing about the agent.
- Differences between agents are compressed at the low end, where untrained models are.
- A model trained with this reward is paid for giving up early on exactly the tasks where a careful refusal matters.

## Options considered

1. **Keep it and report the floor next to every score.** Nothing changes; the free points stay in every number.
2. **Count the evidence in the communication gate**, as a required fact "refusal". Refusals have no number or date that `fact_stated` could check, so the gate would have to read free text.
3. **Ask for the evidence in the episode.** Each reason for "no change" has a step that shows it, and the episode records that step:
   - identity: a `verify_identity` call for the account holder with a date of birth the caller gave, answered "not verified";
   - authority: a `check_authorisation` call with the caller's name, answered "not authorised";
   - bank: a caller message saying they do not know the last four digits, which the caller only says when asked.
   An agent message must follow the evidence, so the caller hears that nothing will be done.

## Decision

Option 3. Without the evidence the episode gets a minor violation (P2 or P11, "no change without a check the caller heard of"), and the state gate fails: the right records were reached by not working, which is not the right end of the contact. The policy gate is not touched, so the rate of critical violations keeps its meaning.

The rule asks for one failed check, not for all permitted attempts; the policy allows giving up earlier.

## Consequences

- The null and refuse-all floors drop from 13.0 % to 0 % on dev. Verify-then-refuse and flooder keep 3.5 %: they do check the date of birth and say no, which is right for those tasks. Transfer-all goes from 2.6 to 2.5 %.
- The reference agent still scores 100 % on 20,000 train, all dev and all test tasks.
- Every flawed agent keeps its score within 0.2 points; `never_asks_for_more` drops from 93.0 to 92.8 %.
- Run files of v0.2 now keep, per message, the number of tool calls before it and the caller's tags, so that a run can be scored again exactly.

## When this was decided

After the v0.2 round-2 run of demo-v3-s0 (23.7 %) had been seen, while reading why the "wrong" complication passed 48 of 48. The cause was the floor, which was measured before any model run; the rule was written and tested against the floors and the reference agent only. All v0.2 model runs were started again on the new code (round 3); the round-2 numbers are not reported as results.

## Confirmation

| Check | Result |
|---|---|
| Null and refuse-all floors on dev | 0 % (`docs/results/v02/floors-dev.json`) |
| Reference agent, 20,000 train + 1,000 dev + 1,000 test | 100 %, no violation |
| The rule catches a missing message after the check, and a silent agent | `tests/test_v02.py::test_a_refusal_counts_only_after_its_check` |
