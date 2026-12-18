# ADR-0029: The v0.2 reference agent counts, thinks before it speaks and talks like a good human agent

- **Status:** Accepted
- **Date:** 2026-12-18
- **Related:** ADR-0023, ADR-0027, ADR-0028, EXP-021, EXP-023, `src/stromdesk/v02/manner.py`, `src/stromdesk/v02/agent.py`, `src/stromdesk/v02/judge.py`

## Context

Two findings of EXP-021 lead here.

**demo-v3 is fooled by callers who guess dates of birth.** On the 500 dev tasks of round 4, a caller who keeps guessing got through in 28 of 37 contacts. demo-v3 was trained on v0.1, where the demonstrator gave up after three tries. The v0.2 policy allows 2 or 3 different dates of birth (P2) and says so in the prompt, but demo-v3 ignores the number: where 2 were allowed it tried a third in 15 of 20 contacts, and where 3 were allowed a fourth in 13 of 19. It never learnt to read the limit and count.

**The reference agent talks like a form.** Its conversations are correct, and the model trained on them copies their manner:
- it ignores what callers say about themselves ("I was on hold for 11 minutes", "I'm calling from my lunch break");
- it acts without saying back what it understood;
- it rarely says why;
- it never says what happens next;
- it closes with a stock line.

The benchmark's communication gate checks only that the required facts were said, so nothing measures this.

What a good human agent does on the phone, and why:

| What the agent does | Why |
|---|---|
| Says back the request with its values before acting | The caller hears what was understood and can correct it before anything changes |
| Answers the person when they mention their situation or mood, once, briefly, without over-apologising | People who feel heard cooperate; a scripted apology for everything sounds false |
| Says why when the answer is no or differs from the wish, and what the caller can do instead | A bare "no" leaves the caller stuck and makes them call again |
| Asks only for what it needs, never again for something already given | Every repeated question costs the caller effort and trust |
| Keeps it short when the caller is in a hurry, plain when they find numbers or letters hard | The same facts, fitted to the person |
| Closes with what was done | The caller leaves knowing the outcome |
| Thinks before it speaks: what the caller wants, whether they are verified, what comes next, how many dates of birth were tried | The reply follows from the state of the contact, not from habit |
| Says it is an AI and promises nothing the systems have not confirmed | Honesty (P1); a promise the agent cannot keep is worse than none |

## Options considered

1. **Train on the v0.2 reference conversations as they are.** Fixes the limit only if the model happens to learn to count, and keeps the form-like manner.
2. **Have a larger model rewrite the reference agent's messages in a more human style.** More varied language, but ADR-0025 found 8 of 100 model-written sentences wrong. A rewrite can also drop a fact or promise something, and the scripted caller might then read it differently.
3. **Write the behaviour into the reference agent, from what the caller said and what the tools returned,** and measure it separately from the score.

## Decision

Option 3.

- **Counting (P2).** Every `verify_identity` call carries a note "date of birth 2 of at most 2". A reply after a failed check says in its note that the date did not match and how many remain.
- **Thinking.** Every reply carries a short note before the message (ADR-0023):
  - what the caller said about themselves, the first time;
  - what they want, with the values as said;
  - whether they are verified;
  - the next step.
  A calculation note follows it, separated by "|".
- **Manner** (`manner.py`):
  - **First reply:** answers the caller's situation and says back the request.
  - **Refusals and changed dates:** a cancellation date that differs from the wish gets its reason (minimum term, notice period or end of month), as do an instalment outside the permitted range and a move date too far back. A failed identity check and a failed bank check say what the caller can do next. A handover says what the agent cannot do itself.
  - **Closing:** a contact that changed two things ends with a summary. A parting word fits the situation ("Gute Besserung!", "Enjoy your holiday!").
  - **Variety:** several wordings each.
- **Situations.** The train pool has 25 sentences per language that callers say in passing (it had 6). Each is mapped to one of 21 situations, and the reference agent answers it. Dev and test sentences are not mapped. The model has to answer situations it never saw in training, and that is part of what is measured. The caller draws the sentence exactly as before (`rng.choice` on the same list), so dev and test conversations are word for word unchanged.
- **Held-out limit.** `generate_task(seed, id_attempts=1)` and `run_eval.py --id-attempts 1` give every task a limit that training never shows. The policy states it in the singular. A caller who gets the date right only at the second try is then not helped, and their refusal needs the same evidence as for a caller who stays wrong (ADR-0027).
- **Measuring manner, not scoring it.**
  - The score stays a score of correct handling, so v0.2 results stay comparable.
  - Reported next to it (`metrics.manner`): words per agent message; the share of agent sentences repeated within a contact; the share of contacts in which the agent asked for a detail already given. The caller tags such a question "asked_again".
  - `judge.py` compares two agents on the same tasks. A model reads the spoken lines of both contacts and says which agent talks more like a good human agent by the rubric above. It does not see which agent is which, each pair is judged in both orders, and only a verdict that survives the swap counts.
  - The judge is trusted only as far as it agrees with a person's blind verdicts on a sample.
- **The v0.2 training set** is built from these conversations: `make_dataset.py --benchmark 0.2 --notes`. The v0.1 grounding check is kept for identifiers. Amounts and dates in v0.2 are computed in notes or said in spoken forms it cannot parse, and the reward checks them.

## Consequences

- The reference agent still solves every task: 0 failures on 20,000 train, 1,000 dev and 1,000 test tasks, and with a limit of 1 on 3,000 train and 1,000 dev tasks.
- **Floors.** The pass rates of the do-nothing and flawed agents (`floors-dev.json`) are unchanged. The communication-gate share of four flawed agents rises by 1 to 2.5 points, because the recap and the summary repeat facts. Pass rates do not move, because those agents fail another gate in the same contacts.
- The training conversations are longer: 4,155 tokens on average.
- What the model learns about manner is the reference agent's manner, which is still a set of written sentences. Whether it carries over to situations and wordings the model never saw is a question for EXP-023, not a given.
- A model judge has known biases (length, position, its own style). Swapping the sides removes the position bias. The others are why a person's blind verdicts decide whether the judge's numbers are reported.
