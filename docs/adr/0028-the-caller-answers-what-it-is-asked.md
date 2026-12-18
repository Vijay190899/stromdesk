# ADR-0028: In v0.2 the caller answers what it is asked, not what is mentioned

- **Status:** Accepted
- **Date:** 2026-12-18
- **Related:** ADR-0026, EXP-021, `src/stromdesk/v02/customer.py`

## Context

The scripted caller of v0.2 reads the agent's messages with patterns. demo-v3 was trained on the short messages of the v0.1 demonstrator, and its contacts look natural. The untrained Qwen3.5-9B writes long, polite messages, and reading 25 of its failures (EXP-021, round 4) showed four ways in which the caller misreads them:

1. **A question asking leave to go ahead gets "Pardon?"** ("Soll ich die Kündigung jetzt durchführen?", "Would you like me to record this reading?", "Möchten Sie, dass ich Sie an einen Kollegen weiterleite?"). The caller only understood "Is that right?" and offers with the number it wanted. After two "Pardon?", the next question it does not recognise ends the call. The polite agent loses the caller.
2. **A detail that is only mentioned is given again.** "Ich habe Ihre Kundennummer K-1234567 verifiziert." made the caller read out its customer number, and the agent and caller then looped until the turn limit.
3. **Two addresses in a statement are read as "which contract?"**, and "Um welchen Zeitraum handelt es sich?" matched the pattern "um welche". The caller named its street again and again.
4. **A caller who wants a new surname does not know it.** Asked "What is your new surname?", it gives its present name.

None of these decided a result among the 25 failures read: in each, the agent's own mistake did. But they punish exactly the behaviour a good agent should show (asking before acting, summarising what it knows), and in long contacts they waste turns.

## Options considered

1. **Leave the caller as it is and report "the caller did not understand" next to every score**, as now. The report shows the problem without removing it, and the number is mostly driven by the agent's own unclear questions, so it cannot separate the two.
2. **A model as the caller** for all v0.2 runs. EXP-018 did this for v0.1. It costs a GPU for every evaluation and makes the benchmark depend on that model, and training would no longer be reproducible on the workstation.
3. **Teach the scripted caller these cases**, keeping it deterministic and checked by the reference agent, the floors and a replay of saved runs.

## Decision

Option 3:

- **Offers.** A yes-or-no question asking leave to go ahead is answered with two new answers, "go ahead" and "hold off", in every phrase pool, with different sentences in train, dev and the private test pool:
  - a handover offer: yes for a caller whose request needs a human, or who insists; otherwise no;
  - supply at a new address, for a caller who is not moving: no;
  - anything else: yes, unless the caller has given up every request (declined the alternative, or insisted until it was settled). Then the answer is no.
  An either-or question ("Soll ich kündigen, oder möchten Sie etwas anderes?") is not an offer. At most three offers per contact are answered, so a loop of offers still ends. "Is that right?" gets the same "no" from a caller who has given up, instead of "correct".
- **Mentions.** Customer number, date of birth, meter number, name, postcode and the old IBAN's last digits count as asked for only if one sentence that names them asks for them:
  - a sentence that contains the caller's own value ("your customer number K-1234567") asks for nothing;
  - a statement that refers to what was said ("danke", "bereits", "verified", "you mentioned") asks for nothing, unless it also makes a request ("bitte", "could you", "I need").
- **Which contract.** Listing two addresses counts as the question only in a message that asks something other than "anything else?". "Um welche" counts only as "Um welche(n) geht es?".
- **Open questions.** "Was möchten Sie tun?" or "How can I help?" brings the caller's request up again, like a question that names it.
- **New surname: not changed.** The tasks have no new surname to give, and the request needs a human anyway (the reference agent hands over without asking). The caller keeps answering with its present name.

## Consequences

- The reference agent still solves every task of 20,000 train, 1,000 dev and 1,000 test, and its conversations are word for word the same (checked on 3,000 train and 1,000 dev tasks). All 20 floors and flawed agents score exactly as before (REWARD_AUDIT).
- The saved round-4 runs, played back on the new caller (`scripts/eval/replay_transcripts.py`), leave the saved path in 21 of 500 contacts of demo-v3, 129 of the untrained 2B and 193 of the untrained 9B. Only these contacts can score differently, and their new score needs the model again, so all three models run once more (EXP-021, round 5). Every contact that stays on the saved path keeps its reward.
- Because the reference agent's conversations do not change, training data made from them is unaffected.
- A caller that agrees to every offer could be steered: an agent that offers the wrong action and does it after "yes" still fails the state gate, because the goal, not the caller's consent, decides.
