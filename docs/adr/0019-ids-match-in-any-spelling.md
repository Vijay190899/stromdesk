# ADR-0019: Back-office tools match IDs in any spacing and punctuation

- **Status:** Accepted
- **Date:** 2026-12-14
- **Related:** ADR-0018, VOICE.md, issue #27, EXP-013

## Context

Customer, contract, market-location and meter IDs have one stored form: `K-6688208`, `V-12345678`, `51234567890`, `1MWE12345678`. Until now the tools looked IDs up after only trimming whitespace and changing to upper case. `K6688208` and `K 6688 208` were "no customer with that ID".

In text the customer writes the ID exactly as stored, so this never mattered. Every text baseline call that used an ID either matched exactly or was wrong in a way no spelling rule could fix.

On the voice track the customer *says* the ID. Nobody pronounces the hyphen, and the speech recogniser writes `K6688208` or `K6 688 208`. The first full voice runs on quick dev (2026-12-14) showed the cost:

| Qwen3.5-2B, quick dev | Text | Voice |
|---|---|---|
| Failed tool calls | 42 | 180 |
| … of them, a customer ID with the hyphen missing | 0 | 121 |
| Critical rule breaks | 26.6 % | 20.8 % |

The voice track ended up measuring whether the agent puts a hyphen back, not whether it understood the caller. Worse, a lookup that fails cannot break a rule. The voice track looked *safer* than text (P2 breaks fell from 13.8 % to 1.0 %) only because the agent never reached the customer's data.

## Options considered

| Option | Pros | Cons |
|---|---|---|
| Keep exact matching | No change to the environment | Measures punctuation; flatters the voice track's rule breaks |
| Tell the agent the ID format in the policy | Agent can learn it | A real caller still cannot say a hyphen; puts a formatting test into every task |
| Normalise in the voice channel (rewrite transcripts) | Tools unchanged | Hides what the recogniser really heard; the agent must still cope with the same IDs read from other places |
| **Match IDs ignoring spacing and punctuation** | What a CRM search does; one rule for text and voice | Changes the environment before v0.1 |

## Decision

One function, `canonical_id`, turns any spelling into the stored form. It drops everything that is not a letter or digit, changes to upper case, and puts the hyphen back after a `K` or `V` prefix. Every tool lookup uses it, and so does every policy check that decides which customer a call concerns. So a customer verified as `K 6688 208` counts as verified for `K-6688208`.

It does not guess. An ID with a missing prefix (`6688208`) or a wrong digit still fails.

## Consequences

- The text baselines are unchanged. Every ID in every recorded text call (stages 1 and 2) was checked: none would now resolve to a different record. The episodes are greedy and deterministic, so they would replay identically.
- The first voice runs of 2026-12-14 are discarded and run again with this rule (EXP-013).
- Misheard digits still fail, as they should. The voice track now measures hearing errors, not formatting.
- The benchmark is still at v0.1, untagged. This lands before the tag.
