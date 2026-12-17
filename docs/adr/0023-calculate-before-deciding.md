# ADR-0023: The agent writes its calculation down before it acts on the result

- **Status:** Accepted
- **Date:** 2026-12-16
- **Related:** issue #32, ADR-0021, ADR-0022, EXP-014, EXP-016, EXP-017, EXP-019

## Context

EXP-017 sorts every text failure of four SFT runs. All 123 come from a calculation: 55 wrong comparisons with a limit (meter reading against the last one, instalment against the minimum) and 68 wrong end dates. In 62 of the 68 the right answer was today's date plus the notice period: 46 times the model added wrongly (sometimes to an impossible date such as `2027-07-32`), 16 times it took over the customer's date although it was too early. These contacts fail in 26 % of cases when the sum crosses a month end (54 of 204) and in 11 % when it does not (8 of 76).

The demonstrations of ADR-0021 compute these values in code and show only the outcome. The agent's turn begins with the verdict ("that is too low") or with the write call, so the model has to settle the result before any number behind it is written. The end date appears directly as a tool argument.

## Options

| Option | For | Against |
|---|---|---|
| More demonstrations of the same kind | No new code | The order of the turn stays wrong; the count of comparison failures swings from 3 to 27 between runs on equal amounts of data |
| A calculator tool, or tools that check the limits | Reliable arithmetic; what a product would also do | Changes the tools of benchmark v0.1, and with it every earlier number |
| The model's thinking mode | Built in | Long and free-form; the evaluation protocol keeps it off for every model |
| Say the calculation to the customer | No hidden text | Unsuitable by phone; the policy asks only for the result |
| **A short working note next to the tool call** | Numbers come first; tools, scoring and benchmark unchanged; readable in the transcript | Longer turns; a model can still write a wrong number |

## Decision

1. Every turn that depends on a calculation starts with a note in plain text, followed by the tool call (`stromdesk.working`). The environment already keeps text next to a tool call in the chat history and does not pass it to the customer.
2. The note holds the operands, each intermediate result and the comparison, in that order. Adding days to a date writes out every step over a month end.
3. The notation is the same in German and English.
4. The text of a closing turn is spoken. A refusal therefore goes out through `reply_to_customer` with the note beside it, asks whether there is anything else, and the contact is closed one turn later.
5. Notes are an option of the demonstrator (`notes=True`, `make_dataset.py --notes`). Without it the earlier data sets are rebuilt unchanged (demo-v1: same sha256).

## Consequences

- About 40 more trained tokens per conversation on average, and one more turn in refusals. Decision turns take longer, which matters by voice; the latency is measured in stage 6.
- The notes make a wrong decision traceable: the transcript shows whether the arithmetic or the rule failed.
- GRPO (stage 5) starts from a model that can be rewarded for its result while the calculation stays visible.
- The zero-shot baselines are not told to write notes. They are free to, since any text next to a tool call is allowed.

## Confirmation

Confirmed by [EXP-019](../experiments/EXP-019-calculate-before-deciding.md) (2026-12-17): calculation failures as text fall from 36 and 30 per run to 1, 3 and 1; voice gains 3.7 points [2.0, 5.5].
