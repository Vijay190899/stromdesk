# ADR-0022: Voice training data from a demonstrator that only hears the transcript

- **Status:** Accepted
- **Date:** 2026-12-15
- **Related:** issue #32, ADR-0018, ADR-0021, EXP-014, EXP-015, EXP-016

## Context

The SFT model of EXP-014 was trained on clean text. By voice it copies what it hears, does not restore the fixed format of a customer number, and ends the call after one failed identity check. EXP-015 shows that a careful agent could solve 90.2 % of the voice tasks against the model's 72.8 %. The demonstrator of ADR-0021 takes the caller's details from the task; over the voice channel that would be hidden knowledge, the very thing ADR-0021 rules out.

## Options

| Option | For | Against |
|---|---|---|
| Corrupt the text data with artificial errors | Cheap, no audio | Guesses at the errors; misses the recogniser's real habits, such as `48.809 und 80` |
| Rejection sampling over the voice channel with the SFT model | Model-written, varied | The model never asks again, so there is nothing to select |
| **Demonstrator over the real voice channel, identifying the caller from the transcript** | Real recogniser errors; shows reading, restoring formats and asking again | Needs a transcript reader; about an hour of audio work per 2,000 calls |

## Decision

1. The demonstrator plays train tasks over the voice channel of ADR-0018. It identifies the caller from the transcripts alone and asks again up to twice (`run_by_ear`).
2. Episodes in which a value of the request is lost are dropped (`misheard_request`). Training on them would teach the model to invent the true value. Numbers that the recogniser only wrote oddly are kept, with the correct value as the target.
3. The training set has the same size as demo-v1 (3,000 conversations, one epoch, same settings): 1,000 text and 2,000 voice. A difference in the result then comes from the data mix, not from more training.

## Consequences

- The kept voice episodes are the recoverable ones. The model sees no example of what to do when a request value is lost, because v0.1 offers no way to recover it.
- The target values in repaired cases come from the task. The repair rules define which cases are readable; they were found on dev transcripts and describe the recogniser's number format, not single tasks.
- Rejection sampling stays open in issue #32. It becomes useful once the model asks again by itself.

## Confirmation

EXP-016: voice pass@1 on quick dev rises (paired 95 % interval above zero), and text pass@1 on full dev does not fall by more than 2 points (lower end of the paired interval).

**Outcome (2026-12-15):** voice +10.0 points [+7.0, +13.2], met; text −1.8 points [−2.9, −0.8], not met. The method of this ADR stays; the text loss is examined in [EXP-017](../experiments/EXP-017-sft-training-variance.md).

**Update (2026-12-16):** the text loss did not repeat with a second seed. Over two runs each, voice +11.3 points [+8.6, +14.2], text −0.5 [−1.4, +0.4] ([EXP-017](../experiments/EXP-017-sft-training-variance.md)).
