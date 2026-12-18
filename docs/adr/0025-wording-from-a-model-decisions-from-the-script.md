# ADR-0025: In v0.2 a model writes the caller's wording in advance, the script decides what is said

- **Status:** Proposed (accepted when the sample check in *Confirmation* passes)
- **Date:** 2026-12-17
- **Related:** ADR-0017, ADR-0024 (changes two of its points), EXP-018, EXP-020, issues #19, #33

## Context

ADR-0024 planned headline numbers with a caller played live by a model, as in EXP-018. Two results speak against it:

- **The live caller changes the task (EXP-018).** Told that a reading is too low, it made up a "corrected" one; told that an instalment is not permitted, it insisted or gave in as it liked. In v0.1 that cost 28 of 3,000 contacts and could be listed separately. In v0.2 the caller's decision (accept, decline, insist, correct, admit) determines the target state, so every improvised decision would be a wrongly scored contact.
- **What the trained model really depends on is wording (EXP-020).** Sentences it has not seen cost about 4 points, unseen names, prices and calculations nothing. The training caller has 2 to 8 sentences per situation.

## Options considered

1. **Live model caller** with a fact sheet, as in ADR-0017. Reacts to anything the agent says. Improvises decisions, needs a second model on the GPU in every training step, and is not reproducible to the letter.
2. **Live rewording:** the script decides, a model rewords each reply, a check compares the values. Keeps decisions intact, but still needs the second model during training.
3. **Rewording in advance:** a larger model writes many sentences per situation with the placeholders left open. They are checked once, stored in the repository and drawn by the script.

## Decision

Option 3 for **training**. [`make_phrases.py`](../../scripts/benchmark/make_phrases.py) asks Qwen3.5-35B-A3B for sentences in ten styles per situation and language. A sentence is kept only if it has exactly the required placeholders and no other digit, is in the right language, is judged by the model to say what the situation demands and nothing else, and is not close to a sentence of dev or test. The result is `pools/train_more.json`.

**Dev and test stay hand-written** and are never shown to the writing model. A model trained on thousands of generated sentences is therefore still measured on sentences by another author.

Changed against ADR-0024:

- Headline numbers of v0.2 use the scripted caller. Contacts in which the script did not understand the agent's question are counted and reported, because that is where a script can be unfair.
- The acceptance check of a model customer is no longer a condition for v0.2. The live caller accepted in EXP-018 remains as a second test on v0.1 tasks, where its decisions matter less.

## Consequences

- The caller stays deterministic: the same seed gives the same contact, in training and in evaluation, without a second model on the GPU.
- The caller does not react to the content of unusual agent replies. This is a real limit and is stated in the specification.
- Generated sentences carry the writing model's habits, and Qwen writes for a Qwen agent. The hand-written dev and test sentences show whether that matters.

## Confirmation

| Check | Requirement |
|---|---|
| Random sample of 300 kept sentences, read by hand | at most 2 % say something else than the situation demands |
| Every situation | at least 10 sentences per language |
| Similarity (5-character shingles, Jaccard) to dev and test | below 0.4 for every sentence |
| Reference agent on train tasks with the larger pool | 100 % of 20,000 |

## First attempt, 2026-12-18: not confirmed

Qwen3.5-35B-A3B (GPTQ-Int4, revision `3af5ca29`) wrote 31,505 different sentences in 4,140 requests; its judge passed 15,946. The filter kept 5,085: at most 40 per situation, none closer than 0.4 to a sentence of dev or of the private test pool (185 dropped for that). All situations but one reached 10 sentences per language; the judge rejected every German `a_verify` line (239).

A first attempt had a bug in the prompt: for situations without placeholders it said "placeholders: none", and the model wrote the word "none" into the lines. That run was discarded before anything was read.

**Reading by hand failed the requirement.** Of the first 100 sentences of the random sample, 8 are wrong, so the error rate is about 4–15 % and certainly above 2 %. The other 200 were not read, because they cannot change the outcome.

| Kind | Count | Examples |
|---|---|---|
| Grammar breaks when the placeholder is filled | 4 | "when I looked on {on_day}" gives "on on 5 March"; "mein {rel}" gives "mein ein Familienmitglied" |
| Says something else than the situation | 4 | "I'd like to speak to a human" (the situation is a *question* whether it is a person); a greeting that sounds like the agent ("was darf es heute sein?"); "ich bleibe, wo ich bin" when declining supply at the new address; "my date of birth is {birth}" from someone calling for another person |

The judge, the same model with a yes/no question, let all eight through. The sentences are not used. Next: rules for the grammar cases (a preposition before `{on_day}` and `{as_of}`, an article or possessive before `{rel}`), a judge that is asked what the agent would have to do after the sentence instead of whether it fits, and a new sample of 300.
