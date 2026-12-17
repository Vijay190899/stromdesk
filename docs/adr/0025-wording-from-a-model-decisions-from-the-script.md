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
