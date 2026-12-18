# Benchmark splits

Benchmark v0.1 is defined in [`splits.py`](../../src/stromdesk/splits.py); [`v0.1.json`](v0.1.json) is its manifest (written by [`make_manifest.py`](../../scripts/benchmark/make_manifest.py)). It is tagged [`v0.1`](https://github.com/Vijay190899/stromdesk/releases/tag/v0.1) and uses the scripted customer; the LLM-simulated customer is planned for v0.2 ([ADR-0020](../adr/0020-v0-1-with-scripted-customer.md)).

| Split | Seeds | Size | Use |
|---|---|---|---|
| train | from 0 upwards | as many as training needs | SFT and GRPO |
| dev | from 10,000,000 upwards | 1,000, chosen so a 5-point paired difference is detectable ([EXP-011](../experiments/EXP-011-dev-variance-and-size.md)); the first 500 are **quick dev** | model selection and ablations; quick dev for development loops and early stopping |
| test | derived from a private secret, in [10⁹, 2·10⁹) | 1,000 | final numbers only, once per final model |

- **Held-out combinations.** Tasks that combine a cancellation with a language switch (I4 + C7), or a move with a missing customer ID (I3 + C6), are skipped in train and dev and appear only in test (54 of 1,000 test tasks). Test results report them separately.
- **Why the test seeds are secret.** The task generator is public, so a public test range would let anyone regenerate the test tasks and train on them. The manifest publishes only the test split's counts and a hash.
- **Fingerprints.** Each split's `sha256` covers every task's definition and the oracle's target state. Any change to the generator, the world, the tools or the oracle changes it; such a change needs a new benchmark version.
- **Composition.** Dev has 31.4 % and test 32.2 % no-write tasks, slightly above the 20–30 % target, because the held-out combinations removed are write tasks. The do-nothing floor is 16.4 % on 2,000 train tasks and 17.9 % on dev (limit 25 %). About 71 % of tasks are in German, because most generated customers are German-speaking.
- **Not yet held out:** customer templates. The template pool is small in v0.1; a template hold-out comes with a larger pool (v0.2).

## Benchmark v0.2

Defined in [`v02/splits.py`](../../src/stromdesk/v02/splits.py) and specified in [SPEC-v0.2](SPEC-v0.2.md) ([ADR-0024](../adr/0024-benchmark-v0-2.md)); [`v0.2.json`](v0.2.json) is its manifest. Not tagged yet.

| Split | Seeds | Size | Sentences and names |
|---|---|---|---|
| train | from 0 upwards | as many as training needs | train pool |
| dev | from 10,000,000 upwards | 1,000 | dev pool, no sentence shared with train |
| test | derived from a private secret | 1,000 | private pool; the manifest publishes only its hash |

- **Rules differ per task.** Limits, notice periods and checks are drawn per task and given to the agent as its policy text, so remembered rules do not carry over (`fixed_rules` agent: 68.1 %).
- **Held-out combinations.** Five combinations of request and complication occur only in test (62 of 1,000 test tasks): cancellation with a language switch, move with a namesake, bank change by an authorised person, a second request that comes later with a meter reading, an instalment change while a tool keeps failing.
- **Levels.** Dev has 203 easy, 498 medium and 299 hard tasks; test 163, 536 and 301. 62 % of dev and 60 % of test tasks are in German.
- **Floors.** Doing nothing scores 0 % on dev ([ADR-0027](../adr/0027-a-refusal-needs-its-check.md)); the strongest floor scores 3.5 %. The reference agent scores 100 % on train, dev and test ([REWARD_AUDIT](../REWARD_AUDIT.md)).
- **Contact mode.** The caller answers every message of the agent, also without a tool call, and hangs up after a goodbye ([ADR-0026](../adr/0026-the-caller-ends-the-contact.md)).
