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
