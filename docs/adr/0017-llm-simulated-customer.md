# ADR-0017: The LLM-simulated customer

- **Status:** Accepted for the design; the customer model is not yet chosen (EXP-010)
- **Date:** 2026-12-14
- **Related:** ADR-0016, ADR-0020, EVAL_PROTOCOL (customer simulation), issue #19, EXP-008, EXP-010

## Context

The scripted customer recognises what the agent asks for with keyword patterns. That is right for training (deterministic, cheap) but too narrow for benchmark numbers: an agent that asks in an unusual way ("Could you confirm the number on your last letter from us?") gets "what do you mean?", and every caller of one task speaks the same words. EVAL_PROTOCOL therefore asks for a pinned language model as the customer for reported numbers, with three seeds, and the scripted number next to it.

A model customer brings its own failures: it may reveal facts it should not know (the real birth date of a caller who misremembers it), invent values, answer in the wrong language, or hang up before the agent is done. These must be measured, not assumed away.

The evaluation harness runs 500 episodes in lockstep and batches the agent's turns (EXP-008). One model call per customer answer would undo that.

## Options considered

| Option | Pros | Cons |
|---|---|---|
| **Model writes every answer; opening, language switch and final goodbye stay scripted** | Training prompts and the C7 switch stay exactly as validated; the model only does what patterns cannot | The first customer message never varies |
| Model writes everything, including the opening | Most variety | The opening is also the training prompt row; C7 timing becomes unreliable |
| Paraphrase the scripted answers with a model | Facts stay exact | Still blind to questions the patterns miss, which is the main reason for a model customer |

For batching:

| Option | Pros | Cons |
|---|---|---|
| **A turn is a generator that yields customer requests** | The runner collects the requests of all episodes and makes one batched call; no threads | Episode code is a little less direct |
| One model call per customer answer | Simplest | 500 episodes × several answers, unbatched: hours instead of minutes |
| Threads that block on a shared batcher | No change to episode code | Hard to test; deadlock-prone; the inference engine is not thread-safe |

## Decision

- `LLMCustomer` (in `llm_customer.py`) has the scripted customer's interface. Its system prompt is a fact sheet in the customer's current language: who they are, what they know, what they want, and three rules (use only these facts, say you do not know anything else, write [END] when done). In C2 the caller is told whose contract it is; in C6 the sheet says the caller does not know the customer ID; in C1 it holds the misremembered birth date. The true values are never in the prompt.
- The opening message, the C7 switch request and the goodbye after 12 model replies are scripted.
- The customer does not call a model itself. `request()` returns the chat and a sampling seed derived from task seed, simulator seed and reply number; `receive()` cleans the text and ends the call on [END]. `env.turn_steps` yields these requests; `evaluate.run_batch` answers them in one batched call per round.
- Decoding: temperature 0.7, three simulator seeds (0, 1, 2), results averaged, thinking off.
- `audit()` reports leaked values (true birth date in C1, a customer ID the caller cannot know) and invented dates and numbers. `scripts/benchmark/check_llm_customer.py` measures, with the oracle as agent: oracle pass@1, how often the customer answers what was asked with the right value, language, leaks and inventions, against the scripted customer as reference.
- The scripted customer stays the default for training and for every run that does not ask for the model customer.

## Consequences

- The customer model is chosen by a validation run, not here. On the workstation only one model fits on the GPU, so validation uses Qwen3.5-2B as the customer with the oracle (no GPU) as agent. Benchmark runs with a model customer and a model agent need both on one GPU, which means the rented GPU (COMPUTE).
- With the oracle as agent, the oracle pass rate is a weak check: the oracle acts on hidden facts and ignores what the customer says, so a customer that only says "okay" still passes. The answer rate, language and leak checks carry the validation.
- A model customer makes results depend on its model and revision; both are recorded in every result file.

## Validation

EXP-010 ran the check with Qwen3.5-2B as the customer. The machinery worked: batching, seeds, the scripted switch, no leaks, every reply in the right language. The model did not. With the oracle asking, it gave the right customer number in 76 % and the right birth date in 68 % of cases on unseen dev tasks; the scripted customer gives 94 % and 91 %. A revised prompt removed most role swaps but did not raise these rates. Qwen3.5-2B is rejected as the customer model.

A customer model is accepted when, on dev tasks 100–299 with simulator seeds 0, 1 and 2 and the oracle as agent:

| Check | Threshold |
|---|---|
| Answer rate for each identity value asked | at least the scripted rate minus 5 points |
| Replies in the language the caller speaks | ≥ 98 % |
| Episodes with a leaked value | 0 |
| Episodes with an invented value | ≤ 1 % |
| Oracle pass@1 | 100 % |

Until a model passes, benchmark numbers use the scripted customer and say so (EVAL_PROTOCOL). Benchmark v0.1 was tagged with the scripted customer; the model customer is planned for v0.2 ([ADR-0020](0020-v0-1-with-scripted-customer.md)).
