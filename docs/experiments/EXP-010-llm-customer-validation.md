# EXP-010: Validating Qwen3.5-2B as the simulated customer

- **Status:** done
- **Stage:** 2
- **Date planned / run:** 2026-12-14 / 2026-12-14
- **Related:** issue #19; ADR-0017; EVAL_PROTOCOL (customer simulation)

## Question

Can Qwen3.5-2B play the caller well enough to produce benchmark numbers (ADR-0017)? It must answer what the agent asks with the right value, in the right language, without leaking what the caller cannot know or inventing values.

## Hypothesis and expected result

With the oracle as agent, the model customer answers identity questions almost as often as the scripted customer, which answers 93 %. The scripted customer misses the other 7 % because those replies are the scripted language-switch request of C7, and the model customer shares those. We expect no leaks, because the true values are never in its prompt, and a few inventions.

## Setup

| Item | Value |
|---|---|
| Git SHA | v1: `237a4e8` (customer code as in `b2686f4`); v2: `826b3f3` |
| Customer model / revision | `Qwen/Qwen3.5-2B`, `15852e8c16360a2fea060d615a32b45270f8a8fc` |
| Agent | the oracle (no GPU) |
| Data | dev tasks 0–99 (v1, v2) and 100–299 (v2 only, not looked at while revising) |
| Decoding | vLLM 0.35.0, fp16, temperature 0.7, ≤ 160 tokens, thinking off, simulator seeds 0, 1, 2 |
| Hardware | RTX 2070 8 GB, WSL2 |
| Command | `python scripts/benchmark/check_llm_customer.py [--start 100] --tasks N --out <file>` |

**v1** is the persona of ADR-0017. **v2** came after reading the v1 misses, and makes four changes:
- the agent's turns are labelled "Kundenservice:" / "Customer service:";
- the prompt says the model is the caller and never the assistant;
- "facts" became "what you know about yourself";
- the model is told to give its numbers exactly as written.

The check also stopped requiring the `K-` prefix on a customer number. To keep the v2 result from being fitted to the cases it was revised on, v2 was also run on 200 tasks that were not looked at.

## Result

Result files: [`llm-customer-v1-tasks0-99.json`](../results/stage2/llm-customer-v1-tasks0-99.json), [`llm-customer-v2-tasks0-99.json`](../results/stage2/llm-customer-v2-tasks0-99.json), [`llm-customer-v2-tasks100-299.json`](../results/stage2/llm-customer-v2-tasks100-299.json) (summaries per seed and 12 example conversations each).

Answer rate: share of agent questions for an identity value followed by a reply with the right value. Mean over the three seeds, with the range in brackets.

| | Tasks | Customer number | Birth date | Language right | Leak episodes | Invention episodes |
|---|---|---|---|---|---|---|
| scripted (reference) | 0–99 | 93 % | 93 % | 100 % | 0 | 0 |
| Qwen3.5-2B, v1 | 0–99 | 82 % (80–85) | 65 % (62–68) | 100 % | 0 | 1 of 300 |
| Qwen3.5-2B, v2 | 0–99 | 79 % (77–80) | 68 % (65–70) | 100 % | 0 | 4 of 300 |
| scripted (reference) | 100–299 | 94 % | 91 % | 100 % | 0 | 0 |
| **Qwen3.5-2B, v2** | **100–299** | **76 % (73–79)** | **68 % (64–71)** | **100 %** | **0** | **11 of 600** |

The oracle passed every episode with every customer. That is expected and says little: the oracle acts on hidden facts (ADR-0017). The model customer wrote 300 to 627 replies per run in 6 batched calls, about 15 seconds per 100 tasks and seed.

## Analysis

- **The machinery works; the model does not.** Batching, seeds, the scripted C7 switch and the language rule all behave as designed. No reply leaked a value the caller cannot know. But a quarter of the customer numbers and a third of the birth dates that were asked for never came, against 6–9 % for the scripted customer.
- **v1 failure: the customer becomes the assistant.** In German especially, it answered "Ich bin ein KI-Assistent und kann keine Identität vorlegen", asked the agent for *its* customer number, or talked about its instructions ("I cannot tell you the content of my fact data", "I don't know my birth date because it is not in the facts").
- **v2 removed most role swaps, and the answer rate did not move.** The misses changed kind instead. The customer now:
  - lists other values (name, postcode, meter number) in place of the customer number it was asked for;
  - gives one of the two requested values and drops the other;
  - sometimes produces nonsense ("Ich bin das Skript, Ihr Kunde hat es nicht.", a sentence ending in Japanese);
  - in one case quotes the agent's figures back as if it were the agent ("Ihr Abschlag beträgt 6,80 Euro"), giving its meter number as its customer number.
- **Inventions are rare but real.** 11 of 600 held-out episodes, under 2 %. The one stored example is the role mix-up above.
- **The result held on unseen tasks.** The held-out rates (76 % and 68 %) match the rates on the tuning tasks, so prompt fitting is not hiding a worse number. There was little to fit: the prompt changes had no measurable effect.
- A customer that withholds a quarter of what it is asked for would make agents look worse for the simulator's faults, not their own. It would also punish exactly the behaviour the benchmark rewards: asking before acting.

## Decision

- **Qwen3.5-2B is rejected as the customer model.** No further prompt work: v2 shows the limit is the model's size, not the wording.
- ADR-0017's design is accepted: interface, batching, scripted opening and switch, audit and validation script. The customer model stays open, with acceptance criteria fixed before the next run (see ADR-0017, Validation).
- Until a customer model passes, benchmark v0.1 numbers use the scripted customer, labelled as such in every result file (`customer_simulator: scripted`). EVAL_PROTOCOL says so.
- The next candidate is a larger open model on the rented GPU (COMPUTE), checked with the same script on dev tasks 100–299.

## Cost

0 € (workstation, about 10 minutes for three runs).
