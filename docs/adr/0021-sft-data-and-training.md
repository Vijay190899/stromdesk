# ADR-0021: SFT data from a grounded demonstrator, trained with a plain PyTorch loop

- **Status:** Accepted
- **Date:** 2026-12-14
- **Related:** ADR-0008, ADR-0009, ADR-0010, PLAN (stage 4), EXP-002, EXP-007, EXP-008, issues #28–#32

## Context

Stage 4 trains Qwen3.5-2B to follow the policy before GRPO. The plan names its data: "oracle + filtered teacher, clean + ASR-noisy". Three facts changed that picture.

- **The oracle cannot be imitated.** It acts on the task's hidden facts: it calls `verify_identity` with the caller's birth date before the caller has said it, and it ignores what the caller says. A model trained on its episodes would learn to invent values, the exact failure the policy checks punish.
- **There is no teacher yet.** The zero-shot baselines solve almost nothing (Qwen3.5-2B 15.8 % on quick dev, 6 real solves; EXP-008), so filtering their own outputs gives too little. A large model needs a rented GPU or an API (budget cap €100, ADR-0010). Some providers' terms also restrict using their outputs to train other models.
- **Memory.** A conversation is about 3,000 tokens; the vocabulary about 248,000. Full logits in fp32 take about 3 GB of the 8 GB card. TRL's `SFTTrainer` computes full logits, and its assistant-only loss needs `{% generation %}` markers that the Qwen3.5 chat template does not have.

## Options considered

For the data:

| Option | Pros | Cons |
|---|---|---|
| **A demonstrator that plays through the episode runner using only what it has seen, checked by a grounding test** | Free, unlimited, always correct; teaches asking before acting | Templated phrasing; scripted-customer conversations only |
| Oracle episodes rewritten as chats | Already exists | Teaches inventing values |
| Teacher model (API or rented GPU) | Varied, natural language | Cost; API terms; needs filtering anyway |
| Rejection sampling from the model itself | Varied, on-policy, free | Needs a model that already solves tasks: possible only after a first SFT round |

For the training loop:

| Option | Pros | Cons |
|---|---|---|
| **Plain PyTorch over PEFT, logits only at trained positions** | 5.2 GiB at 3,300 tokens; every step visible; same recipe as EXP-002 | Own code to maintain |
| TRL `SFTTrainer` | Standard | Full logits; needs a template change for assistant-only loss |
| Unsloth | Fast; its fused loss also avoids full logits (it ran GRPO on this card, EXP-006) | Patches the model at load time; for SFT that would need its own numerical check against plain PEFT |

## Decision

- **Data:** the demonstrator (`demonstrator.py`) is the first data source. Every trajectory must score 1.0 and pass the grounding check (`grounding.py`): each ID, name, date, number, address and IBAN in a tool call must have appeared earlier in what the agent saw. The same check filters every later data source. Rejection sampling from the SFT model replaces the teacher (issue #32), and ASR-noisy trajectories come from the same filter applied to voice transcripts.
- **Format:** one example per conversation, rendered with the evaluation's chat template, tool schemas and settings (thinking off). The loss covers the agent's turns only. `sft.encode` refuses a conversation in which a turn is not rendered exactly where the generation prompt puts it, so training and evaluation see the same text.
- **Training:** LoRA (r = 16, alpha = 32, all linear layers) in a plain PyTorch loop: fp16 base, fp32 adapters, autocast with a GradScaler starting at 2^10 (2^16 overflowed on every step at this length), gradient checkpointing, logits computed only where the next token is trained.
- **Evaluation:** the adapter is folded into a copy of the base checkpoint (`merge_adapter.py`), with merged weights in fp16, and checked against base + adapter on a dev conversation. vLLM then loads it like the base model.

## Consequences

- The first SFT model learns the demonstrator's phrasings. Benchmark wins measure policy behaviour, not language quality; the phrasing is narrow until issue #32 adds model-written trajectories.
- Train and benchmark both use the scripted customer. An SFT model may learn its phrasings, which the LLM customer of benchmark v0.2 (ADR-0020) will test.
- The dataset is regenerated from code; only its statistics and hash are committed.
- The SFT loop is separate from the GRPO stack of ADR-0009, which is unchanged.

## Confirmation

The stage 4 gate: the SFT model beats zero-shot Qwen3.5-2B on dev with non-overlapping 95 % intervals (issue #31).
