# ADR-0016: Customer turns as a tool in the TRL environment

- **Status:** Accepted
- **Date:** 2026-12-14
- **Related:** ADR-0006, ADR-0009, ADR-0011

## Context

TRL's `environment_factory` runs one rollout as: the model generates; if it calls tools, TRL runs them and feeds the results back; the rollout ends at the first answer without a tool call. There is no step where a *user* speaks again. A customer contact needs several exchanges: the agent asks for the customer ID, the customer answers, the agent offers continued supply after a move, the customer says yes or no.

TRL also calls the environment's `get_reward()` without arguments, so an environment that scores itself never sees the model's final answer. In stromdesk the final answer often carries a required fact ("Your contract ends on 3 August 2027").

## Options considered

| Option | Pros | Cons |
|---|---|---|
| **Talking to the customer is a tool** (`reply_to_customer(message)` returns the customer's answer) | Fits TRL without changes; every customer turn is in the log with its order relative to tool calls | The model must learn to speak through a tool; the chat looks different from a plain chat |
| Write a custom rollout loop outside TRL | Natural chat format | Gives up TRL's tested multi-turn masking and generation; more code to maintain |
| Put the whole customer side in the first prompt | Single turn | Not a conversation: no asking for missing information, no confirmations, no language switch (C6, C7) |

For the reward:

| Option | Pros | Cons |
|---|---|---|
| `get_reward()` on the environment | Simplest | Cannot see the final answer |
| **A reward function that receives completions and environments** | Sees the final answer; closes and scores the episode once | One more function to pass to the trainer |

## Decision

- The environment exposes the eleven back-office tools plus `reply_to_customer(message)`. The scripted customer answers through that tool. The model's last answer without a tool call is the closing message of the contact and is scored like any other agent message.
- The reward is `stromdesk.env.reward(completions, environments)`, passed as `reward_funcs`. The environment has no `get_reward`, so it is not counted twice.
- Helper methods are private (leading underscore), because TRL turns every public method into a tool. A test checks that the public methods are exactly the tool set.
- The same class is the episode runner outside TRL (`run_episode` with any policy), so floors, evaluation and training use one code path.

## Consequences

- The system prompt tells the agent to talk to the customer only through `reply_to_customer`. SFT data (stage 4) uses the same format.
- If a rollout is cut off by the token or tool-call limit, there is no closing message; the episode is scored as it stands.
- The evaluation harness for other models (stage 2) uses the same tool, so scores are comparable across models.

## Confirmation

Tests replay the oracle's actions through the environment and the scripted customer, and every one of 300 tasks scores 1.0. A GRPO smoke run with Qwen3.5-2B uses the class as `environment_factory` (issue #14).
