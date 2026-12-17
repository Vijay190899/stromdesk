"""Supervised fine-tuning data in the evaluation's exact format (issues #29, #30).

A training example is one whole conversation, rendered with the model's chat template the same
way the evaluation renders it (`scripts/eval/run_eval.py`): the same system prompt, the same
tool schemas, thinking off. Only the agent's own turns are trained on; the system prompt, the
caller's messages and the tool results are context.

Training on the whole conversation at once is only right if every agent turn appears in the
rendered conversation exactly as the model would produce it after the generation prompt. That
holds for the Qwen3.5 template (checked on every example by `encode`): it keeps the empty
thinking block of earlier turns, so the history looks the same as at inference.

Nothing here imports the training stack at module level, so the package and its tests run
without it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

END = "<|im_end|>"

Render = Callable[[list[dict[str, Any]], bool], str]


def openai_chat(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The environment's chat in the OpenAI tool-call format that chat templates read."""
    out = []
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls = [
                {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in m["tool_calls"]
            ]
            out.append({"role": "assistant", "content": m.get("content", ""), "tool_calls": calls})
        elif m["role"] == "tool":
            out.append({"role": "tool", "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def tool_schemas(
    env_class: Any = None,
) -> list[dict[str, Any]]:  # pragma: no cover - needs transformers
    """The tool schemas the evaluation passes to the chat template."""
    from transformers.utils import get_json_schema

    from stromdesk.env import StromdeskEnv

    env = env_class or StromdeskEnv
    return [get_json_schema(getattr(env, n)) for n in env.tool_names]


def assistant_spans(
    render: Render, chat: list[dict[str, Any]]
) -> tuple[str, list[tuple[int, int]]]:
    """The rendered conversation and the character spans of the agent's turns in it.

    A span starts after the generation prompt of its turn and ends after the end-of-turn
    marker, so the model also learns when to stop. Raises ValueError if a turn does not appear
    where the generation prompt would put it.
    """
    text = render(chat, False)
    spans = []
    for i, m in enumerate(chat):
        if m["role"] != "assistant":
            continue
        prompt = render(chat[:i], True)
        upto = render(chat[: i + 1], False)
        if not (upto.startswith(prompt) and text.startswith(upto)):
            raise ValueError(f"turn {i} is not rendered where the generation prompt puts it")
        end = upto.rindex(END) + len(END)
        spans.append((len(prompt), end))
    return text, spans


def encode(tokenizer: Any, chat: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict:
    """Token IDs and labels for one conversation: labels are -100 outside the agent's turns.

    `tokenizer` is a Hugging Face fast tokenizer (it must return offsets).
    """

    def render(messages: list[dict[str, Any]], generation_prompt: bool) -> str:
        return tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=generation_prompt,
            enable_thinking=False,
        )

    text, spans = assistant_spans(render, chat)
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    labels = [-100] * len(ids)
    for start, end in spans:
        for k, (a, b) in enumerate(offsets):
            if a >= start and b <= end and b > a:
                labels[k] = ids[k]
    trained = [t for t, lab in zip(ids, labels, strict=True) if lab != -100]
    expected = "".join(text[a:b] for a, b in spans)
    if tokenizer.decode(trained) != expected:
        raise ValueError("token boundaries do not match the agent's turns")
    return {"input_ids": ids, "labels": labels}
