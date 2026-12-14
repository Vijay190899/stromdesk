import pytest

from stromdesk import splits
from stromdesk.demonstrator import run_demonstrator
from stromdesk.sft import assistant_spans, encode, openai_chat

GEN = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _turn(m, keep_think=True):
    if m["role"] != "assistant":
        return f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
    body = m.get("content") or ""
    for c in m.get("tool_calls") or []:
        body += f"<tool_call>{c['function']['name']}{c['function']['arguments']}</tool_call>"
    head = GEN if keep_think else "<|im_start|>assistant\n"
    return f"{head}{body}<|im_end|>\n"


class CharTokenizer:
    """One token per character, with a Qwen-like template (or a broken one)."""

    def __init__(self, keep_think=True):
        self.keep_think = keep_think

    def apply_chat_template(self, messages, tools, tokenize, add_generation_prompt, **kw):
        assert tokenize is False and kw["enable_thinking"] is False
        n = len(messages)
        text = "".join(
            _turn(m, keep_think=self.keep_think or i == n - 1) for i, m in enumerate(messages)
        )
        return text + (GEN if add_generation_prompt else "")

    def __call__(self, text, return_offsets_mapping, add_special_tokens):
        return {
            "input_ids": [ord(c) for c in text],
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }

    def decode(self, ids):
        return "".join(map(chr, ids))


@pytest.fixture(scope="module")
def chat():
    _, messages = run_demonstrator(splits.train_seeds(3)[2])
    return openai_chat(messages)


def test_openai_chat_moves_calls_into_function_blocks(chat):
    calls = [m for m in chat if m.get("tool_calls")]
    assert calls and all(c["type"] == "function" for m in calls for c in m["tool_calls"])
    assert {m["role"] for m in chat} == {"system", "user", "assistant", "tool"}
    assert all(set(m) == {"role", "content"} for m in chat if m["role"] == "tool")


def test_only_the_agents_turns_are_trained(chat):
    tok = CharTokenizer()
    out = encode(tok, chat, tools=[])
    trained = tok.decode([t for t in out["labels"] if t != -100])
    assistant = [m for m in chat if m["role"] == "assistant"]
    assert trained.count("<|im_end|>") == len(assistant)
    assert "<think>" not in trained  # the generation prompt is context, not target
    assert chat[0]["content"] not in trained and chat[1]["content"] not in trained
    for m in assistant:
        for c in m.get("tool_calls") or []:
            assert c["function"]["name"] in trained


def test_a_template_that_rewrites_history_is_refused(chat):
    with pytest.raises(ValueError, match="not rendered where"):
        encode(CharTokenizer(keep_think=False), chat, tools=[])


def test_spans_end_after_the_end_of_turn_marker():
    tok = CharTokenizer()
    chat = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]

    def render(messages, generation_prompt):
        return tok.apply_chat_template(
            messages, [], False, generation_prompt, enable_thinking=False
        )

    text, spans = assistant_spans(render, chat)
    assert [text[a:b] for a, b in spans] == ["hello<|im_end|>"]


def test_token_boundaries_across_a_span_are_refused(chat):
    class Pairs(CharTokenizer):
        def __call__(self, text, return_offsets_mapping, add_special_tokens):
            spans = [(i, min(i + 2, len(text))) for i in range(0, len(text), 2)]
            ids = [0] * len(spans)
            self.text = text
            return {"input_ids": ids, "offset_mapping": spans}

        def decode(self, ids):
            return "x" * len(ids)

    with pytest.raises(ValueError, match="token boundaries"):
        encode(Pairs(), chat, tools=[])
