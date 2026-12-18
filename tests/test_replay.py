import json

import pytest

from stromdesk.evaluate import run_batch, transcript_of
from stromdesk.v02.agent import run_reference
from stromdesk.v02.env import StromdeskEnv
from stromdesk.v02.replay import agent_turns, replay

SEEDS = list(range(40))


def as_model(chat):
    """The reference agent's turns as a model writes them: replies as plain text."""
    out = []
    for m in chat:
        if m["role"] != "assistant":
            continue
        calls = m.get("tool_calls") or []
        if [c["name"] for c in calls] == ["reply_to_customer"]:
            out.append(calls[0]["arguments"]["message"])
            continue
        out.append(
            (m.get("content") or "")
            + "".join(
                "<tool_call>"
                + json.dumps({"name": c["name"], "arguments": c["arguments"]})
                + "</tool_call>"
                for c in calls
            )
        )
    return out


@pytest.fixture(scope="module")
def played():
    """A model-style run of the reference agent, as run_eval would save it."""
    plans = [as_model(run_reference(s)[1]) for s in SEEDS]
    at = {}

    def generate(chats):
        if not at:
            at.update({id(c): [p, 0] for c, p in zip(chats, plans, strict=True)})
        out = []
        for c in chats:
            plan, i = at[id(c)]
            out.append(plan[i] if i < len(plan) else "")
            at[id(c)][1] += 1
        return out

    envs = run_batch(SEEDS, generate, max_turns=60, env_class=StromdeskEnv, plain_answer_ends=False)
    return envs, [transcript_of(e) for e in envs]


def test_a_saved_run_is_reproduced_exactly(played):
    envs, transcripts = played
    assert all(e.result.reward == 1 for e in envs)
    again, same = replay(SEEDS, transcripts, StromdeskEnv)
    assert all(same)
    assert [e.result.reward for e in again] == [e.result.reward for e in envs]
    for a, b in zip(again, envs, strict=True):
        assert a.episode.db_after.state_hash() == b.episode.db_after.state_hash()
        assert a.episode.notes == b.episode.notes


def test_a_caller_that_answers_differently_is_reported(played):
    _, transcripts = played
    changed = json.loads(json.dumps(transcripts))
    i = next(i for i, m in enumerate(changed[0]["messages"]) if m[0] == "customer" and i > 0)
    changed[0]["messages"][i][1] += " (said differently)"
    _, same = replay(SEEDS, changed, StromdeskEnv)
    assert same == [False] + [True] * (len(SEEDS) - 1)


def test_notes_split_the_calls_into_turns():
    t = {
        "messages": [["customer", "Hallo"], ["agent", "Moment"], ["agent", "Fertig"]],
        "calls_before": [0, 0, 3],
        "calls": [["a", {}, "r"], ["b", {"x": 1}, "r"], ["c", {}, "r"]],
        "notes": [[1, "erst b und c"]],
    }
    turns = agent_turns(t)
    assert turns[0] == "Moment"
    assert turns[1].count("<tool_call>") == 1 and '"a"' in turns[1]
    assert turns[2].startswith("erst b und c") and turns[2].count("<tool_call>") == 2
    assert turns[3] == "Fertig" and len(turns) == 4


def test_seeds_and_transcripts_must_match(played):
    _, transcripts = played
    with pytest.raises(ValueError):
        replay(SEEDS[:2], transcripts[:1], StromdeskEnv)
    with pytest.raises(ValueError):
        replay(SEEDS[1:3], transcripts[:2], StromdeskEnv)


def test_replies_sent_through_the_tool_are_reproduced_too():
    """The reference agent answers with reply_to_customer: the second pass plays it that way."""
    envs = [run_reference(s)[0] for s in SEEDS[:15]]
    again, same = replay(SEEDS[:15], [transcript_of(e) for e in envs], StromdeskEnv)
    assert all(same)
    assert all(e.result.reward == 1 for e in again)
