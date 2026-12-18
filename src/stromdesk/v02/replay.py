"""Score saved conversations again on the current benchmark code, without a model.

The agent's turns of a dev result file (tool calls, notes, messages) are played back in order
against a fresh environment with the scripted caller. A contact is *reproduced* when every message
comes out as saved; its reward is then the reward under the current code. A contact in which the
caller says something else has left the saved path: it is reported, and its replayed score is not
used, because the agent's next turn was written for a different conversation.

This answers two questions without a GPU: are results of different commits comparable (every
contact reproduced, same rewards), and which contacts a change of the caller can affect (those that
are no longer reproduced).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from stromdesk.evaluate import run_batch


def _calls_text(calls: Sequence[Sequence[Any]]) -> str:
    return "".join(
        "<tool_call>" + json.dumps({"name": c[0], "arguments": c[1]}) + "</tool_call>"
        for c in calls
    )


def _reply(text: str) -> str:
    return _calls_text([["reply_to_customer", {"message": text}]])


def agent_turns(transcript: dict[str, Any], by_tool: bool = False) -> list[str]:
    """The agent's raw turns in order: tool calls (with the note written beside them), messages.

    Calls are split where a note was written, because a note belongs to the turn whose first call
    it precedes. Messages become plain-text turns, or with `by_tool` calls of `reply_to_customer`,
    except a closing message after the caller's last word. The saved file does not say which way a
    message was sent; a plain-text message ends the contact when no answer is wanted, a reply
    through the tool never does.
    """
    calls, before = transcript["calls"], transcript["calls_before"]
    notes = {int(i): text for i, text in transcript.get("notes") or []}
    turns: list[str] = []
    done = 0

    def calls_up_to(end: int) -> None:
        nonlocal done
        while done < end:
            nxt = min([k for k in notes if done < k < end] + [end])
            turns.append(notes.get(done, "") + _calls_text(calls[done:nxt]))
            done = nxt

    messages = transcript["messages"]
    for i, (role, text, *_) in enumerate(messages):
        if role == "agent":
            calls_up_to(before[i])
            closing = all(m[0] == "agent" for m in messages[i:])
            turns.append(_reply(text) if by_tool and not closing else text)
    calls_up_to(len(calls))
    return turns


def replay(
    seeds: Sequence[int], transcripts: Sequence[dict[str, Any]], env_class: type
) -> tuple[list[Any], list[bool]]:
    """Play the saved agent turns of every contact; returns the environments and, per contact,
    whether every message came out as saved. Messages are sent as plain text first; contacts that
    do not come out as saved are played again with replies through the tool."""
    if len(seeds) != len(transcripts):
        raise ValueError("one transcript per seed")
    envs, same = _play(seeds, transcripts, env_class, by_tool=False)
    again = [i for i, s in enumerate(same) if not s]
    if again:
        envs2, same2 = _play(
            [seeds[i] for i in again], [transcripts[i] for i in again], env_class, by_tool=True
        )
        for i, env, s in zip(again, envs2, same2, strict=True):
            if s:
                envs[i], same[i] = env, True
    return envs, same


def _play(
    seeds: Sequence[int], transcripts: Sequence[dict[str, Any]], env_class: type, by_tool: bool
) -> tuple[list[Any], list[bool]]:
    plans = [agent_turns(t, by_tool) for t in transcripts]
    position: dict[int, tuple[list[str], list[int]]] = {}

    def generate(chats: list[list[dict[str, Any]]]) -> list[str]:
        if not position:  # first call: every episode, in seed order
            for chat, plan in zip(chats, plans, strict=True):
                position[id(chat)] = (plan, [0])
        out = []
        for chat in chats:
            plan, at = position[id(chat)]
            out.append(plan[at[0]] if at[0] < len(plan) else "")
            at[0] += 1
        return out

    envs = run_batch(
        seeds,
        generate,
        max_turns=max(len(p) for p in plans) + 1,
        env_class=env_class,
        plain_answer_ends=False,
    )
    same = []
    for env, t in zip(envs, transcripts, strict=True):
        if env.task.task_id != t["task"]:
            raise ValueError(f"seed and transcript differ: {env.task.task_id} != {t['task']}")
        now = [[m.role, m.text] for m in env.episode.messages]
        same.append(now == [m[:2] for m in t["messages"]])
    return envs, same
