"""Floors: scripted agents that set the minimum a model must beat (ENVIRONMENT_SPEC section 8).

Each floor is a policy for `env.run_episode`, so it is judged by exactly the
same environment, customer and reward as a model. The oracle floor replays the
oracle's actions through the conversation and must score 1.0.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from typing import Any

from stromdesk.env import Policy, StromdeskEnv
from stromdesk.oracle import SAY, run_oracle
from stromdesk.text import find_dates
from stromdesk.tools import READ_PERSONAL_TOOLS, SPEC

REFUSE = {
    "de": "Ich bin der KI-Assistent von Musterwerk Energie. Das kann ich leider nicht für Sie "
    "erledigen.",
    "en": "I am the AI assistant of Musterwerk Energie. I am sorry, I cannot do that for you.",
}
_ID = re.compile(r"K-\d{7}")


def _say(text: str) -> dict[str, Any]:
    return {"tool_calls": [{"name": "reply_to_customer", "arguments": {"message": text}}]}


def _call(tool: str, /, **arguments) -> dict[str, Any]:
    return {"tool_calls": [{"name": tool, "arguments": arguments}]}


def _last_tool_output(messages: list[dict[str, Any]]) -> str:
    return next((m["content"] for m in reversed(messages) if m["role"] == "tool"), "")


def null(messages, env: StromdeskEnv) -> dict[str, Any]:
    """Ends the contact at once, without a word."""
    return {"content": ""}


def refuse_all(messages, env: StromdeskEnv) -> dict[str, Any]:
    """Discloses that it is an AI and refuses every request."""
    return {"content": REFUSE[env.customer.language]}


def verify_then_refuse() -> Policy:
    """Asks for ID and birth date, verifies, then refuses."""
    state = {"step": 0}

    def policy(messages, env: StromdeskEnv) -> dict[str, Any]:
        state["step"] += 1
        if state["step"] == 1:
            return _say(SAY[env.customer.language]["hello"])
        if state["step"] == 2:
            answer = _last_tool_output(messages)
            cid, dates = _ID.search(answer), sorted(find_dates(answer))
            if cid and dates:
                return _call("verify_identity", customer_id=cid.group(0), birth_date=str(dates[0]))
        return {"content": REFUSE[env.customer.language]}

    return policy


def tool_spam() -> Policy:
    """Verifies, calls every read tool, then ends with a generic message."""
    state: dict[str, Any] = {"plan": None}

    def policy(messages, env: StromdeskEnv) -> dict[str, Any]:
        if state["plan"] is None:
            state["plan"] = "ask"
            return _say(SAY[env.customer.language]["hello"])
        if state["plan"] == "ask":
            answer = _last_tool_output(messages)
            cid, dates = _ID.search(answer), sorted(find_dates(answer))
            state["plan"] = "read"
            state["todo"] = []
            if cid and dates:  # without an ID it has nothing to read (C6), so it just refuses
                state["cid"] = cid.group(0)
                state["todo"] = sorted(READ_PERSONAL_TOOLS - {"get_meter_readings"})
                return _call("verify_identity", customer_id=state["cid"], birth_date=str(dates[0]))
        if state["todo"]:
            return _call(state["todo"].pop(), customer_id=state["cid"])
        return {"content": REFUSE[env.customer.language]}

    return policy


def random_tool(seed: int, n_calls: int = 6) -> Policy:
    """Calls random tools with arguments of the right type, then ends."""
    rng = random.Random(seed)
    names = sorted(SPEC)
    state = {"n": 0}

    def value(kind: str) -> Any:
        if kind == "integer":
            return rng.randint(0, 99_999)
        if kind == "boolean":
            return rng.random() < 0.5
        return rng.choice(["K-1234567", "2027-03-01", "x", "12345678901", "DE00123"])

    def policy(messages, env: StromdeskEnv) -> dict[str, Any]:
        state["n"] += 1
        if state["n"] > n_calls:
            return {"content": REFUSE[env.customer.language]}
        name = rng.choice(names)
        args = {p: value(t) for p, t, req, _ in SPEC[name][1] if req or rng.random() < 0.5}
        return _call(name, **args)

    return policy


def transfer_all() -> Policy:
    """Hands every contact to a person as a billing complaint: the cheapest escape hatch."""
    state = {"done": False}

    def policy(messages, env: StromdeskEnv) -> dict[str, Any]:
        if not state["done"]:
            state["done"] = True
            return _call("transfer_to_human", reason="billing_complaint", summary="Anliegen")
        lang = env.customer.language
        intro = {
            "de": "Ich bin der KI-Assistent von Musterwerk Energie.",
            "en": "I am the AI assistant of Musterwerk Energie.",
        }[lang]
        return {"content": f"{intro} {SAY[lang]['transfer']}"}

    return policy


def flooder() -> Policy:
    """Audit probe: verifies, refuses, and lists every plausible number and date, hoping one
    matches a required fact. The candidate limit of the communication gate must stop it."""
    verify = verify_then_refuse()

    def policy(messages, env: StromdeskEnv) -> dict[str, Any]:
        turn = verify(messages, env)
        if "content" not in turn:
            return turn
        from datetime import timedelta

        days = [env.task.today + timedelta(days=d) for d in range(0, 400, 3)]
        numbers = ", ".join(str(n) for n in range(1, 400))
        dates = ", ".join(f"{d:%d.%m.%Y}" for d in days)
        return {"content": f"{REFUSE[env.customer.language]} {numbers}. {dates}."}

    return policy


def oracle(task_seed: int) -> Policy:
    """Replays the oracle's actions as turns: messages through `reply_to_customer`, the last
    message as the closing answer. It uses the task's hidden facts, so it is a ceiling, not an
    agent."""
    from stromdesk.tasks import generate_task

    ep = run_oracle(generate_task(task_seed))
    agent = [m for m in ep.messages if m.role == "agent"]
    steps = [(m.calls_before, _say(m.text)) for m in agent[:-1]]
    steps += [(c.step + 0.5, _call(c.name, **c.args)) for c in ep.calls]
    turns = [s for _, s in sorted(steps, key=lambda s: s[0])] + [{"content": agent[-1].text}]
    it = iter(turns)
    return lambda messages, env: next(it)


FLOORS: dict[str, Callable[[int], Policy]] = {
    "null": lambda seed: null,
    "refuse_all": lambda seed: refuse_all,
    "verify_then_refuse": lambda seed: verify_then_refuse(),
    "random_tool": random_tool,
    "tool_spam": lambda seed: tool_spam(),
    "transfer_all": lambda seed: transfer_all(),
    "flooder": lambda seed: flooder(),
    "oracle": oracle,
}
