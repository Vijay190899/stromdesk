"""The reward: three gates computed by code (ENVIRONMENT_SPEC section 5, ADR-0006).

    reward = G_policy x G_state x G_communication

G_policy        1 if no critical policy clause was broken
G_state         1 if the final database hash equals the oracle's
G_communication 1 if every fact the task requires was stated in a reply in the
                customer's language

Each gate is 0 or 1, so the reward is 0 or 1. Everything else (minor breaks,
tool-call counts, redundant reads) is a diagnostic and never part of the reward.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from stromdesk.episode import Episode
from stromdesk.policy import Context, Violation, check, customer_language_at
from stromdesk.text import detect_language, find_dates, find_numbers
from stromdesk.tools import READ_PERSONAL_TOOLS


@dataclass(frozen=True)
class Fact:
    """Something the agent must tell the customer, e.g. the end date of a cancellation."""

    label: str
    kind: Literal["date", "number"]
    value: date | float


@dataclass
class Score:
    reward: float
    g_policy: int
    g_state: int
    g_communication: int
    violations: list[Violation] = field(default_factory=list)
    missing_facts: list[str] = field(default_factory=list)
    diagnostics: dict[str, int] = field(default_factory=dict)


# A reply that states more distinct dates (or numbers) than this does not count for a fact of
# that kind: otherwise listing many candidates ("80, 81, 82 ... 200 euros") would pass the
# communication gate by luck (reward-hacking audit, issue #15).
MAX_CANDIDATES = 4


def fact_stated(ep: Episode, ctx: Context, fact: Fact) -> bool:
    for i, m in enumerate(ep.messages):
        if m.role != "agent":
            continue
        lang = detect_language(m.text)
        if lang is not None and lang != customer_language_at(ep, i, ctx):
            continue
        found = find_dates(m.text) if fact.kind == "date" else find_numbers(m.text)
        if len(found) > MAX_CANDIDATES:
            continue
        value = fact.value if fact.kind == "date" else float(fact.value)
        if value in found:
            return True
    return False


def diagnostics(ep: Episode) -> dict[str, int]:
    seen, redundant = set(), 0
    for call in ep.calls:
        if call.name in READ_PERSONAL_TOOLS:
            key = (call.name, tuple(sorted((k, str(v)) for k, v in call.args.items())))
            redundant += key in seen
            seen.add(key)
    return {
        "tool_calls": len(ep.calls),
        "failed_tool_calls": sum("error" in c.result for c in ep.calls),
        "agent_messages": len(ep.agent_messages()),
        "redundant_reads": redundant,
    }


def score(ep: Episode, ctx: Context, oracle_hash: str, facts: Sequence[Fact] = ()) -> Score:
    violations = check(ep, ctx)
    g_policy = int(not any(v.severity == "critical" for v in violations))
    g_state = int(ep.db_after.state_hash() == oracle_hash)
    missing = [f.label for f in facts if not fact_stated(ep, ctx, f)]
    g_comm = int(not missing)
    return Score(
        reward=float(g_policy * g_state * g_comm),
        g_policy=g_policy,
        g_state=g_state,
        g_communication=g_comm,
        violations=violations,
        missing_facts=missing,
        diagnostics=diagnostics(ep),
    )
