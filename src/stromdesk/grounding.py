"""Grounding check for training trajectories (issue #28).

A trajectory teaches a model what to do with what it has seen. If an agent copies a value into
a tool call that it never saw (a birth date the caller has not said yet, a contract ID it never
looked up), a model trained on that trajectory learns to invent values. `ungrounded(messages)`
lists every such value.

Only values that must be copied are checked: identifiers, names, dates and numbers the caller
gives, and IDs from tool results. Values the agent decides (a reason, a summary, yes/no for
continued supply) and values it computes (the end date of a cancellation) are not.

The check reads the chat as the agent saw it: the caller's messages (on the voice track, the
transcripts) and the tool results. Dates count in the forms callers and tools use (ISO,
`03.04.1985`, `3. April 1985`, `3 April 1985`, `April 3, 1985`); numbers with or without
thousands separators; text values ignoring case, spaces and punctuation.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Iterable
from datetime import date
from typing import Any

DATE_KEYS = frozenset({"birth_date", "reading_date", "move_out_date"})
NUMBER_KEYS = frozenset({"value_kwh", "amount_eur"})
TEXT_KEYS = frozenset(
    {
        "customer_id",
        "meter_number",
        "name",
        "postcode",
        "malo_id",
        "contract_id",
        "new_street",
        "new_house_number",
        "new_postcode",
        "new_city",
        "iban",
        "holder",
    }
)

_MONTHS = {
    name.casefold(): i + 1
    for names in (
        "Januar Februar März April Mai Juni Juli August September Oktober November Dezember",
        "January February March April May June July August September October November December",
    )
    for i, name in enumerate(names.split())
}
_MONTH = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DATES = [
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), ("y", "m", "d")),
    (re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b"), ("d", "m", "y")),
    (re.compile(rf"\b(\d{{1,2}})\.?\s+({_MONTH})\s+(\d{{4}})\b", re.I), ("d", "M", "y")),
    (re.compile(rf"\b({_MONTH})\s+(\d{{1,2}}),?\s+(\d{{4}})\b", re.I), ("M", "d", "y")),
]
_NUMBER = re.compile(r"\d{1,3}(?:[.,]\d{3})+(?!\d)|\d+")


def _norm(text: Any) -> str:
    return re.sub(r"[\W_]", "", str(text).casefold())


def dates_in(text: str) -> set[date]:
    """Every calendar date written in `text`, in the forms listed in the module docstring."""
    out = set()
    for pattern, order in _DATES:
        for m in pattern.finditer(text):
            parts = dict(zip(order, m.groups(), strict=True))
            month = int(parts["m"]) if "m" in parts else _MONTHS[parts["M"].casefold()]
            with contextlib.suppress(ValueError):  # 31.02. is not a date
                out.add(date(int(parts["y"]), month, int(parts["d"])))
    return out


def numbers_in(text: str) -> set[int]:
    """Every whole number in `text`; `12.345` and `12,345` both count as 12345."""
    return {int(re.sub(r"[.,]", "", m)) for m in _NUMBER.findall(text)}


class Seen:
    """What the agent has seen so far, indexed for the three kinds of value."""

    def __init__(self) -> None:
        self.text = ""
        self.dates: set[date] = set()
        self.numbers: set[int] = set()

    def add(self, text: str) -> None:
        self.text += "|" + _norm(text)
        self.dates |= dates_in(text)
        self.numbers |= numbers_in(text)

    def has(self, key: str, value: Any) -> bool:
        if key in DATE_KEYS:
            try:
                return date.fromisoformat(str(value)) in self.dates
            except ValueError:
                return False
        if key in NUMBER_KEYS:
            try:
                return int(value) in self.numbers
            except (TypeError, ValueError):
                return False
        if key in TEXT_KEYS:
            needle = _norm(value)
            return bool(needle) and needle in self.text
        return True  # decided or computed by the agent: not checked


def _content(message: dict[str, Any]) -> str:
    content = message.get("content") or ""
    if isinstance(content, list):  # content parts
        content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content)


def ungrounded(messages: Iterable[dict[str, Any]]) -> list[tuple[str, str, Any]]:
    """(tool, argument, value) for every copied value the agent had not seen when it made the call.

    `messages` is the chat in the environment's format (system, user, assistant with
    `tool_calls`, tool). An empty list means the trajectory is grounded.
    """
    seen = Seen()
    problems = []
    for m in messages:
        if m["role"] in ("user", "tool"):
            seen.add(_content(m))
        elif m["role"] == "assistant":
            for call in m.get("tool_calls") or []:
                if call["name"] == "reply_to_customer":
                    continue
                for key, value in (call.get("arguments") or {}).items():
                    if not seen.has(key, value):
                        problems.append((call["name"], key, value))
    return problems
