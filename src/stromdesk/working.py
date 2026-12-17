"""Working notes: the calculation an agent writes down before it acts on the result (ADR-0023).

A language model writes from left to right. If a turn opens with "that is too low" or with a tool
call that contains the end date, the model has settled the comparison or the date before any of
the numbers behind it are on the page. A note puts the numbers first.

A note is the text next to a tool call. The environment keeps it in the chat history and never
passes it to the customer (`env.turn_steps`). The notation is the same in every language.
"""

from __future__ import annotations

from calendar import monthrange
from datetime import date
from typing import Any

from stromdesk.domain import DEFAULT_TERMS, Terms


def _num(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def add_days(start: date, days: int) -> tuple[str, date]:
    """`start + days` with the step over each month end written out, and the resulting date."""
    year, month, day = start.year, start.month, start.day + days
    steps = [f"{start} + {days} days: {start.day} + {days} = {day}"]
    while day > (length := monthrange(year, month)[1]):
        steps.append(f"{year}-{month:02d} has {length} days: {day} - {length} = {day - length}")
        day -= length
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    end = date(year, month, day)
    return "; ".join(steps) + f" -> {end}", end


def installment_note(
    contract: dict[str, Any], amount: int, low: int, high: int, terms: Terms = DEFAULT_TERMS
) -> str:
    """P5: the consumption instalment, its limits, then the comparison."""
    energy = contract["expected_annual_kwh"] * contract["energy_price_ct"] / 100
    base = 12 * contract["base_price_eur"]
    ref = round((energy + base) / 12)
    if amount < low:
        verdict = f"{amount} < {low}: too low"
    elif amount > high:
        verdict = f"{amount} > {high}: too high"
    else:
        verdict = f"{low} <= {amount} <= {high}: allowed"
    return (
        f"{contract['expected_annual_kwh']} kWh * {_num(contract['energy_price_ct'])} / 100 = "
        f"{_num(energy)}; 12 * {_num(contract['base_price_eur'])} = {_num(base)}; "
        f"({_num(energy)} + {_num(base)}) / 12 = {ref}; "
        f"{terms.band_low} % = {low}, {terms.band_high} % = {high}; {verdict}"
    )


def end_date_note(contract: dict[str, Any], today: date, requested: date | None) -> str:
    """P6: the end of the notice period, the minimum term, then the requested date."""
    note, first = add_days(today, contract["notice_days"])
    if contract["tariff"] == "special" and contract.get("min_term_end"):
        term = date.fromisoformat(contract["min_term_end"])
        first = max(first, term)
        note += f"; minimum term ends {term}; the later one: {first}"
    if requested is None:
        return note + f"; no date requested: {first}"
    if requested < first:
        return note + f"; requested {requested} < {first}: too early, {first}"
    return note + f"; requested {requested} >= {first}: {requested}"


def reading_note(last_kwh: int, value: int, annual_kwh: int, confirm: bool) -> str:
    """P4: the difference to the last reading, then whether it can be recorded."""
    note = f"last {last_kwh}, new {value}: {value} - {last_kwh} = {value - last_kwh}"
    if value < last_kwh:
        return note + "; lower than the last reading: do not record"
    if confirm:
        return note + f"; expected {annual_kwh} a year: far above, ask first"
    return note + f"; expected {annual_kwh} a year: plausible"
