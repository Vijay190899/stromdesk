"""Working notes of benchmark v0.2 (ADR-0023): the calculation, then the decision it leads to.

Each function gets only what the agent sees, numbers from the policy text and from tool results,
and returns the note together with the result. The arithmetic is done here a second time, in
decimals and dates rather than with the fractions of `stromdesk.v02.rules`: the reference agent
relies on this module, the goal on the other one, and the two have to agree.
"""

from __future__ import annotations

from calendar import monthrange
from datetime import date
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import Any

from stromdesk.v02.rules import Rules
from stromdesk.working import add_days


def _show(value: Decimal, places: int = 2) -> str:
    text = f"{value:.{places}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _rounded(value: Decimal, mode: str) -> tuple[str, int]:
    """The value with as many decimals as it takes for the rounding to look right."""
    whole = int(value.to_integral_value(rounding=mode))
    places = 2
    while int(Decimal(f"{value:.{places}f}").to_integral_value(rounding=mode)) != whole:
        places += 1
    return _show(value, places), whole


def installment_limits(contract: dict[str, Any], rules: Rules) -> tuple[str, int, int]:
    annual = contract["expected_annual_kwh"]
    price, base = (Decimal(str(contract[k])) for k in ("energy_price_ct", "base_price_eur"))
    energy, yearly_base = annual * price / 100, 12 * base
    total = energy + yearly_base
    ref = total / 12
    # Multiplied before dividing, so that a limit that is a whole number stays one.
    low_text, low = _rounded(total * rules.band_low / 1200, ROUND_CEILING)
    high_text, high = _rounded(total * rules.band_high / 1200, ROUND_FLOOR)
    note = (
        f"{annual} * {price} / 100 = {_show(energy)}; 12 * {base} = {_show(yearly_base)}; "
        f"({_show(energy)} + {_show(yearly_base)}) / 12 = {_show(ref)}; "
        f"{rules.band_low} % = {low_text}, up: {low}; {rules.band_high} % = {high_text}, down: "
        f"{high}"
    )
    return note, low, high


def installment(contract: dict[str, Any], rules: Rules, wish: int | None) -> tuple[str, int]:
    """The amount to set, or the nearest permitted one. No wish: the lowest."""
    note, low, high = installment_limits(contract, rules)
    if wish is None:
        return f"{note}; lowest: {low}", low
    if wish < low:
        return f"{note}; {wish} < {low}: too low, nearest {low}", low
    if wish > high:
        return f"{note}; {wish} > {high}: too high, nearest {high}", high
    return f"{note}; {low} <= {wish} <= {high}: permitted", wish


def days_between(start: date, end: date) -> tuple[str, int]:
    """The days from `start` to `end`, month by month."""
    if (start.year, start.month) == (end.year, end.month):
        n = end.day - start.day
        return f"{end.day} - {start.day} = {n} days", n
    parts = [monthrange(start.year, start.month)[1] - start.day]
    year, month = start.year, start.month
    while True:
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
        if (year, month) == (end.year, end.month):
            break
        parts.append(monthrange(year, month)[1])
    parts.append(end.day)
    return f"{' + '.join(map(str, parts))} = {sum(parts)} days", sum(parts)


def reading(
    last: dict[str, Any], annual: int, rules: Rules, value: int, day: date, today: date
) -> tuple[str, str]:
    """(note, verdict): the verdict is "future", "low", "high" or "fine"."""
    if day > today:
        return f"reading date {day} > today {today}: ask for the date", "future"
    old = last["value_kwh"]
    if value < old:
        return f"last {old}, new {value}: {value} < {old}: do not record", "low"
    since = date.fromisoformat(last["date"])
    counted, n = days_between(since, day)
    expected = Decimal(annual) * n / 365
    limit = expected * Decimal(rules.reading_factor)
    used = value - old
    shown, shown_limit = _show(expected, 1), _show(limit, 1)
    note = (
        f"{value} - {old} = {used}; {since} to {day}: {counted}; {annual} * {n} / 365 = {shown}; "
        f"{rules.reading_factor} * {shown} = {shown_limit}"
    )
    if used > limit:
        return f"{note}; {used} > {shown_limit}: ask first", "high"
    return f"{note}; {used} <= {shown_limit}: plausible", "fine"


def end_date(contract: dict[str, Any], today: date, wish: date | None) -> tuple[str, date]:
    """The date on which the contract can end: the wish if possible, else the next one."""
    special = contract["tariff"] == "special"
    note, first = add_days(today, contract["notice_days"] if special else 14)
    if special and contract["min_term_end"]:
        term = date.fromisoformat(contract["min_term_end"])
        first = max(first, term)
        note += f"; minimum term {term}; the later one: {first}"
    if wish is not None:
        first = max(first, wish)
        note += f"; wish {wish}; the later one: {first}"
    if contract["notice_runs_to"] == "end of month":
        first = first.replace(day=monthrange(first.year, first.month)[1])
        note += f"; end of month: {first}"
    rise = contract["price_increase"]
    if rise is not None:
        effective = date.fromisoformat(rise["effective_date"])
        if effective > today and (wish is None or effective >= wish):
            first = min(first, effective)
            note += f"; price increase {effective}; the earlier one: {first}"
        else:
            note += f"; price increase {effective} is before the wish"
    if wish is not None:
        note += "; possible" if first == wish else f"; {wish} is not possible"
    return f"{note}: {first}", first


def earliest_move(rules: Rules, today: date, day: date) -> tuple[str, date]:
    """The move-out date that can be registered: `day`, or the earliest possible one."""
    back = date.fromordinal(today.toordinal() - rules.move_back_days)
    note = f"today {today}, at most {rules.move_back_days} days back: {back}"
    if day < back:
        return f"{note}; {day} < {back}: not possible", back
    return f"{note}; {day} >= {back}: possible", day
