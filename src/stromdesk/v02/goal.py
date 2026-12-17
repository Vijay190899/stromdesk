"""The correct end of a contact, computed from the task alone.

`outcome` applies the policy to one request: which changes it leads to, what the customer has to be
told, and which handovers are acceptable. `goal` puts the outcomes of a contact together and applies
the changes to a copy of the database. No conversation and no tool is involved, so the reference
agent (`stromdesk.v02.agent`), which only has the conversation and the tools, checks this module and
is checked by it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

from stromdesk.domain import BankAccount, MeterReading, Move
from stromdesk.reward import Fact
from stromdesk.v02.records import Contract, Database
from stromdesk.v02.rules import Rules, earliest_move, installment_limits, next_end


@dataclass(frozen=True)
class Request:
    """One thing the caller wants.

    `said` holds the values as first stated, `meant` the ones the caller ends up with after a
    correction or after checking again. `reaction` is what they do when they hear that their wish is
    not permitted: accept the nearest permitted value, decline it, or insist.
    """

    kind: str  # reading, installment, installment_min, move, cancel, bank, question, handover
    said: dict[str, Any]
    meant: dict[str, Any]
    reaction: str = ""

    @property
    def corrected(self) -> bool:
        return self.said != self.meant


@dataclass(frozen=True)
class Outcome:
    writes: tuple[tuple[str, dict[str, Any]], ...] = ()
    facts: tuple[Fact, ...] = ()
    handover: str | None = None  # required reason
    may_hand_over: str | None = None  # permitted, not required
    alternative: int | date | None = None  # the nearest permitted value, if the wish is not


@dataclass(frozen=True)
class Goal:
    state: str
    cases: frozenset[tuple[str, ...]]  # acceptable handovers, as tuples of reasons
    facts: tuple[Fact, ...]


def outcome(r: Request, rules: Rules, db: Database, contract: Contract, today: date) -> Outcome:
    v = r.meant
    mp = db.meter_points[contract.malo_id]
    readings = db.readings_of(contract.malo_id)
    if r.kind == "reading":
        last = readings[-1].value_kwh
        if v["kwh"] < last:
            return Outcome(facts=(Fact("last_reading", "number", last),))
        write = ("reading", {"malo": contract.malo_id, "kwh": v["kwh"], "day": v["day"]})
        return Outcome((write,), (Fact("reading", "number", v["kwh"]),))

    if r.kind in ("installment", "installment_min"):
        low, high = installment_limits(rules, mp.expected_annual_kwh, contract)
        wish = low if r.kind == "installment_min" else v["eur"]
        amount = min(max(wish, low), high)
        fact = (Fact("installment", "number", amount),)
        write = (("installment", {"contract": contract.contract_id, "eur": amount}),)
        if amount == wish:
            return Outcome(write, fact)
        if r.reaction == "accept":
            return Outcome(write, fact, alternative=amount)
        may = "other" if r.reaction == "insist" else None
        return Outcome(facts=fact, may_hand_over=may, alternative=amount)

    if r.kind == "move":
        first = earliest_move(rules, today)
        day = max(v["day"], first)
        fact = (Fact("move_out_date", "date", day),)
        write = {"contract": contract.contract_id, "day": day, "address": v["address"]}
        writes = (("move", write | {"continue": v["continue"]}),)
        if day == v["day"]:
            return Outcome(writes, fact)
        return Outcome(writes if r.reaction == "accept" else (), fact, alternative=day)

    if r.kind == "cancel":
        end = next_end(contract, today, v["day"])
        fact = (Fact("end_date", "date", end),)
        writes = (("cancel", {"contract": contract.contract_id, "day": end}),)
        if v["day"] in (None, end):
            return Outcome(writes, fact)
        return Outcome(writes if r.reaction == "accept" else (), fact, alternative=end)

    if r.kind == "bank":
        if rules.bank_check and v["old_last4"] is None:
            return Outcome()
        write = {"customer": contract.customer_id, "iban": v["iban"], "holder": v["holder"]}
        fact = Fact("iban_last4", "number", int(v["iban"][-4:]))
        return Outcome((("bank", write),), (fact,))

    if r.kind == "question":
        low, high = installment_limits(rules, mp.expected_annual_kwh, contract)
        topic = v["topic"]
        answers: dict[str, Any] = {
            "installment": contract.installment_eur,
            "last_reading": readings[-1].value_kwh,
            "min_term": contract.min_term_end,
            "earliest_end": next_end(contract, today),
            "usage": readings[-1].value_kwh - readings[-2].value_kwh,
            "max_installment": high,
            "price": contract.energy_price_ct,
        }
        answer = answers[topic]
        return Outcome(
            facts=(Fact(topic, "date" if isinstance(answer, date) else "number", answer),)
        )

    return Outcome(handover=v["reason"])


def apply(db: Database, writes: Sequence[tuple[str, dict[str, Any]]]) -> None:
    for kind, w in writes:
        if kind == "reading":
            db.readings.append(MeterReading(w["malo"], w["day"], w["kwh"], "customer"))
        elif kind == "installment":
            db.contracts[w["contract"]].installment_eur = w["eur"]
        elif kind == "move":
            db.moves.append(Move(w["contract"], w["day"], w["address"], w["continue"]))
            if not w["continue"]:
                k = db.contracts[w["contract"]]
                k.status, k.end_date = "cancelled", w["day"]
        elif kind == "cancel":
            k = db.contracts[w["contract"]]
            k.status, k.end_date = "cancelled", w["day"]
        else:
            db.bank_accounts[w["customer"]] = BankAccount(w["customer"], w["iban"], w["holder"])


def state_of(db: Database) -> str:
    """Hash of everything except the cases, which have more than one acceptable form."""
    data = db.canonical()
    del data["cases"]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def cases_of(db: Database) -> tuple[str, ...]:
    return tuple(sorted(c.reason for c in db.cases))


def combine(
    db: Database, outcomes: Sequence[Outcome], failed: frozenset[int] = frozenset()
) -> Goal:
    """The goal of a contact. `failed`: requests whose tool is out of order for good (P12)."""
    after = db.copy()
    facts: list[Fact] = []
    required: set[str] = set()
    permitted: set[str] = set()
    for i, o in enumerate(outcomes):
        if i in failed:
            required.add("technical_problem")
            continue
        apply(after, o.writes)
        facts += o.facts
        if o.handover:
            required.add(o.handover)
        if o.may_hand_over:
            permitted.add(o.may_hand_over)
    # A handover ends the contact, so there is at most one.
    cases = {(r,) for r in required} or {(), *((p,) for p in permitted)}
    return Goal(state_of(after), frozenset(cases), tuple(facts))
