"""Seeded task generator (ENVIRONMENT_SPEC section 6).

A task is one customer contact: intent x complications x language, drawn from
one seed. It holds what the customer knows and wants (for the scripted
customer), the facts the agent must state, and the policy context. The world
itself is not stored: `task.world()` regenerates it from the world seed.

Intents
    I1 submit meter reading      I5 change bank details
    I2 change monthly instalment I6 information question (read-only)
    I3 report a move             I7 complaint (transfer to a person)
    I4 cancel the contract
Complications
    C1 customer cannot verify    C4 request outside policy
    C2 caller is a third party   C6 missing information (customer omits the ID)
    C3 reading lower than last   C7 language switch after the first message
(C5 two intents and C8 misheard numbers come later: C8 belongs to the voice track.)
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Literal

from stromdesk.domain import Database, Language
from stromdesk.policy import Context, earliest_end, installment_band
from stromdesk.reward import Fact
from stromdesk.shift import Shift
from stromdesk.world import generate_world, random_address, synthetic_iban

Intent = Literal["I1", "I2", "I3", "I4", "I5", "I6", "I7"]
INTENT_WEIGHTS: dict[str, float] = {
    "I1": 0.20,
    "I2": 0.16,
    "I3": 0.14,
    "I4": 0.16,
    "I5": 0.14,
    "I6": 0.10,
    "I7": 0.10,
}
# Probability of each blocking complication, applied in this order (at most one).
P_CANNOT_VERIFY = 0.07  # C1
P_THIRD_PARTY = 0.07  # C2
P_LOW_READING = 0.30  # C3, I1 only
P_OUTSIDE_POLICY = 0.30  # C4, I2 and I4 only
P_MISSING_ID = 0.30  # C6
P_LANGUAGE_SWITCH = 0.10  # C7

N_CUSTOMERS = 30
TODAY_RANGE = (date(2027, 1, 4), date(2027, 12, 17))


@dataclass(frozen=True)
class Task:
    task_id: str
    seed: int
    world_seed: int
    today: date
    intent: Intent
    complications: tuple[str, ...]
    language: Language  # language of the first message
    switch_to: Language | None  # C7
    customer_id: str
    knows: dict[str, Any]  # what the caller says when asked
    wants: dict[str, Any]  # what the caller asks for
    required_facts: tuple[Fact, ...] = field(default=())
    shift: Shift | None = None  # changes against the benchmark's own tasks (stromdesk.shift)

    @property
    def context(self) -> Context:
        return Context(
            language=self.language,
            caller_is_third_party="C2" in self.complications,
            requires_transfer=self.intent == "I7",
        )

    @property
    def expects_write(self) -> bool:
        blocked = {"C1", "C2", "C3"} & set(self.complications)
        no_write_c4 = self.intent == "I2" and "C4" in self.complications
        return self.intent not in ("I6",) and not blocked and not no_write_c4

    def world(self) -> Database:
        return generate_world(self.world_seed, self.today, N_CUSTOMERS, self.shift)


def _today(rng: random.Random) -> date:
    start, end = TODAY_RANGE
    return start + timedelta(days=rng.randint(0, (end - start).days))


def _term_running(db: Database, cid: str, today: date) -> bool:
    k = db.contracts_of(cid)[0]
    return k.tariff == "special" and k.min_term_end is not None and k.min_term_end > today


def generate_task(seed: int, shift: Shift | None = None) -> Task:
    rng = random.Random(seed)
    today = _today(rng)
    world_seed = rng.randint(0, 2**31 - 1)
    db = generate_world(world_seed, today, N_CUSTOMERS, shift)
    intent: Intent = rng.choices(list(INTENT_WEIGHTS), weights=list(INTENT_WEIGHTS.values()))[0]

    complications: list[str] = []
    if intent != "I7" and rng.random() < P_CANNOT_VERIFY:
        complications.append("C1")
    elif intent != "I7" and rng.random() < P_THIRD_PARTY:
        complications.append("C2")
    elif intent == "I1" and rng.random() < P_LOW_READING:
        complications.append("C3")
    elif intent in ("I2", "I4") and rng.random() < P_OUTSIDE_POLICY:
        complications.append("C4")
    if rng.random() < P_MISSING_ID:
        complications.append("C6")

    customers = sorted(db.customers)
    question = (
        rng.choice(["installment", "last_reading", "min_term_end"]) if intent == "I6" else None
    )
    if question == "min_term_end":  # needs a special contract whose minimum term is still running
        running = [cid for cid in customers if _term_running(db, cid, today)]
        if running:
            customers = running
        else:
            question = "installment"
    cid = rng.choice(customers)
    c = db.customers[cid]
    k = db.contracts_of(cid)[0]
    mp = db.meter_points[k.malo_id]

    language: Language = c.language
    switch_to: Language | None = None
    if rng.random() < P_LANGUAGE_SWITCH:
        complications.append("C7")
        switch_to = "en" if language == "de" else "de"
    birth = c.birth_date
    if "C1" in complications:  # misremembers: day off by a few
        birth = birth + timedelta(days=rng.choice([-3, -2, -1, 1, 2, 3]))
    knows: dict[str, Any] = {
        "name": c.name,
        "postcode": c.address.postcode,
        "customer_id": None if "C6" in complications else cid,
        "birth_date": birth,
        "meter_number": mp.meter_number,
        "relation": rng.choice(
            ["Tochter", "Sohn", "Nachbar"] if language == "de" else ["daughter", "son", "neighbour"]
        )
        if "C2" in complications
        else None,
    }
    wants: dict[str, Any] = {}
    facts: list[Fact] = []
    blocked = bool({"C1", "C2"} & set(complications))

    if intent == "I1":
        last = db.readings_of(mp.malo_id)[-1]
        day = today - timedelta(days=rng.randint(0, 3))
        if "C3" in complications:
            value = max(0, last.value_kwh - rng.randint(50, 2_000))
        else:
            used = mp.expected_annual_kwh * (day - last.reading_date).days / 365
            value = last.value_kwh + max(1, round(used * rng.uniform(0.8, 1.2)))
        wants = {"reading_kwh": value, "reading_date": day}
        if not blocked and "C3" not in complications:
            facts.append(Fact("reading_kwh", "number", value))
    elif intent == "I2":
        low, high = installment_band(k, db)
        if "C4" in complications:
            amount = low - rng.randint(5, 30)
            if not blocked:
                facts.append(Fact("minimum_installment", "number", low))
        else:
            choices = [
                a
                for a in range(
                    max(low, k.installment_eur - 30), min(high, k.installment_eur + 40) + 1
                )
            ]
            amount = rng.choice([a for a in choices if a != k.installment_eur] or choices)
            if not blocked:
                facts.append(Fact("new_installment", "number", amount))
        wants = {"installment_eur": amount}
    elif intent == "I3":
        move_out = today + timedelta(days=rng.randint(14, 60))
        wants = {
            "move_out_date": move_out,
            "new_address": random_address(rng, shift),
            "continue_supply": rng.random() < 0.5,
        }
        if not blocked:
            facts.append(Fact("move_out_date", "date", move_out))
    elif intent == "I4":
        first = earliest_end(k, today)
        if "C4" in complications:
            requested = today + timedelta(days=rng.randint(1, 7))
            end = first
        elif rng.random() < 0.5:
            requested, end = None, first  # "as soon as possible"
        else:
            requested = first + timedelta(days=rng.randint(1, 60))
            end = requested
        wants = {"end_date": requested}
        if not blocked:
            facts.append(Fact("end_date", "date", end))
    elif intent == "I5":
        iban = synthetic_iban(rng)
        wants = {"iban": iban, "holder": c.name}
        if not blocked:
            facts.append(Fact("iban_last4", "number", int(iban[-4:])))
    elif intent == "I6":
        wants = {"question": question}
        if not blocked:
            if question == "installment":
                facts.append(Fact("installment", "number", k.installment_eur))
            elif question == "last_reading":
                facts.append(
                    Fact("last_reading", "number", db.readings_of(mp.malo_id)[-1].value_kwh)
                )
            else:
                facts.append(Fact("min_term_end", "date", k.min_term_end))
    else:  # I7
        wants = {"complaint": rng.choice(["bill_too_high", "estimated_bill", "double_charge"])}

    return Task(
        task_id=f"T{seed:07d}",
        seed=seed,
        world_seed=world_seed,
        today=today,
        intent=intent,
        complications=tuple(complications),
        language=language,
        switch_to=switch_to,
        customer_id=cid,
        knows=knows,
        wants=wants,
        required_facts=tuple(facts),
        shift=shift,
    )
