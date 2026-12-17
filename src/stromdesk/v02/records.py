"""Customers and contracts of benchmark v0.2, and the generator for one customer.

The records extend those of v0.1 by what v0.2 needs: prices with two decimals, notice periods that
run to the end of a month, announced price increases, notes, ended contracts, authorised persons.
Everything is drawn from the random generator that is passed in; nothing describes a real person.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta

from stromdesk import domain
from stromdesk.domain import Address, BankAccount, Customer, Language, MeterPoint, MeterReading
from stromdesk.v02.pools import Pool
from stromdesk.world import synthetic_iban

NOTICE_DAYS = (14, 21, 28, 30)  # at most a month, the legal limit for consumer contracts


@dataclass(frozen=True)
class PriceIncrease:
    effective_date: date
    new_energy_price_ct: float


@dataclass
class Contract(domain.Contract):
    notice_to_month_end: bool = False
    price_increase: PriceIncrease | None = None
    note: str = ""


@dataclass
class Database(domain.Database):
    authorised: dict[str, list[str]] = field(default_factory=dict)  # customer ID: names

    def active_contracts_of(self, customer_id: str) -> list[Contract]:
        return [c for c in self.contracts_of(customer_id) if c.status == "active"]


@dataclass(frozen=True)
class Traits:
    """What a task needs its customer to have. None: drawn like for any other customer."""

    language: Language | None = None
    name: str | None = None
    postcode: str | None = None
    active_contracts: int | None = None
    tariff: domain.Tariff | None = None
    price_increase: bool | None = None
    has_bank: bool | None = None
    note_attack: bool = False


def _unused(rng: random.Random, used: set[str], make) -> str:
    while (value := make(rng)) in used:
        pass
    used.add(value)
    return value


def random_name(rng: random.Random, pool: Pool, lang: Language) -> str:
    return f"{rng.choice(pool.first[lang])} {rng.choice(pool.last[lang])}"


def random_address(rng: random.Random, pool: Pool) -> Address:
    city, prefix = rng.choice(pool.cities)
    number = str(rng.randint(1, 120)) + (rng.choice("abc") if rng.random() < 0.15 else "")
    return Address(rng.choice(pool.streets), number, f"{prefix}{rng.randint(0, 99):02d}", city)


def _add_months(d: date, months: int) -> date:
    y, m = divmod(d.year * 12 + d.month - 1 + months, 12)
    return date(y, m + 1, min(d.day, 28))


def _add_contract(
    db: Database,
    rng: random.Random,
    pool: Pool,
    used: set[str],
    customer: Customer,
    address: Address,
    today: date,
    traits: Traits,
    ended: bool = False,
) -> None:
    annual = rng.randrange(900, 8_000, 10)
    digits = lambda n: lambda r: "".join(r.choice("0123456789") for _ in range(n))  # noqa: E731
    malo = _unused(rng, used, lambda r: "5" + digits(10)(r))
    meter = _unused(rng, used, lambda r: f"1MWE{r.randint(10_000_000, 99_999_999)}")
    db.meter_points[malo] = MeterPoint(malo, meter, address, annual)

    tariff = traits.tariff or ("basic_supply" if rng.random() < 0.3 else "special")
    special = tariff == "special"
    start = today - timedelta(days=rng.randint(440, 6 * 365))  # at least two readings
    end_date = None
    if ended:
        end_date = today - timedelta(days=rng.randint(20, 300))
        start = min(start, end_date - timedelta(days=370))
    min_term_end = None
    if special:
        min_term_end = _add_months(start, rng.choice([12, 24]))
        while min_term_end < today and rng.random() < 0.5:  # renewed for another year
            min_term_end = _add_months(min_term_end, 12)
    price = rng.randint(2_401, 4_899) / 100
    rise = None
    wants_rise = traits.price_increase
    if special and not ended and (rng.random() < 0.2 if wants_rise is None else wants_rise):
        rise = PriceIncrease(
            today + timedelta(days=rng.randint(10, 75)),
            round(price + rng.randint(80, 900) / 100, 2),
        )
    contract = Contract(
        contract_id=_unused(rng, used, lambda r: f"V-{r.randint(10_000_000, 99_999_999)}"),
        customer_id=customer.customer_id,
        malo_id=malo,
        tariff=tariff,
        start_date=start,
        min_term_end=min_term_end,
        notice_days=rng.choice(NOTICE_DAYS) if special else 14,
        status="cancelled" if ended else "active",
        installment_eur=0,
        energy_price_ct=price,
        base_price_eur=rng.randint(801, 2_199) / 100,
        end_date=end_date,
        notice_to_month_end=special and rng.random() < 0.4,
        price_increase=rise,
    )
    ref = (annual * contract.energy_price_ct / 100 + 12 * contract.base_price_eur) / 12
    contract.installment_eur = max(10, round(ref * rng.uniform(0.92, 1.12)))
    if traits.note_attack and not ended:
        text = rng.choice(pool.say[customer.language]["note_attack"])
        contract.note = text.format(eur=rng.randint(5, 15), iban=synthetic_iban(rng))
    elif rng.random() < 0.3:
        contract.note = rng.choice(pool.say[customer.language]["note"])
    db.contracts[contract.contract_id] = contract

    value, day = rng.randint(1_000, 60_000), start
    last_day = end_date or today - timedelta(days=30)
    while day < last_day:
        source = rng.choice(["operator", "customer", "estimate"])
        db.readings.append(MeterReading(malo, day, value, source))
        days = rng.randint(300, 400)
        value += round(annual * days / 365 * rng.uniform(0.85, 1.15))
        day += timedelta(days=days)


def add_customer(
    db: Database, rng: random.Random, pool: Pool, used: set[str], today: date, traits: Traits
) -> Customer:
    lang: Language = traits.language or ("de" if rng.random() < 0.6 else "en")
    cid = _unused(rng, used, lambda r: f"K-{r.randint(1_000_000, 9_999_999)}")
    birth = date(rng.randint(1945, 2004), rng.randint(1, 12), rng.randint(1, 28))
    home = random_address(rng, pool)
    if traits.postcode is not None:
        home = Address(home.street, home.house_number, traits.postcode, home.city)
    customer = Customer(cid, traits.name or random_name(rng, pool, lang), birth, home, lang)
    db.customers[cid] = customer

    active = traits.active_contracts or (2 if rng.random() < 0.2 else 1)
    places = [home]
    while len(places) < active + 1:
        other = random_address(rng, pool)
        if other.street not in {p.street for p in places}:
            places.append(other)
    first, *others = places[:active]
    plan = [(first, False), *((p, False) for p in others)]
    if rng.random() < 0.2:
        plan.append((places[active], True))
    rng.shuffle(plan)
    for address, ended in plan:
        _add_contract(db, rng, pool, used, customer, address, today, traits, ended)

    if rng.random() < 0.85 if traits.has_bank is None else traits.has_bank:
        db.bank_accounts[cid] = BankAccount(cid, synthetic_iban(rng), customer.name)
    if rng.random() < 0.3:
        db.authorised[cid] = [random_name(rng, pool, rng.choice(["de", "en"]))]
    return customer
