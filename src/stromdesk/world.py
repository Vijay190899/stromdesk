"""Seeded generator for a synthetic customer base (ENVIRONMENT_SPEC section 2).

Every value comes from one `random.Random(seed)`, so the same seed and "today"
always give the same database, on any machine. Nothing here describes a real
person: names are recombined from common first and last names, IBANs are
deliberately checksum-invalid, and IDs follow made-up formats.
"""

from __future__ import annotations

import random
from datetime import date, timedelta

from stromdesk import shift as shifted
from stromdesk.domain import (
    Address,
    BankAccount,
    Contract,
    Customer,
    Database,
    MeterPoint,
    MeterReading,
)

FIRST_DE = [
    "Anna", "Lena", "Sophie", "Marie", "Julia", "Katrin", "Sabine", "Monika", "Ursula", "Petra",
    "Lukas", "Jonas", "Felix", "Paul", "Thomas", "Michael", "Stefan", "Andreas", "Jürgen", "Klaus",
]  # fmt: skip
LAST_DE = [
    "Müller", "Schmidt", "Schneider", "Fischer", "Weber", "Meyer", "Wagner", "Becker", "Schulz",
    "Hoffmann", "Schäfer", "Koch", "Bauer", "Richter", "Klein", "Wolf", "Schröder", "Neumann",
]  # fmt: skip
FIRST_EN = [
    "Emily", "Olivia", "Grace", "Hannah", "Chloe", "James", "Daniel", "Ryan", "Oliver", "Samuel",
    "Priya", "Arjun", "Mateo", "Lucía", "Ana", "Mehmet", "Elif", "Tomasz", "Kasia", "Wei",
]  # fmt: skip
LAST_EN = [
    "Smith", "Taylor", "Brown", "Wilson", "Evans", "Walker", "Patel", "Sharma", "García",
    "Rossi", "Kowalski", "Yılmaz", "Chen", "Novak", "O'Brien", "Murphy", "Jensen", "Silva",  # noqa: RUF001 (Turkish dotless i)
]  # fmt: skip
STREETS = [
    "Hauptstraße", "Bahnhofstraße", "Gartenstraße", "Lindenweg", "Schillerstraße", "Goethestraße",
    "Ringstraße", "Bergstraße", "Kirchweg", "Am Sportplatz", "Mozartstraße", "Wiesenweg",
]  # fmt: skip
CITIES = [
    ("Bremen", "281"), ("Hannover", "301"), ("Kassel", "341"), ("Leipzig", "041"),
    ("Mainz", "551"), ("Freiburg", "791"), ("Augsburg", "861"), ("Kiel", "241"),
]  # fmt: skip

TARIFFS = {
    # tariff: (energy price ct/kWh, base price EUR/month, notice days)
    "basic_supply": (40.0, 14.0, 14),
    "special": (32.0, 12.0, 30),
}


def iban_check_digits(country: str, bban: str) -> str:
    """ISO 13616 check digits (mod 97)."""
    digits = "".join(str(int(ch, 36)) for ch in bban + country + "00")
    return f"{98 - int(digits) % 97:02d}"


def synthetic_iban(rng: random.Random) -> str:
    """A German-format IBAN whose check digits are wrong on purpose.

    It looks real to a language model but can never match a real account.
    """
    bban = "".join(rng.choice("0123456789") for _ in range(18))
    valid = iban_check_digits("DE", bban)
    wrong = f"{(int(valid) + rng.randint(1, 96)) % 97 + 2:02d}"
    if wrong == valid:
        wrong = f"{(int(valid) + 1) % 97 + 2:02d}"
    return f"DE{wrong}{bban}"


def iban_is_valid(iban: str) -> bool:
    iban = iban.replace(" ", "").upper()
    if len(iban) < 5:
        return False
    rearranged = iban[4:] + iban[:4]
    try:
        return int("".join(str(int(ch, 36)) for ch in rearranged)) % 97 == 1
    except ValueError:
        return False


def monthly_installment(annual_kwh: int, energy_ct: float, base_eur: float) -> int:
    return round((annual_kwh * energy_ct / 100 + base_eur * 12) / 12)


def _unique(rng: random.Random, used: set[str], make) -> str:
    while True:
        value = make(rng)
        if value not in used:
            used.add(value)
            return value


def random_address(rng: random.Random, shift: shifted.Shift | None = None) -> Address:
    new = shift is not None and shift.names
    city, prefix = rng.choice(shifted.CITIES if new else CITIES)
    return Address(
        street=rng.choice(shifted.STREETS if new else STREETS),
        house_number=str(rng.randint(1, 120)),
        postcode=f"{prefix}{rng.randint(0, 99):02d}",
        city=city,
    )


def _readings(
    rng: random.Random, malo_id: str, annual_kwh: int, start: date, today: date
) -> list[MeterReading]:
    """Yearly readings from contract start, the last one 30-330 days before today."""
    readings, value = [], rng.randint(1_000, 60_000)
    day = start
    while day < today - timedelta(days=30):
        readings.append(
            MeterReading(malo_id, day, value, rng.choice(["operator", "customer", "estimate"]))
        )
        days = rng.randint(330, 400)
        value += round(annual_kwh * days / 365 * rng.uniform(0.85, 1.15))
        day += timedelta(days=days)
    return readings


def generate_world(
    seed: int, today: date, n_customers: int = 30, shift: shifted.Shift | None = None
) -> Database:
    rng = random.Random(seed)
    db = Database()
    extra = random.Random(f"shift-{seed}")  # the draws of `rng` stay the same with a shift
    if shift is not None:
        db.terms = shift.terms(extra)
    names = {"de": (FIRST_DE, LAST_DE), "en": (FIRST_EN, LAST_EN)}
    if shift is not None and shift.names:
        names = {
            "de": (shifted.FIRST_DE, shifted.LAST_DE),
            "en": (shifted.FIRST_EN, shifted.LAST_EN),
        }
    used: set[str] = set()
    for _ in range(n_customers):
        language = "de" if rng.random() < 0.7 else "en"
        first, last = names[language]
        name = f"{rng.choice(first)} {rng.choice(last)}"
        cid = _unique(rng, used, lambda r: f"K-{r.randint(1_000_000, 9_999_999)}")
        birth = date(rng.randint(1945, 2004), rng.randint(1, 12), rng.randint(1, 28))
        home = random_address(rng, shift)
        db.customers[cid] = Customer(cid, name, birth, home, language)

        malo = _unique(
            rng, used, lambda r: "5" + "".join(r.choice("0123456789") for _ in range(10))
        )
        meter = _unique(rng, used, lambda r: f"1MWE{r.randint(10_000_000, 99_999_999)}")
        annual = rng.randrange(1_200, 5_200, 50)
        db.meter_points[malo] = MeterPoint(malo, meter, home, annual)

        tariff = "basic_supply" if rng.random() < 0.4 else "special"
        energy_ct, base_eur, notice = TARIFFS[tariff]
        start = today - timedelta(days=rng.randint(60, 5 * 365))
        min_term_end = None
        if tariff == "special":
            months = rng.choice([12, 24])
            min_term_end = date(
                start.year + (start.month - 1 + months) // 12,
                (start.month - 1 + months) % 12 + 1,
                min(start.day, 28),
            )
        contract_id = _unique(rng, used, lambda r: f"V-{r.randint(10_000_000, 99_999_999)}")
        contract = db.contracts[contract_id] = Contract(
            contract_id=contract_id,
            customer_id=cid,
            malo_id=malo,
            tariff=tariff,
            start_date=start,
            min_term_end=min_term_end,
            notice_days=notice,
            status="active",
            installment_eur=0,
            energy_price_ct=energy_ct,
            base_price_eur=base_eur,
        )
        if shift is not None:
            shift.apply_terms(contract, extra)
        contract.installment_eur = monthly_installment(
            annual, contract.energy_price_ct, contract.base_price_eur
        )
        db.readings.extend(_readings(rng, malo, annual, start, today))
        if rng.random() < 0.85:
            db.bank_accounts[cid] = BankAccount(cid, synthetic_iban(rng), name)
    return db
