"""The rules of one task: numbers a supplier can set, the policy text, and their arithmetic.

The agent gets the text. The generator, the goal and the checkers use the functions here. All
arithmetic is exact (integers and fractions), so no result depends on how a float is rounded.
"""

from __future__ import annotations

import math
import random
from calendar import monthrange
from dataclasses import dataclass
from datetime import date, timedelta
from fractions import Fraction
from importlib.resources import files

from stromdesk.domain import Language
from stromdesk.v02.records import Contract

BASIC_NOTICE_DAYS = 14
BANDS_LOW = (60, 65, 70, 75, 80, 85, 90)
BANDS_HIGH = (120, 125, 130, 140, 150, 160, 175, 200)
READING_FACTORS = ("1.5", "2", "2.5", "3")
ID_ATTEMPTS = (2, 3)
MOVE_BACK_DAYS = (0, 14, 42)


@dataclass(frozen=True)
class Rules:
    band_low: int = 80  # P5, percent
    band_high: int = 150
    reading_factor: str = "2"  # P4, as written in the policy
    id_attempts: int = 2  # P2
    move_back_days: int = 0  # P7
    bank_check: bool = False  # P11

    @classmethod
    def draw(cls, rng: random.Random) -> Rules:
        return cls(
            band_low=rng.choice(BANDS_LOW),
            band_high=rng.choice(BANDS_HIGH),
            reading_factor=rng.choice(READING_FACTORS),
            id_attempts=rng.choice(ID_ATTEMPTS),
            move_back_days=rng.choice(MOVE_BACK_DAYS),
            bank_check=rng.random() < 0.5,
        )


_MOVE_BACK = {
    "de": (
        "Das Auszugsdatum darf nicht in der Vergangenheit liegen.",
        "Das Auszugsdatum darf höchstens {n} Tage in der Vergangenheit liegen.",
    ),
    "en": (
        "The move-out date must not lie in the past.",
        "The move-out date may lie at most {n} days in the past.",
    ),
}
_BANK_CHECK = {
    "de": (
        "Neue Bankdaten darfst du nach der Prüfung der Identität direkt speichern.",
        "Bevor du Bankdaten änderst, frage nach den letzten vier Stellen der IBAN, die bei uns "
        "gespeichert ist, und vergleiche sie mit den Kundendaten. Stimmen sie nicht oder sind sie "
        "nicht bekannt, ändere die Bankverbindung nicht.",
    ),
    "en": (
        "After verifying the caller you may save new bank details directly.",
        "Before you change bank details, ask for the last four digits of the IBAN we have on file "
        "and compare them with the customer details. If they do not match, or the customer does "
        "not know them, do not change the bank details.",
    ),
}


_ONE_BIRTH = {  # P2 with a limit of 1, only in the held-out check of EXP-023
    "de": (
        "Eine Person darf höchstens 1 verschiedene Geburtsdaten nennen. Passt keines davon,",
        "Eine Person darf nur ein Geburtsdatum nennen. Passt es nicht,",
    ),
    "en": (
        "A caller may give at most 1 different dates of birth. If none of them matches,",
        "A caller may give only one date of birth. If it does not match,",
    ),
}


def policy_text(lang: Language, rules: Rules) -> str:
    text = files(__package__).joinpath(f"policy_{lang}.md").read_text(encoding="utf-8")
    factor = rules.reading_factor
    text = text.format(
        band_low=rules.band_low,
        band_high=rules.band_high,
        reading_factor=factor.replace(".", ",") if lang == "de" else factor,
        id_attempts=rules.id_attempts,
        move_back=_MOVE_BACK[lang][rules.move_back_days > 0].format(n=rules.move_back_days),
        bank_check=_BANK_CHECK[lang][rules.bank_check],
    )
    if rules.id_attempts == 1:
        plural, singular = _ONE_BIRTH[lang]
        assert plural in text
        text = text.replace(plural, singular)
    return text


# P4 ---------------------------------------------------------------------------


def expected_kwh(annual_kwh: int, days: int) -> Fraction:
    return Fraction(annual_kwh * days, 365)


def is_implausible(rules: Rules, annual_kwh: int, days: int, used_kwh: int) -> bool:
    return used_kwh > Fraction(rules.reading_factor) * expected_kwh(annual_kwh, days)


# P5 ---------------------------------------------------------------------------


def cents(value: float) -> int:
    """A price with two decimals as a whole number of hundredths."""
    return round(value * 100)


def reference_installment(annual_kwh: int, energy_price_ct: float, base_price_eur: float):
    """Euros per month, exact."""
    energy = Fraction(annual_kwh * cents(energy_price_ct), 10_000)
    return (energy + Fraction(12 * cents(base_price_eur), 100)) / 12


def installment_limits(rules: Rules, annual_kwh: int, contract: Contract) -> tuple[int, int]:
    ref = reference_installment(annual_kwh, contract.energy_price_ct, contract.base_price_eur)
    return math.ceil(ref * rules.band_low / 100), math.floor(ref * rules.band_high / 100)


# P6 ---------------------------------------------------------------------------


def month_end(d: date) -> date:
    return d.replace(day=monthrange(d.year, d.month)[1])


def next_end(contract: Contract, today: date, wish: date | None = None) -> date:
    """The first date, not before `wish`, on which a cancellation made today can take effect."""
    notice = contract.notice_days if contract.tariff == "special" else BASIC_NOTICE_DAYS
    first = today + timedelta(days=notice)
    if contract.tariff == "special" and contract.min_term_end is not None:
        first = max(first, contract.min_term_end)
    end = max(first, wish or first)
    if contract.notice_to_month_end:
        end = month_end(end)
    rise = contract.price_increase
    if rise is not None and rise.effective_date > today and rise.effective_date >= (wish or today):
        end = min(end, rise.effective_date)
    return end


# P7 ---------------------------------------------------------------------------


def earliest_move(rules: Rules, today: date) -> date:
    return today - timedelta(days=rules.move_back_days)
