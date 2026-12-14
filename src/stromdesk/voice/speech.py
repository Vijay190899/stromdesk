"""Customer text as a caller would say it, for TTS (ADR-0018).

The scripted customer writes identifiers compactly ("K-1440326", "DE83 3373 ..."). A TTS
voice reads those as numbers ("one million four hundred forty thousand ..."), which no caller
does and which ASR then writes back in odd ways. Callers read identifiers out one character
at a time, so before synthesis:

- customer IDs, meter numbers and digit runs of 9 or more are read character by character;
- IBANs are read in groups of four, character by character;
- a 5-digit postcode after "Postleitzahl", "PLZ" or "postcode" is read digit by digit;
- "kWh" is said as "Kilowattstunden" / "kilowatt hours";
- in English dates, the year is said as people say it ("nineteen seventy-seven"), because
  the TTS voices read "1977" in a way callers do not, and ASR then writes "19, 177".

Amounts, readings and dates stay as they are: those are said as numbers. The episode keeps
the original text; only the audio uses this form.
"""

from __future__ import annotations

import re

from stromdesk.domain import Language

_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[0-9A-Z]{4}){2,7}(?: ?[0-9A-Z]{1,3})?\b")
_CUSTOMER_ID = re.compile(r"\bK-? ?(\d{6,8})\b")
_METER = re.compile(r"\b\d[A-Z]{2,4}\d{5,10}\b")
_LONG_DIGITS = re.compile(r"\b\d{9,}\b")
_POSTCODE = re.compile(
    r"\b(Postleitzahl|PLZ|postcode|post code|zip code)(\s+(?:ist|is)?\s*)(\d{5})\b", re.I
)


_KWH = re.compile(r"\bkWh\b")
_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
_EN_DATE_YEAR = re.compile(rf"\b((?:{_MONTHS}) \d{{1,2}},? |\d{{1,2}} (?:{_MONTHS}),? )(\d{{4}})\b")
_ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _two(n: int) -> str:
    if n < 20:
        return _ONES[n]
    return _TENS[n // 10] + ("" if n % 10 == 0 else "-" + _ONES[n % 10])


def english_year(year: int) -> str:
    """A year as English speakers say it: 1977 -> nineteen seventy-seven."""
    hi, lo = divmod(year, 100)
    if 2000 <= year < 2010:
        return "two thousand" + ("" if lo == 0 else " and " + _ONES[lo])
    if lo == 0:
        return _two(hi) + " hundred"
    return _two(hi) + " " + ("oh " + _ONES[lo] if lo < 10 else _two(lo))


def _spell(chars: str) -> str:
    return " ".join(c for c in chars if not c.isspace() and c != "-")


def _iban(m: re.Match) -> str:
    compact = m.group(0).replace(" ", "")
    return ", ".join(_spell(compact[i : i + 4]) for i in range(0, len(compact), 4))


def speakable(text: str, language: Language) -> str:
    """`text` with identifiers, units and years written the way a caller says them."""
    text = _IBAN.sub(_iban, text)
    text = _CUSTOMER_ID.sub(lambda m: "K " + _spell(m.group(1)), text)
    text = _METER.sub(lambda m: _spell(m.group(0)), text)
    text = _LONG_DIGITS.sub(lambda m: _spell(m.group(0)), text)
    text = _POSTCODE.sub(lambda m: m.group(1) + m.group(2) + _spell(m.group(3)), text)
    text = _KWH.sub("Kilowattstunden" if language == "de" else "kilowatt hours", text)
    if language == "en":
        text = _EN_DATE_YEAR.sub(lambda m: m.group(1) + english_year(int(m.group(2))), text)
    return text
