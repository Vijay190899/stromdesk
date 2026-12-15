"""Reading the caller's details out of a transcript (issue #32, EXP-015).

The demonstrator knows from the task what the caller will say. On the voice track that would be
hidden knowledge: what the agent gets is the transcript. These functions find the caller's
identity details in it, the way a careful agent would: a customer number is `K-` and seven
digits (the tool description says so), so "A9462643" or "8 7 9 6 7 4 9" is still readable and
six digits are not. What cannot be read is `None`, and the agent has to ask again.

`repair` undoes the ways Whisper writes a number it heard correctly: "48.809 und 80" for 48.889
(German says the units before the tens), "45,005, 189" for 45,589, "2020. 7" for 2027. The
patterns were found in the dev transcripts of EXP-014; they say how the recogniser formats
numbers, nothing about a single task.

`misheard_request` is the other half. The scripted customer of benchmark v0.1 repeats identity
details when asked, but never the request itself (the reading, the IBAN, the new address). If
one of those values is not in the transcript, no agent can complete the task except by luck.
"""

from __future__ import annotations

import re
from datetime import date

from stromdesk.tasks import Task
from stromdesk.text import find_dates
from stromdesk.voice.metrics import _DIGIT_JOIN, _canonical, _squash, contains

_SENTENCE = re.compile(r"[.?!]\s+(?=\D)")
_NAME = re.compile(
    r"(?:ich heiße|mein name ist|my name is|\bi'm|\bi am)\s+"
    r"(?P<name>[^\d,.]+?)\s*[,.]?\s*(?:postleitzahl|plz|post\s?code)\D{0,3}(?P<code>[\d\s.,-]+)",
    re.I,
)
_METER = re.compile(r"1MWE\d{8}(?!\d)")

_UNITS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_TEENS = (
    *("ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen"),
    *("seventeen", "eighteen", "nineteen"),
)
_TENS = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_CARDINAL = {w: i for i, w in enumerate(_UNITS + _TEENS, 1)}
_CARDINAL |= {w: 10 * i for i, w in enumerate(_TENS, 2)}
_CARDINAL |= {f"{t} {u}": _CARDINAL[t] + _CARDINAL[u] for t in _TENS for u in _UNITS}
_CARDINAL |= {f"{o} {u}": _CARDINAL[u] for o in ("oh", "o") for u in _UNITS}
_IRREGULAR = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth")
_ORDINAL = {w: i for i, w in enumerate(_IRREGULAR, 1)}
_ORDINAL |= {f"{w}th": i for i, w in enumerate(_TEENS, 10)} | {"twelfth": 12}
_ORDINAL |= {"twentieth": 20, "thirtieth": 30, "thirty first": 31}
_ORDINAL |= {f"twenty {w}": 20 + _ORDINAL[w] for w in _IRREGULAR}


def _any(words: dict[str, int]) -> str:
    return "|".join(sorted(words, key=len, reverse=True))


_CENTURY_YEAR = re.compile(rf"\b(nineteen|twenty)\s+({_any(_CARDINAL)})\b", re.I)
_THOUSAND_YEAR = re.compile(rf"\btwo thousand(?:\s+and)?(?:\s+({_any(_CARDINAL)}))?\b", re.I)
_DAY = re.compile(rf"\b({_any(_ORDINAL)})\b", re.I)


_REPAIRS: list[tuple[re.Pattern[str], str]] = [
    # "48.809 und 80" = 48.889, "9 und 80" = 89, "2007 und 20" = 2027
    (re.compile(r"(?<![\d.])(\d[\d.]*(?=0\d\s)|)0?(\d)\s+und\s+([2-9])0\b(?!\.\d)"), r"\1\3\2"),
    # "ein und 50.549" = 51.549, "4 und 20.05.1947" = 24.05.1947
    (re.compile(r"\b(?:ein|1)\s+und\s+([2-9])0(?=\.\d)", re.I), r"\g<1>1"),
    (re.compile(r"\b([2-9])\s+und\s+([2-9])0(?=\.\d)"), r"\2\1"),
    # "45,005, 189" = 45,589 and "50,600, 182" = 50,682
    (re.compile(r"\b(\d{1,3}),?00(\d)[,.]\s*1(\d\d)\b"), r"\1\2\3"),
    (re.compile(r"\b(\d{1,3}),(\d)00,\s*1(\d\d)\b"), r"\1\2\3"),
    # "2020. 7" = 2027 and "August 20, 27" = August 2027
    (re.compile(r"\b20([1-9])0[.,]\s*([1-9])\b(?![\d,.]\d)"), r"20\1\2"),
    (re.compile(r"(?<=[a-z] )20, ([1-9]\d)\b(?![\d,.]\d)"), r"20\1"),
]


def repair(text: str) -> str:
    """Numbers the recogniser split apart, put back together (see the module docstring)."""
    for pattern, replacement in _REPAIRS:
        text = pattern.sub(replacement, text)
    return text


def _dates(text: str) -> set[date]:
    """Dates as `find_dates`, also with a comma after the day and in English words."""
    text = text.replace(",", " ")
    spelled = " ".join(text.replace("-", " ").split())
    spelled = _CENTURY_YEAR.sub(
        lambda m: str(100 * _CARDINAL[m[1].lower()] + _CARDINAL[m[2].lower()]), spelled
    )
    spelled = _THOUSAND_YEAR.sub(
        lambda m: str(2000 + (_CARDINAL[m[1].lower()] if m[1] else 0)), spelled
    )
    spelled = _DAY.sub(lambda m: str(_ORDINAL[m[1].lower()]), spelled)
    return find_dates(text) | find_dates(spelled)


def customer_id(text: str) -> str | None:
    """The customer number in `text` (seven digits, whatever letter was heard before them)."""
    for sentence in _SENTENCE.split(text):
        if _dates(sentence) and not re.search(r"\d{7}", sentence):
            continue
        for run in re.findall(r"\d+", _DIGIT_JOIN.sub("", _canonical(sentence))):
            if len(run) == 7:
                return f"K-{run}"
    return None


def birth_date(text: str) -> date | None:
    """The date in an answer to "what is your date of birth?"; None if there is not exactly one."""
    found = _dates(repair(text))
    return found.pop() if len(found) == 1 else None


def meter_number(text: str) -> str | None:
    m = _METER.search(_squash(text))
    return m[0] if m else None


def name_and_postcode(text: str) -> tuple[str, str] | None:
    m = _NAME.search(_canonical_digits(repair(text)))
    if not m:
        return None
    code = re.sub(r"\D", "", m["code"])
    return (" ".join(m["name"].split()), code) if len(code) == 5 else None


def _canonical_digits(text: str) -> str:
    """Digits written as words turned into digits, the rest (and its case) unchanged."""
    return re.sub(r"[^\W\d_]+", lambda w: c if (c := _canonical(w[0])).isdigit() else w[0], text)


def _letters(text: object) -> str:
    return re.sub(r"[\W_]", "", str(text).casefold())


def misheard_request(task: Task, opening: str) -> list[str]:
    """The values of the caller's request that the transcript of the opening does not contain.

    Dates, numbers and IBANs are compared as such, in the transcript as written or after
    `repair`; of an IBAN only the 20 digits count, since all of them start with DE. Names and
    addresses are compared by their letters and digits. Empty for contacts that end
    before the request matters (C1, C2, complaints).
    """
    if {"C1", "C2"} & set(task.complications) or task.intent == "I7":
        return []
    w, missing = task.wants, []
    versions = (opening, repair(opening))

    def stated(*parts: object) -> bool:
        needle = "".join(_letters(p) for p in parts)
        return any(needle in _letters(v) for v in versions)

    for key in ("reading_date", "move_out_date", "end_date"):
        if w.get(key) and not any(w[key] in _dates(v) for v in versions):
            missing.append(key)
    for key in ("reading_kwh", "installment_eur"):
        if w.get(key) is not None and not any(contains(v, key, w[key]) for v in versions):
            missing.append(key)
    if w.get("iban") and w["iban"][2:] not in re.sub(r"\D", "", _canonical(opening)):
        missing.append("iban")
    if w.get("holder") and not stated(w["holder"]):
        missing.append("holder")
    if a := w.get("new_address"):
        if not stated(a.street, a.house_number):
            missing.append("new_street")
        if not stated(a.postcode, a.city):
            missing.append("new_city")
    return missing
