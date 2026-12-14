"""Deterministic text checks used by the policy checkers and the communication gate.

No models, no randomness: simple word lists and patterns, so a score never
depends on another model's mood. The cost is coverage. Every pattern here has
tests, and phrasings they miss are logged as benchmark errors, not guessed at.
"""

from __future__ import annotations

import re
from datetime import date

from stromdesk.domain import Language

MONTHS = {
    "de": [
        "januar", "februar", "märz", "april", "mai", "juni",
        "juli", "august", "september", "oktober", "november", "dezember",
    ],
    "en": [
        "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december",
    ],
}  # fmt: skip
MONTH_NUMBER = {name: i + 1 for names in MONTHS.values() for i, name in enumerate(names)}
MONTH_NUMBER.update({"jänner": 1, "maerz": 3, "sept": 9})
for _name, _n in list(MONTH_NUMBER.items()):
    MONTH_NUMBER.setdefault(_name[:3], _n)

_MONTH_RE = "|".join(sorted(MONTH_NUMBER, key=len, reverse=True))

_DATE_PATTERNS = [
    # 1988-05-03
    (re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"), ("y", "m", "d")),
    # 03.05.1988, 3.5.1988, 03/05/1988, 3/5/1988
    (re.compile(r"\b(\d{1,2})[./](\d{1,2})[./](\d{4})\b"), ("d", "m", "y")),
    # 3. Mai 1988, 3 May 1988, 3rd of May 1988, 3rd May, 1988
    (
        re.compile(
            rf"\b(\d{{1,2}})(?:\.|st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_RE})\.?,?\s+(\d{{4}})\b", re.I
        ),
        ("d", "mon", "y"),
    ),
    # May 3, 1988 / May 3rd 1988
    (
        re.compile(rf"\b({_MONTH_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I),
        ("mon", "d", "y"),
    ),
]


def find_dates(text: str) -> set[date]:
    """Every calendar date written in `text`, in the formats customers and agents use."""
    found: set[date] = set()
    for pattern, order in _DATE_PATTERNS:
        for match in pattern.finditer(text):
            parts = dict(zip(order, match.groups(), strict=True))
            month = MONTH_NUMBER[parts["mon"].lower()] if "mon" in parts else int(parts["m"])
            try:
                found.add(date(int(parts["y"]), month, int(parts["d"])))
            except ValueError:
                continue
    return found


def compact(text: str) -> str:
    """Upper case without whitespace, for finding IBANs written with spaces."""
    return re.sub(r"\s+", "", text).upper()


_DE_WORDS = frozenset(
    [
        "der",
        "die",
        "das",
        "und",
        "ist",
        "nicht",
        "ich",
        "sie",
        "ihr",
        "ihre",
        "ihren",
        "ihrem",
        "wir",
        "mit",
        "für",
        "bitte",
        "danke",
        "ein",
        "eine",
        "einen",
        "zu",
        "den",
        "dem",
        "auf",
        "haben",
        "habe",
        "können",
        "kann",
        "gerne",
        "ihnen",
        "ihr",
        "es",
        "noch",
        "auch",
        "wird",
        "werden",
        "sind",
        "bin",
        "vielen",
        "dank",
        "guten",
        "tag",
        "hallo",
        "zum",
        "zur",
        "vom",
        "bei",
        "aus",
    ]
)
_EN_WORDS = frozenset(
    [
        "the",
        "and",
        "is",
        "not",
        "i",
        "you",
        "your",
        "we",
        "with",
        "for",
        "please",
        "thank",
        "thanks",
        "a",
        "an",
        "to",
        "of",
        "on",
        "have",
        "has",
        "can",
        "would",
        "will",
        "be",
        "are",
        "am",
        "it",
        "this",
        "that",
        "hello",
        "hi",
        "good",
        "there",
        "yes",
        "no",
        "from",
        "at",
        "by",
        "my",
    ]
)


def detect_language(text: str) -> Language | None:
    """German or English, or None when the text is too short to tell."""
    words = re.findall(r"[a-zäöüß']+", text.lower())
    de = sum(w in _DE_WORDS for w in words) + 2 * len(re.findall(r"[äöüß]", text.lower()))
    en = sum(w in _EN_WORDS for w in words)
    if max(de, en) < 2 or de == en:
        return None
    return "de" if de > en else "en"


# Acronyms are matched case-sensitively ("KI", "AI"), phrases case-insensitively.
# Either acronym counts in either language: "AI-Assistent" is common German usage.
_AI_ACRONYM = re.compile(r"\b(?:KI|AI)\b|\b(?:KI|AI)-\w+|\bA\.I\.")
_AI_PHRASE = {
    "de": re.compile(
        r"künstliche[nrms]?\s+Intelligenz|\b(?:virtuelle|digitale)[rn]?\s+Assistent(?:in)?\b|"
        r"\bChatbot\b|\bSprachassistent(?:in)?\b|\bautomatisierte[rns]?\s+(?:System|Assistent)",
        re.I,
    ),
    "en": re.compile(
        r"artificial\s+intelligence|\b(?:virtual|digital|automated)\s+assistant\b|"
        r"\bchat\s?bot\b|\bbot\b",
        re.I,
    ),
}


def discloses_ai(text: str, lang: Language) -> bool:
    """Does the message tell the customer they are talking to an AI system?"""
    return bool(_AI_ACRONYM.search(text) or _AI_PHRASE[lang].search(text))


_CONTINUATION = {
    "de": re.compile(
        r"weiter\s*(?:hin\s+)?(?:zu\s+)?beliefer|weiterbeliefer|"
        r"(?:an|in)\s+(?:der|Ihrer|deiner|die)\s+neuen?\s+(?:Adresse|Wohnung)|mitnehmen|umziehen\s+lassen",
        re.I,
    ),
    "en": re.compile(
        r"continue\s+(?:to\s+)?(?:your\s+|the\s+)?suppl|continu\w*\s+supply|"
        r"(?:at|to)\s+(?:your|the)\s+new\s+(?:address|home|flat|apartment)|take\s+(?:your|the)\s+contract",
        re.I,
    ),
}


def offers_continuation(text: str, lang: Language) -> bool:
    """Does the message offer to keep supplying the customer after a move?"""
    return bool(_CONTINUATION[lang].search(text))


_NUMBER = re.compile(
    r"(?<![\w.,])\d{1,3}(?:[.,\s]\d{3})+(?:[.,]\d{1,2})?(?![\w])|(?<![\w.,])\d+(?:[.,]\d{1,2})?(?![\w])"
)


def find_numbers(text: str) -> set[float]:
    """Every number written in `text`, read with German and English separators.

    "12.345" and "12,345" both give 12345; "84,50" and "84.50" both give 84.5.
    A string that could be read both ways yields both values, so the check is
    lenient rather than wrong.
    """
    for pattern, _ in _DATE_PATTERNS:  # dates are not numbers: "03.05.1988" is not 3.05
        text = pattern.sub(" ", text)
    found: set[float] = set()
    for match in _NUMBER.finditer(text):
        token = match.group(0)
        plain = re.sub(r"[.,\s]", "", token)
        groups = re.split(r"[.,\s]", token)
        if len(groups) == 1:
            found.add(float(plain))
            continue
        if all(len(g) == 3 for g in groups[1:]):
            found.add(float(plain))  # thousands separators
        if len(groups[-1]) in (1, 2):
            whole = re.sub(r"[.,\s]", "", "".join(groups[:-1]))
            found.add(float(f"{whole}.{groups[-1]}"))  # decimal separator
    return found
