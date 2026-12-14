"""How much of a customer turn survives speech recognition (VOICE.md, metrics; issue #25).

- **WER / CER**: word and character error rate of the transcript against what the customer
  said, after normalisation: lower case, no punctuation, and digits separated by spaces,
  dots or dashes joined ("K 4 8 1 5" and "K-4815" both become "k4815"). Without that,
  WER would mostly count formatting, not mishearing.
- **Entity accuracy**: of the task's values that the customer said (customer ID, birth date,
  meter number, postcode, reading, amount, dates, IBAN), the share that can still be found
  in the transcript. Dates are compared as dates, IDs and IBANs as letters and digits,
  plain numbers as whole numbers.

Pure Python, no audio dependencies.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from datetime import date
from typing import Any

from stromdesk.text import find_dates

_DIGIT_JOIN = re.compile("(?<=\\d)[\\s.,'\u2009\u202f-]+(?=\\d)")  # thin spaces too
_LETTER_DIGIT = re.compile(r"(?<=\b[A-Za-z])[\s-]+(?=\d)")  # "K 4815" -> "K4815"


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = _LETTER_DIGIT.sub("", _DIGIT_JOIN.sub("", text))
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def _edits(a: Sequence[Any], b: Sequence[Any]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def error_counts(reference: str, hypothesis: str) -> dict[str, int]:
    """Edit distances and reference lengths for WER and CER, to be summed over a corpus."""
    r, h = normalise(reference), normalise(hypothesis)
    return {
        "word_edits": _edits(r.split(), h.split()),
        "words": len(r.split()),
        "char_edits": _edits(r, h),
        "chars": len(r),
    }


def rates(counts: Iterable[dict[str, int]]) -> dict[str, float | None]:
    total: dict[str, int] = {}
    for c in counts:
        for k, v in c.items():
            total[k] = total.get(k, 0) + v
    return {
        "wer": round(total["word_edits"] / total["words"], 4) if total.get("words") else None,
        "cer": round(total["char_edits"] / total["chars"], 4) if total.get("chars") else None,
    }


# entities -----------------------------------------------------------------------

_ID_KEYS = ("customer_id", "meter_number", "iban")


def task_values(task) -> dict[str, Any]:
    """The values in a task that a caller may say and the agent has to get right."""
    k, w = task.knows, task.wants
    out: dict[str, Any] = {}
    for key in ("customer_id", "birth_date", "meter_number", "postcode"):
        if k.get(key) is not None:
            out[key] = k[key]
    for key in ("reading_kwh", "reading_date", "installment_eur", "move_out_date", "end_date"):
        if w.get(key) is not None:
            out[key] = w[key]
    if w.get("iban"):
        out["iban"] = w["iban"]
    if w.get("new_address") is not None:
        out["new_postcode"] = w["new_address"].postcode
    return out


def _squash(text: str) -> str:
    return re.sub(r"[^0-9A-Z]", "", unicodedata.normalize("NFC", text).upper())


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+", _DIGIT_JOIN.sub("", text)))


def contains(text: str, key: str, value: Any) -> bool:
    """Is `value` stated in `text`?"""
    if isinstance(value, date):
        return value in find_dates(text)
    if key in _ID_KEYS:
        target = _squash(str(value))
        if key == "customer_id":  # the K prefix is often dropped or misheard
            target = re.sub(r"\D", "", target)
        return bool(target) and target in _squash(text)
    return str(value) in _numbers(text)


def entity_hits(said: str, heard: str, values: dict[str, Any]) -> list[tuple[str, bool]]:
    """For each value stated in what was said: was it still in what was heard?"""
    return [(k, contains(heard, k, v)) for k, v in values.items() if contains(said, k, v)]


def voice_metrics(envs) -> dict[str, Any]:
    """WER, CER and entity accuracy over every transcribed customer turn of finished episodes."""
    counts: dict[str, list[dict[str, int]]] = {}
    hits: dict[str, list[bool]] = {}
    for env in envs:
        values = task_values(env.task)
        for m in env.episode.messages:
            if m.role != "customer" or m.heard is None:
                continue
            counts.setdefault(m.language or "?", []).append(error_counts(m.text, m.heard))
            for key, ok in entity_hits(m.text, m.heard, values):
                hits.setdefault(key, []).append(ok)
    every = [ok for v in hits.values() for ok in v]
    return {
        "turns": sum(len(c) for c in counts.values()),
        "by_language": {lang: {"turns": len(c), **rates(c)} for lang, c in sorted(counts.items())},
        "entity_accuracy": round(sum(every) / len(every), 4) if every else None,
        "entity_accuracy_by_kind": {
            k: {"n": len(v), "accuracy": round(sum(v) / len(v), 4)} for k, v in sorted(hits.items())
        },
    }
