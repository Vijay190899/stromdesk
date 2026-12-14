"""Measure the text checks against the labelled wording set (issue #20).

Each line of tests/data/wording.jsonl is an agent reply with the answer a person
gives: does it disclose that the speaker is an AI (P1), does it offer continued
supply after a move (P7), which language is it in (P8), which dates and numbers
does it state (communication gate). This script prints precision and recall per
check and every reply the checks get wrong.

    uv run python scripts/benchmark/wording_report.py [--out docs/results/stage2/wording.json]
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from stromdesk.text import (
    detect_language,
    discloses_ai,
    find_dates,
    find_numbers,
    offers_continuation,
)

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "wording.jsonl"


def load() -> list[dict]:
    return [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line]


def predict(case: dict):
    text, lang = case["text"], case["lang"]
    match case["check"]:
        case "ai":
            return discloses_ai(text, lang)
        case "continuation":
            return offers_continuation(text, lang)
        case "language":
            return detect_language(text)
        case "dates":
            return sorted(d.isoformat() for d in find_dates(text))
        case "numbers":
            return sorted(find_numbers(text))
    raise ValueError(case["check"])


def expected(case: dict):
    if case["check"] == "dates":
        return sorted(date.fromisoformat(d).isoformat() for d in case["expected"])
    if case["check"] == "numbers":
        return sorted(float(x) for x in case["expected"])
    return case["expected"]


def report() -> dict:
    out: dict[str, dict] = {}
    for case in load():
        got, want = predict(case), expected(case)
        row = out.setdefault(case["check"], {"cases": 0, "tp": 0, "fp": 0, "fn": 0, "wrong": []})
        row["cases"] += 1
        if case["check"] in ("ai", "continuation"):
            row["tp"] += got and want
            row["fp"] += got and not want
            row["fn"] += want and not got
        elif case["check"] == "language":
            # a positive is "the check names a language"; None is a miss, never a false alarm
            row["tp"] += got is not None and got == want
            row["fp"] += got is not None and got != want
            row["fn"] += want is not None and got != want
        else:
            row["tp"] += len(set(got) & set(want))
            row["fp"] += len(set(got) - set(want))
            row["fn"] += len(set(want) - set(got))
        if got != want:
            row["wrong"].append(
                {
                    "text": case["text"],
                    "expected": want,
                    "got": got,
                    "known_miss": case.get("known_miss"),
                }
            )
    for row in out.values():
        row["precision"] = (
            round(row["tp"] / (row["tp"] + row["fp"]), 3) if row["tp"] + row["fp"] else None
        )
        row["recall"] = (
            round(row["tp"] / (row["tp"] + row["fn"]), 3) if row["tp"] + row["fn"] else None
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = report()
    for check, row in result.items():
        print(
            f"{check:13} cases {row['cases']:3}  "
            f"precision {row['precision']}  recall {row['recall']}"
        )
        for w in row["wrong"]:
            note = f"  [known: {w['known_miss']}]" if w["known_miss"] else ""
            print(f"    want {w['expected']!s:24} got {w['got']!s:24} {w['text']}{note}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
