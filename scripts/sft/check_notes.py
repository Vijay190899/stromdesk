"""The working notes of a model on the dev split, checked against the correct ones (EXP-019).

    uv run python scripts/sft/check_notes.py --out docs/results/stage4/notes-demo-v3.json \
        docs/results/stage4/notes-dev-sft-demo-v3-s0.json ...

The correct note of a task is the one the demonstrator writes there (ADR-0023). Each task that
needs a calculation gets one result: the same note, a different note (with the same or another
conclusion, the part after the last semicolon), or none. Failed tasks are listed with both notes,
so that wrong arithmetic can be told from a right note that the action contradicts.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from stromdesk.demonstrator import run_demonstrator


def conclusion(note: str) -> str:
    return note.rsplit(";", 1)[-1].strip()


def compare(expected: list[str], written: list[str]) -> str:
    if not written:
        return "no note"
    if written == expected:
        return "correct"
    if conclusion(written[-1]) == conclusion(expected[-1]):
        return "differs, same conclusion"
    return "differs, other conclusion"


def check(report: dict, expected: dict[str, list[str]]) -> dict:
    written = {t["task"]: [text for _, text in t["notes"]] for t in report["transcripts"]}
    counts: dict[str, Counter[str]] = {}
    unexpected, cases = 0, []
    for e in report["episodes"]:
        want, got = expected[e["task"]], written[e["task"]]
        if not want:
            unexpected += bool(got)
            continue
        result = compare(want, got)
        counts.setdefault(e["intent"], Counter())[result] += 1
        if result != "correct" or e["reward"] < 1:
            row = {"task": e["task"], "intent": e["intent"], "passed": e["reward"] == 1}
            cases.append(row | {"result": result, "correct_note": want, "written": got})
    return {
        "by_intent": {k: dict(sorted(v.items())) for k, v in sorted(counts.items())},
        "notes_where_none_is_needed": unexpected,
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reports = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in args.reports}
    tasks = {e["task"] for r in reports.values() for e in r["episodes"]}
    expected = {
        t: [text for _, text in run_demonstrator(int(t[1:]), notes=True)[0].episode.notes]
        for t in tasks
    }
    out = {name: check(r, expected) for name, r in reports.items()}
    for name, r in out.items():
        print(name, r["by_intent"], "unneeded:", r["notes_where_none_is_needed"])
        for c in r["cases"]:
            if not c["passed"]:
                print("  failed", json.dumps(c, ensure_ascii=False))
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
