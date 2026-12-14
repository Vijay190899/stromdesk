"""The labelled wording set (tests/data/wording.jsonl, issue #20).

Every reply must get the label a person gives it, except the known misses, which
are documented limits of the checks and must keep failing until a fix removes them.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark" / "wording_report.py"
spec = importlib.util.spec_from_file_location("wording_report", SCRIPT)
wording = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wording)

CASES = wording.load()


def _param(case: dict):
    marks = (
        [pytest.mark.xfail(strict=True, reason=case["known_miss"])] if "known_miss" in case else []
    )
    return pytest.param(case, id=f"{case['check']}-{case['lang']}-{case['text'][:40]}", marks=marks)


@pytest.mark.parametrize("case", [_param(c) for c in CASES])
def test_wording_case(case):
    assert wording.predict(case) == wording.expected(case)


def test_every_check_is_covered_in_both_languages():
    seen = {(c["check"], c["lang"]) for c in CASES}
    for check in ("ai", "continuation", "language", "dates", "numbers"):
        assert {(check, "de"), (check, "en")} <= seen


def test_report_counts_every_case():
    report = wording.report()
    assert sum(row["cases"] for row in report.values()) == len(CASES)
    assert report["ai"]["precision"] < 1  # the known miss is a false alarm
