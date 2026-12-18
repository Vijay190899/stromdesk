"""The README charts are drawn from committed result files and must match them."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("charts", ROOT / "scripts/plots/readme_charts.py")
charts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(charts)


def test_committed_charts_are_up_to_date():
    drawn = {"sft-v01": (charts.sft_chart, charts.sft_data())}
    drawn["learned-v01"] = (charts.audit_chart, charts.audit_data())
    for name, (draw, data) in drawn.items():
        for lang, suffix in (("en", ""), ("de", "-de")):
            for mode, theme in charts.THEMES.items():
                path = ROOT / "assets/charts" / f"{name}{suffix}-{mode}.svg"
                assert path.read_text(encoding="utf-8") == draw(data, theme, lang), path.name


def test_charts_show_the_published_numbers():
    rows = {key: (text, voice) for key, text, voice in charts.sft_data()["rows"]}
    assert round(100 * rows["v3"][0][0], 1) == 99.7 and round(100 * rows["v3"][1][0], 1) == 87.0
    assert round(100 * rows["zero"][0][0], 1) == 16.6
    audit = {key: rest for key, *rest in charts.audit_data()["rows"]}
    assert [k for k, r in audit.items() if r[-1]] == ["wording", "i4-notice", "all"]
