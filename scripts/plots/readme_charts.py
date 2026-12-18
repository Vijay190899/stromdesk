"""Charts for the README, drawn from committed result files (no plotting library needed).

python scripts/plots/readme_charts.py      # writes assets/charts/*.svg

Each chart is written for GitHub's light and dark themes and in English and German. The numbers
come only from files under docs/results; nothing is typed in by hand.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "docs" / "results"
OUT = ROOT / "assets" / "charts"

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
THEMES = {
    # GitHub's page surfaces; series colours checked for colour-vision deficiency on both
    "light": {
        "surface": "#ffffff",
        "text": "#191919",
        "muted": "#666666",
        "grid": "#e8e8e8",
        "axis": "#bdbdbd",
        "series": ["#257de0", "#f47230"],
    },
    "dark": {
        "surface": "#0d1117",
        "text": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#262c36",
        "axis": "#4a515b",
        "series": ["#338ced", "#e76624"],
    },
}


def load(path: str) -> dict:
    return json.loads((RESULTS / path).read_text(encoding="utf-8"))


def pct(x: float, lang: str) -> str:
    s = f"{100 * x:.1f}"
    return (s.replace(".", ",") if lang == "de" else s) + " %"


def pts(x: float, lang: str) -> str:
    s = f"{100 * x:+.1f}".replace("-", "\u2212")
    return s.replace(".", ",") if lang == "de" else s


# data ---------------------------------------------------------------------------------------------


def sft_data() -> dict:
    variance = load("stage4/training-variance.json")
    v3 = load("stage4/compare-demo-v3.json")
    gate = load("stage4/gate-demo-v1.json")["all"]
    voice0 = load("stage3/voice-dev-qwen3.5-2b.json")["metrics"]["pass1"]

    def mean(d: dict) -> tuple[float, float, float]:
        return d["mean"], d["ci"][0], d["ci"][1]

    floors = [
        load("stage2/floors-dev.json")["floors"]["null"]["reward"],
        load("stage2/floors-dev-quick500.json")["floors"]["null"]["reward"],
    ]
    return {
        "rows": [
            (
                "zero",
                (gate["zero_shot"], *gate["zero_shot_ci"]),
                (voice0["mean"], voice0["ci_low"], voice0["ci_high"]),
            ),
            (
                "v1",
                mean(variance["text"]["averaged_over_seeds"]["demo-v1"]),
                mean(variance["voice"]["averaged_over_seeds"]["demo-v1"]),
            ),
            (
                "v2",
                mean(variance["text"]["averaged_over_seeds"]["demo-v2"]),
                mean(variance["voice"]["averaged_over_seeds"]["demo-v2"]),
            ),
            (
                "v3",
                mean(v3["text"]["averaged_over_runs"]["all"]["new"]),
                mean(v3["voice"]["averaged_over_runs"]["all"]["new"]),
            ),
        ],
        "floor": round(sum(floors) / len(floors), 2),  # 17.9 % (dev) and 18.4 % (quick dev)
    }


def audit_data() -> dict:
    s = load("audit/summary.json")
    keys = ["names", "i2-round", "i2-cents", "i2-band", "wording", "i4-notice", "all"]
    return {
        "limit": s["limit"],
        "rows": [
            (k, s["tests"][k]["difference"], *s["tests"][k]["ci95"], s["tests"][k]["depends_on_it"])
            for k in keys
        ],
    }


TEXT = {
    "en": {
        "sft_title": "Benchmark v0.1: share of customer contacts solved",
        "sft_sub": "Qwen3.5-2B, scripted caller, pass@1 with 95 % CI; fine-tuned rows are the "
        "mean of 2\u20133 training runs",
        "text": "Text (1,000 dev tasks)",
        "voice": "Voice over a phone line (500 quick-dev tasks)",
        "floor": "Doing nothing",
        "short": ("text", "voice"),
        "zero": ("Untrained", "zero-shot"),
        "v1": ("Fine-tuned (SFT)", "demo-v1 · 2 runs"),
        "v2": ("+ phone-line conversations", "demo-v2 · 2 runs"),
        "v3": ("+ calculation notes", "demo-v3 · 3 runs"),
        "audit_title": "What the fine-tuned model has learned",
        "audit_sub": "Change in contacts solved when one thing is new to it; demo-v3, 3 runs, "
        "paired, 95 % CI",
        "axis_pts": "percentage points",
        "limit": "Limit set before the runs",
        "depends": "Depends on it",
        "change": "Change",
        "yes": "yes",
        "no": "no",
        "names": "Unseen names, streets, cities",
        "i2-round": "Unseen prices, whole cents",
        "i2-cents": "Unseen prices with decimals",
        "i2-band": "Other instalment limits",
        "wording": "Every caller sentence rewritten",
        "i4-notice": "Notice of 21\u201390 days, not 30",
        "all": "All of these at once",
    },
    "de": {
        "sft_title": "Benchmark v0.1: Anteil gelöster Kundenkontakte",
        "sft_sub": "Qwen3.5-2B, geskripteter Anrufer, pass@1 mit 95-%-KI; feinabgestimmte Zeilen "
        "sind der Mittelwert aus 2\u20133 Trainingsläufen",
        "text": "Text (1.000 Dev-Aufgaben)",
        "voice": "Sprache über eine Telefonleitung (500 Quick-Dev-Aufgaben)",
        "floor": "Nichts tun",
        "short": ("Text", "Sprache"),
        "zero": ("Untrainiert", "Zero-Shot"),
        "v1": ("Feinabgestimmt (SFT)", "demo-v1 · 2 Läufe"),
        "v2": ("+ Telefongespräche", "demo-v2 · 2 Läufe"),
        "v3": ("+ Rechennotizen", "demo-v3 · 3 Läufe"),
        "audit_title": "Was das feinabgestimmte Modell gelernt hat",
        "audit_sub": "Änderung der gelösten Kontakte, wenn eine Sache neu ist; demo-v3, 3 Läufe, "
        "gepaart, 95-%-KI",
        "axis_pts": "Prozentpunkte",
        "limit": "Grenze vor den Läufen festgelegt",
        "depends": "Hängt davon ab",
        "change": "Änderung",
        "yes": "ja",
        "no": "nein",
        "names": "Ungesehene Namen, Straßen, Orte",
        "i2-round": "Ungesehene Preise, ganze Cent",
        "i2-cents": "Ungesehene Preise mit Nachkommastellen",
        "i2-band": "Andere Abschlagsgrenzen",
        "wording": "Jeder Satz des Anrufers neu",
        "i4-notice": "Kündigungsfrist 21\u201390 statt 30 Tage",
        "all": "Alles zusammen",
    },
}


# drawing ------------------------------------------------------------------------------------------


class Svg:
    def __init__(self, width: int, height: int, theme: dict, label: str) -> None:
        self.t, self.parts = theme, []
        self.head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(label)}" '
            f'font-family="{FONT}">'
            f'<rect width="{width}" height="{height}" fill="{theme["surface"]}"/>'
        )

    def text(self, x, y, s, size=13, color="text", anchor="start", weight=400) -> None:
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{self.t[color]}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(s)}</text>'
        )

    def line(self, x1, y1, x2, y2, color="grid", width=1.0, dash=None) -> None:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{self.t.get(color, color)}" stroke-width="{width}"{d}/>'
        )

    def bar(self, x0, x1, y, h, fill, r=4.0) -> None:
        """Square at the baseline, 4 px rounded at the data end."""
        r = min(r, (x1 - x0) / 2, h / 2)
        self.parts.append(
            f'<path d="M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} '
            f'V{y + h - r:.1f} Q{x1:.1f},{y + h:.1f} {x1 - r:.1f},{y + h:.1f} H{x0:.1f} Z" '
            f'fill="{fill}"/>'
        )

    def dot(self, x, y, fill, r=5.0) -> None:
        self.parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" '
            f'stroke="{self.t["surface"]}" stroke-width="2"/>'
        )

    def swatch(self, x, y, fill) -> None:
        self.parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="12" height="12" rx="3" fill="{fill}"/>'
        )

    def render(self) -> str:
        return self.head + "".join(self.parts) + "</svg>\n"


def sft_chart(data: dict, theme: dict, lang: str) -> str:
    tx = TEXT[lang]
    width, left, right = 860, 250, 74
    plot_w = width - left - right
    top, band, bar_h, gap = 104, 54, 14, 2
    rows = data["rows"]
    height = top + band * len(rows) + 46
    x = lambda v: left + plot_w * v  # noqa: E731
    label = (
        f"{tx['sft_title']}. "
        + "; ".join(
            f"{tx[k][0]}: {tx['short'][0]} {pct(t[0], lang)}, {tx['short'][1]} {pct(v[0], lang)}"
            for k, t, v in rows
        )
        + f". {tx['floor']}: {round(100 * data['floor'])} %."
    )
    s = Svg(width, height, theme, label)
    s.text(16, 28, tx["sft_title"], size=16, weight=600)
    s.text(16, 48, tx["sft_sub"], size=12.5, color="muted")
    lx = 16
    for i, key in enumerate(("text", "voice")):
        s.swatch(lx, 62, theme["series"][i])
        s.text(lx + 18, 73, tx[key], size=12.5)
        lx += 18 + 7.2 * len(tx[key]) + 26
    bottom = top + band * len(rows)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        s.line(x(v), top - 4, x(v), bottom, color="grid")
        s.text(
            x(v),
            bottom + 18,
            pct(v, lang).replace(",0", "").replace(".0", ""),
            size=12,
            color="muted",
            anchor="middle",
        )
    for r, (key, *values) in enumerate(rows):
        y0 = top + band * r
        name, sub = tx[key]
        s.text(16, y0 + band / 2 - 2, name, size=13.5, weight=600 if key == "v3" else 400)
        s.text(16, y0 + band / 2 + 15, sub, size=12, color="muted")
        group = 2 * bar_h + gap
        for i, (mean, lo, hi) in enumerate(values):
            y = y0 + (band - group) / 2 + i * (bar_h + gap)
            s.bar(x(0), x(mean), y, bar_h, theme["series"][i])
            c = y + bar_h / 2
            s.line(x(lo), c, x(hi), c, color="text", width=1.5)
            for edge in (lo, hi):
                s.line(x(edge), c - 4, x(edge), c + 4, color="text", width=1.5)
            s.text(x(max(mean, hi)) + 8, c + 4.5, pct(mean, lang), size=12.5)
    fx = x(data["floor"])
    s.line(fx, top - 8, fx, bottom, color="muted", width=1.5, dash="6 4")
    s.text(
        fx + 6, top - 12, f"{tx['floor']} {round(100 * data['floor'])} %", size=12, color="muted"
    )
    s.line(x(0), top - 4, x(0), bottom, color="axis")
    return s.render()


def audit_chart(data: dict, theme: dict, lang: str) -> str:
    tx = TEXT[lang]
    width, left, right = 860, 292, 210
    plot_w = width - left - right
    lo_v, hi_v = -0.10, 0.02
    top, band = 100, 38
    rows = data["rows"]
    height = top + band * len(rows) + 52
    x = lambda v: left + plot_w * (v - lo_v) / (hi_v - lo_v)  # noqa: E731
    label = (
        f"{tx['audit_title']}. "
        + "; ".join(f"{tx[k]}: {pts(d, lang)} {tx['axis_pts']}" for k, d, *_ in rows)
        + f". {tx['limit']}: \u22122 {tx['axis_pts']}."
    )
    s = Svg(width, height, theme, label)
    s.text(16, 28, tx["audit_title"], size=16, weight=600)
    s.text(16, 48, tx["audit_sub"], size=12.5, color="muted")
    bottom = top + band * len(rows)
    for v in (-0.10, -0.08, -0.06, -0.04, -0.02, 0.0, 0.02):
        s.line(x(v), top - 4, x(v), bottom, color="axis" if v == 0 else "grid")
        s.text(
            x(v),
            bottom + 18,
            pts(v, lang).replace(",0", "").replace(".0", "").replace("+0", "0"),
            size=12,
            color="muted",
            anchor="middle",
        )
    s.text(left + plot_w / 2, bottom + 38, tx["axis_pts"], size=12, color="muted", anchor="middle")
    lx = x(data["limit"])
    s.line(lx, top - 22, lx, bottom, color="muted", width=1.5, dash="6 4")
    limit = f"{round(100 * data['limit'])}".replace("-", "\u2212")
    s.text(lx - 6, top - 12, f"{tx['limit']}: {limit}", size=12, color="muted", anchor="end")
    s.text(width - 128, top - 12, tx["change"], size=12, color="muted", anchor="end")
    s.text(width - 16, top - 12, tx["depends"], size=12, color="muted", anchor="end")
    series = theme["series"][0]
    for r, (key, diff, lo, hi, depends) in enumerate(rows):
        c = top + band * r + band / 2
        s.text(16, c + 4.5, tx[key], size=13.5, weight=600 if depends else 400)
        s.line(x(lo), c, x(hi), c, color=series, width=2)
        s.dot(x(diff), c, series)
        s.text(
            width - 128,
            c + 4.5,
            pts(diff, lang),
            size=13,
            weight=600 if depends else 400,
            color="text" if depends else "muted",
            anchor="end",
        )
        s.text(
            width - 16,
            c + 4.5,
            tx["yes" if depends else "no"],
            size=13,
            weight=600 if depends else 400,
            color="text" if depends else "muted",
            anchor="end",
        )
    return s.render()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    charts = {"sft-v01": (sft_chart, sft_data()), "learned-v01": (audit_chart, audit_data())}
    for name, (draw, data) in charts.items():
        for lang in ("en", "de"):
            for mode, theme in THEMES.items():
                suffix = "" if lang == "en" else "-de"
                path = OUT / f"{name}{suffix}-{mode}.svg"
                path.write_text(draw(data, theme, lang), encoding="utf-8", newline="\n")
                print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
