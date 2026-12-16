"""SFT models trained twice on the same data, with two seeds (EXP-017).

    uv run python scripts/sft/compare_seeds.py --dir docs/results/stage4 \
        --out docs/results/stage4/training-variance.json

Writes pass@1 per run, the paired difference between the seeds of one data set and between the
data sets at each seed, the tasks that fail in both seeds, the allowed instalment changes that
each run refused, and the text failures by kind of calculation: a wrong comparison with a limit
(meter reading against the last one, instalment against the minimum) or a wrong end date.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from compare_runs import episodes, paired, text_failures, transcripts

from stromdesk.evaluate import bootstrap_ci, paired_bootstrap

RUNS = {
    "demo-v1": ("demo-v1", "demo-v1-s1"),
    "demo-v2": ("demo-v2", "demo-v2-s1"),
}


# Intents decided by comparing a number with a limit: the write and the complication that forbids it
LIMITS = {"I1": ("submit_meter_reading", "C3"), "I2": ("update_installment", "C4")}


def failure_kinds(report: dict) -> dict[str, int]:
    trs, kinds = transcripts(report), Counter()
    for task, e in episodes(report).items():
        if e["reward"] >= 1:
            continue
        kind = "other"
        if e["intent"] in LIMITS:
            write, forbidden_by = LIMITS[e["intent"]]
            wrote = any(c[0] == write for c in trs[task]["calls"])
            forbidden = forbidden_by in e["complications"]
            if wrote and forbidden:
                kind = f"{e['intent']}: written although not allowed"
            elif not wrote and not forbidden:
                kind = f"{e['intent']}: refused although allowed"
        elif e["intent"] == "I4" and "end_date" in e["missing_facts"]:
            kind = "I4: wrong end date"
        kinds[kind] += 1
    return dict(sorted(kinds.items()))


def averaged(reports: dict[str, dict]) -> dict:
    """Each task's score averaged over the seeds, then compared over tasks."""
    tasks = sorted(episodes(reports["demo-v1"]))
    mean = {
        data: [sum(episodes(reports[r])[t]["reward"] for r in runs) / len(runs) for t in tasks]
        for data, runs in RUNS.items()
    }
    out: dict = {}
    for data, scores in mean.items():
        lo, hi = bootstrap_ci(scores)
        out[data] = {
            "mean": round(sum(scores) / len(scores), 4),
            "ci": [round(lo, 4), round(hi, 4)],
        }
    d = paired_bootstrap(mean["demo-v2"], mean["demo-v1"])
    out["diff"], out["diff_ci"] = (
        round(d["diff"], 4),
        [round(d["ci_low"], 4), round(d["ci_high"], 4)],
    )
    return out


def failed(report: dict) -> set[str]:
    return {e["task"] for e in report["episodes"] if e["reward"] < 1}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    def load(name: str) -> dict:
        return json.loads((args.dir / f"{name}.json").read_text(encoding="utf-8"))

    text = {r: load(f"dev-sft-{r}") for pair in RUNS.values() for r in pair}
    voice = {r: load(f"voice-dev-sft-{r}") for r in text}
    out: dict = {"text": {}, "voice": {}, "refused_installments": {}}

    for track, reports in (("text", text), ("voice", voice)):
        pairs = {
            "demo-v1 seed 0 -> 1": ("demo-v1", "demo-v1-s1"),
            "demo-v2 seed 0 -> 1": ("demo-v2", "demo-v2-s1"),
            "seed 0: demo-v1 -> demo-v2": ("demo-v1", "demo-v2"),
            "seed 1: demo-v1 -> demo-v2": ("demo-v1-s1", "demo-v2-s1"),
        }
        out[track]["paired"] = {
            k: paired(episodes(reports[a]), episodes(reports[b])) for k, (a, b) in pairs.items()
        }
        out[track]["failures"] = {
            data: {
                "per_seed": [len(failed(reports[r])) for r in pair],
                "in_both": len(failed(reports[pair[0]]) & failed(reports[pair[1]])),
            }
            for data, pair in RUNS.items()
        }
        out[track]["averaged_over_seeds"] = averaged(reports)
    for run, report in text.items():
        out["refused_installments"][run] = text_failures(report)["refused_installments"]
        out["text"].setdefault("by_run", {})[run] = {
            k: v for k, v in text_failures(report).items() if k != "refused_installments"
        } | {"by_kind": failure_kinds(report)}
    both = {
        data: sorted(
            {c["task"] for c in out["refused_installments"][a]["cases"]}
            & {c["task"] for c in out["refused_installments"][b]["cases"]}
        )
        for data, (a, b) in RUNS.items()
    }
    out["refused_in_both_seeds"] = both

    for track in ("text", "voice"):
        for k, r in out[track]["paired"].items():
            a = r["all"]
            print(
                f"{track:5} {k:28} {a['old']:.3f} {a['new']:.3f} {a['diff']:+.3f} {a['diff_ci']} "
                f"+{a['only_new_passes']} -{a['only_old_passes']}"
            )
        print(track, out[track]["failures"], out[track]["averaged_over_seeds"])
    for run, r in out["refused_installments"].items():
        print(run, r["refused"], "of", r["allowed_changes"], out["text"]["by_run"][run]["by_kind"])
    print("refused in both:", {k: len(v) for k, v in both.items()})
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
