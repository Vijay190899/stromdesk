"""Two SFT data sets, each trained with several seeds, compared task by task (EXP-019).

    uv run python scripts/sft/compare_data.py --dir docs/results/stage4 \
        --old demo-v2 demo-v2 demo-v2-s1 --new demo-v3 demo-v3-s0 demo-v3-s1 demo-v3-s2 \
        --out docs/results/stage4/compare-demo-v3.json

The first name of --old and --new is the data set, the others are its runs. Each task's score is
averaged over the runs of a data set, then the data sets are compared with a paired bootstrap over
the tasks. The interval covers the choice of tasks; the spread between runs is listed beside it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from compare_runs import episodes, paired, voice_failures
from compare_seeds import failure_kinds

from stromdesk.evaluate import bootstrap_ci, paired_bootstrap


def average(reports: list[dict], tasks: list[str]) -> list[float]:
    runs = [episodes(r) for r in reports]
    if any(set(r) != set(tasks) for r in runs):
        raise SystemExit("the reports are not on the same tasks")
    return [sum(r[t]["reward"] for r in runs) / len(runs) for t in tasks]


def interval(scores: list[float]) -> dict:
    lo, hi = bootstrap_ci(scores)
    return {"mean": round(sum(scores) / len(scores), 4), "ci": [round(lo, 4), round(hi, 4)]}


def compare(old: list[dict], new: list[dict]) -> dict:
    first, out = episodes(old[0]), {}
    for lang in ("all", "de", "en"):
        tasks = sorted(t for t, e in first.items() if lang in ("all", e["language"]))
        sides = [
            [{"episodes": [e for e in r["episodes"] if e["task"] in set(tasks)]} for r in side]
            for side in (old, new)
        ]
        a, b = (average(side, tasks) for side in sides)
        d = paired_bootstrap(b, a)
        out[lang] = {
            "n": len(tasks),
            "old": interval(a),
            "new": interval(b),
            "diff": round(d["diff"], 4),
            "diff_ci": [round(d["ci_low"], 4), round(d["ci_high"], 4)],
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    for side in ("--old", "--new"):
        parser.add_argument(side, nargs="+", required=True, metavar="NAME")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    def load(name: str) -> dict:
        return json.loads((args.dir / f"{name}.json").read_text(encoding="utf-8"))

    (old, *old_runs), (new, *new_runs) = args.old, args.new
    ceiling, reference = load("voice-ceiling"), load("dev-sft-demo-v1")
    out: dict = {"old": {"data": old, "runs": old_runs}, "new": {"data": new, "runs": new_runs}}
    for track, prefix in (("text", "dev-sft-"), ("voice", "voice-dev-sft-")):
        reports = {r: load(prefix + r) for r in old_runs + new_runs}
        out[track] = {
            "averaged_over_runs": compare(
                [reports[r] for r in old_runs], [reports[r] for r in new_runs]
            ),
            "every_pair": {
                f"{a} -> {b}": paired(episodes(reports[a]), episodes(reports[b]))["all"]
                for a in old_runs
                for b in new_runs
            },
            "by_run": {},
        }
        for run, report in reports.items():
            scores = [e["reward"] for e in report["episodes"]]
            row = interval(scores) | {
                "failed": sum(s < 1 for s in scores),
                "critical_violations": report["metrics"]["critical_violation_rate_by_clause"],
            }
            if track == "text":
                row["by_kind"] = failure_kinds(report)
            else:
                row["failures"] = voice_failures(report, load(f"dev-sft-{run}"), reference, ceiling)
            out[track]["by_run"][run] = row

    for track in ("text", "voice"):
        for lang, r in out[track]["averaged_over_runs"].items():
            print(track, lang, r)
        for run, row in out[track]["by_run"].items():
            print(track, run, json.dumps({k: v for k, v in row.items() if k != "failures"}))
            if track == "voice":
                f = row["failures"]
                print(
                    "   ",
                    {c["cause"]: c["n"] for c in f["causes"]},
                    f["beyond_any_agent"],
                    f["solvable_from_transcript"],
                    len(f["solvable_and_pass_as_text"]),
                )
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
