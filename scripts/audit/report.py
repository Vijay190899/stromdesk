"""Table of the memorisation audit (EXP-020): changed tasks against the same tasks unchanged.

Each task's score is averaged over the training runs; the interval is a paired bootstrap over tasks.

    python scripts/audit/report.py --runs docs/results/audit --out docs/results/audit/summary.json
"""

import argparse
import json
from pathlib import Path

from stromdesk.evaluate import bootstrap_ci

SEEDS = ("demo-v3-s0", "demo-v3-s1", "demo-v3-s2")
#: changed run -> unchanged run of the same tasks. train has other tasks, so it is not paired.
PAIRS = {
    "train": "base",
    "names": "base",
    "wording": "base",
    "i2-round": "i2",
    "i2-cents": "i2",
    "i2-band": "i2",
    "i4-notice": "i4",
    "all": "base",
    "no-policy": "base",
}
LIMIT = -0.02  # fixed before the run: an interval entirely below it counts as dependence


def rewards(runs: Path, name: str) -> dict[str, float]:
    report = json.loads((runs / f"{name}.json").read_text(encoding="utf-8"))
    return {e["task"]: e["reward"] for e in report["episodes"]}


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def average(per_seed: list[dict[str, float]]) -> dict[str, float]:
    return {task: mean(r[task] for r in per_seed) for task in per_seed[0]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = {"check": "memorisation audit", "runs": list(SEEDS), "limit": LIMIT, "tests": {}}
    for changed, unchanged in PAIRS.items():
        a = [rewards(args.runs, f"{s}-{changed}") for s in SEEDS]
        b = [rewards(args.runs, f"{s}-{unchanged}") for s in SEEDS]
        x, y = average(a), average(b)
        row = {
            "n_tasks": len(x),
            "changed": [round(mean(r.values()), 4) for r in a],
            "unchanged": [round(mean(r.values()), 4) for r in b],
            "changed_mean": round(mean(x.values()), 4),
            "unchanged_mean": round(mean(y.values()), 4),
        }
        if x.keys() == y.keys():
            difference = [x[t] - y[t] for t in x]
            low, high = bootstrap_ci(difference, 10_000)
            row["difference"] = round(mean(difference), 4)
            row["ci95"] = [round(low, 4), round(high, 4)]
            row["depends_on_it"] = high < LIMIT
        out["tests"][changed] = row
        print(changed, json.dumps({k: v for k, v in row.items()}))
    if args.out:
        args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
