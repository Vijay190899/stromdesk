"""Measure every floor on a range of task seeds (issue #15).

Usage:
    uv run python scripts/stage1/measure_floors.py --seeds 2000 \
        --out docs/results/stage1/floors.json
    uv run python scripts/stage1/measure_floors.py --split dev \
        --out docs/results/stage2/floors-dev.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from stromdesk.env import run_episode
from stromdesk.floors import FLOORS
from stromdesk.splits import dev_seeds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=2000, help="first N train seeds")
    parser.add_argument("--split", choices=["train", "dev"], default="train")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    seeds = list(dev_seeds()) if args.split == "dev" else list(range(args.seeds))
    report = {
        "check": "floors",
        "date": date.today().isoformat(),
        "split": args.split,
        "seeds": len(seeds),
        "floors": {},
    }
    for name, make in FLOORS.items():
        total, gates, by_intent, clauses = 0.0, [0, 0, 0], defaultdict(list), Counter()
        for s in seeds:
            env = run_episode(s, make(s))
            r = env.result
            total += r.reward
            for i, g in enumerate((r.g_policy, r.g_state, r.g_communication)):
                gates[i] += g
            by_intent[env.task.intent].append(r.reward)
            clauses.update(v.clause for v in r.violations if v.severity == "critical")
        n = len(seeds)
        report["floors"][name] = {
            "reward": round(total / n, 4),
            "g_policy": round(gates[0] / n, 4),
            "g_state": round(gates[1] / n, 4),
            "g_communication": round(gates[2] / n, 4),
            "reward_by_intent": {
                k: round(sum(v) / len(v), 3) for k, v in sorted(by_intent.items())
            },
            "critical_breaks": dict(clauses.most_common()),
        }
        print(name, report["floors"][name]["reward"], flush=True)
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
