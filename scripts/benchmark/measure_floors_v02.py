"""Measure the floors and the flawed agents of benchmark v0.2 (docs/REWARD_AUDIT.md).

python scripts/benchmark/measure_floors_v02.py --out docs/results/v02/floors-dev.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from stromdesk.v02 import splits
from stromdesk.v02.agent import run_reference
from stromdesk.v02.floors import FLAWS, FLOORS, run_flawed, run_floor


def _summary(env) -> tuple[float, int, int, int, list[str]]:
    r = env.result
    broken = sorted({v.clause for v in r.violations if v.severity == "critical"})
    return r.reward, r.g_policy, r.g_state, r.g_communication, broken


def _reference(seed: int):
    return _summary(run_reference(seed)[0])


def _floor(name: str, seed: int):
    return _summary(run_floor(seed, name))


def _flawed(flaw: str, seed: int):
    return _summary(run_flawed(seed, flaw))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "dev"], default="dev")
    parser.add_argument("-n", type=int, default=splits.DEV_SIZE)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    seeds = (splits.dev_seeds if args.split == "dev" else splits.train_seeds)(args.n)
    agents = {"reference": _reference}
    agents |= {f"floor:{k}": partial(_floor, k) for k in FLOORS}
    agents |= {f"flaw:{k}": partial(_flawed, k) for k in FLAWS}
    report = {"benchmark_version": "0.2", "split": args.split, "n_tasks": args.n, "agents": {}}
    with ProcessPoolExecutor(args.workers) as pool:
        for name, run in agents.items():
            rows = list(pool.map(run, seeds, chunksize=20))
            gates = [round(sum(r[i] for r in rows) / len(rows), 4) for i in range(4)]
            broken = Counter(c for r in rows for c in r[4])
            report["agents"][name] = {
                **dict(zip(("pass1", "policy", "state", "communication"), gates, strict=True)),
                "critical": dict(sorted(broken.items())),
            }
            print(f"{name:28}", *(f"{100 * g:6.1f}" for g in gates), dict(broken), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
