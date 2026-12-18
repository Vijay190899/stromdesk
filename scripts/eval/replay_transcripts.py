"""Score a saved v0.2 dev result again on the current code, without a model (`v02.replay`).

    PYTHONPATH=src python scripts/eval/replay_transcripts.py docs/results/v02/dev-demo-v3-s0.json \
        --limit 500 --out replayed.json

Prints how many contacts came out exactly as saved, how many of those now score differently, and
the contacts that left the saved path. With every contact reproduced, `--out` gets the metrics of
the current code.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("result", type=Path, help="a dev result file of run_eval.py")
    parser.add_argument("--limit", type=int, help="first N contacts of the file")
    parser.add_argument("--out", type=Path, help="metrics under the current code (JSON)")
    args = parser.parse_args()

    from stromdesk.v02 import splits
    from stromdesk.v02.env import StromdeskEnv
    from stromdesk.v02.metrics import metrics_v02
    from stromdesk.v02.replay import replay

    saved = json.loads(args.result.read_text(encoding="utf-8"))
    wanted = {
        "benchmark_version": "0.2",
        "split": "dev",
        "modality": "text",
        "customer_simulator": "scripted",
        "plain_answers": "reply",
        "shift": None,
    }
    for key, value in wanted.items():
        if saved.get(key) != value:
            parser.error(f"{key} is {saved.get(key)!r}; replay needs {value!r}")
    n = min(args.limit or len(saved["transcripts"]), len(saved["transcripts"]))
    seeds = [int(t["task"].removeprefix("T")) for t in saved["transcripts"][:n]]
    if not saved.get("identities") and seeds != splits.dev_seeds()[:n]:
        parser.error("the saved tasks are not the first dev tasks")
    env_class = StromdeskEnv
    if saved.get("id_attempts") is not None:
        env_class = type("StromdeskEnv", (StromdeskEnv,), {"id_attempts": saved["id_attempts"]})
    envs, same = replay(seeds, saved["transcripts"][:n], env_class)
    old = {e["task"]: e["reward"] for e in saved["episodes"][:n]}
    changed = [
        (e.task.task_id, old[e.task.task_id], e.result.reward)
        for e, s in zip(envs, same, strict=True)
        if s and e.result.reward != old[e.task.task_id]
    ]
    left = [e.task.task_id for e, s in zip(envs, same, strict=True) if not s]
    print(f"{sum(same)} of {n} contacts reproduced; {len(changed)} of them score differently")
    for task, before, now in changed:
        print(f"  {task}: {before} -> {now}")
    if left:
        print(f"{len(left)} left the saved path: {', '.join(left)}")
    if args.out:
        if left:
            parser.error("not every contact was reproduced, so there are no metrics to write")
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
        report = {
            "source": args.result.as_posix(),
            "source_git_sha": saved.get("git_sha"),
            "git_sha": sha.strip(),
            "n_tasks": n,
        }
        report["metrics"] = metrics_v02(envs)
        args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
