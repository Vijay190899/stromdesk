"""Write the benchmark manifest: split definitions, task counts and hashes (issue #17).

The test part needs the private test secret (STROMDESK_TEST_SECRET or
~/.config/stromdesk/test_secret). Only counts and a hash of the test tasks are
written; the seeds are not.

Usage:
    uv run python scripts/benchmark/make_manifest.py --out docs/benchmark/v0.1.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from stromdesk import splits
from stromdesk.tasks import generate_task

TRAIN_FINGERPRINTED = 2_000


def describe(seeds: list[int]) -> dict:
    tasks = [generate_task(s) for s in seeds]
    n = len(tasks)
    return {
        "n_tasks": n,
        "by_intent": dict(sorted(Counter(t.intent for t in tasks).items())),
        "by_complication": dict(sorted(Counter(c for t in tasks for c in t.complications).items())),
        "by_language": dict(sorted(Counter(t.language for t in tasks).items())),
        "no_write_share": round(sum(not t.expects_write for t in tasks) / n, 4),
        "held_out_tasks": sum(splits.is_held_out(t) for t in tasks),
        "sha256": splits.split_hash(seeds),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    train = splits.train_seeds(TRAIN_FINGERPRINTED)
    dev = splits.dev_seeds()
    manifest = {
        "benchmark_version": splits.BENCHMARK_VERSION,
        "held_out_combinations": sorted(map(list, splits.HELD_OUT)),
        "train": {
            "seeds": f"from {splits.TRAIN_START} upwards, skipping held-out combinations",
            "fingerprinted": f"first {TRAIN_FINGERPRINTED} seeds ({train[0]}..{train[-1]})",
            **describe(train),
        },
        "dev": {"seeds": f"{dev[0]}..{dev[-1]}, skipping held-out combinations", **describe(dev)},
        "test": {"seeds": "private (derived from a secret)", **describe(splits.test_seeds())},
    }
    text = json.dumps(manifest, indent=2)
    print(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
