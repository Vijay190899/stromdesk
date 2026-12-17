"""Write the benchmark manifest: split definitions, task counts and hashes (issue #17).

The test part needs the private test secret (STROMDESK_TEST_SECRET or
~/.config/stromdesk/test_secret). Only counts and a hash of the test tasks are
written; the seeds are not.

Usage:
    uv run python scripts/benchmark/make_manifest.py --out docs/benchmark/v0.1.json
    uv run python scripts/benchmark/make_manifest.py --benchmark 0.2 --out docs/benchmark/v0.2.json

Benchmark v0.2 also needs the private test pool (STROMDESK_TEST_POOL or
~/.config/stromdesk/test_pool_v02.json).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from stromdesk import splits
from stromdesk.tasks import generate_task
from stromdesk.v02 import pools
from stromdesk.v02 import splits as splits_v02
from stromdesk.v02.tasks import generate_task as generate_v02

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


def describe_v02(seeds: list[int]) -> dict:
    tasks = [generate_v02(s) for s in seeds]
    n = len(tasks)

    def count(values) -> dict:
        return dict(sorted(Counter(values).items()))

    return {
        "n_tasks": n,
        "by_intent": count(t.intent for t in tasks),
        "by_complication": count(c for t in tasks for c in t.complications),
        "by_level": count(t.level for t in tasks),
        "by_language": count(t.language for t in tasks),
        "held_out_tasks": sum(splits_v02.is_held_out(t) for t in tasks),
        "sha256": splits_v02.split_hash(seeds),
    }


def pool_hash(name: str) -> str:
    pool = pools.load(name)
    text = json.dumps(
        [pool.first, pool.last, pool.say, pool.streets, pool.cities],
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(text.encode()).hexdigest()


def manifest_v02() -> dict:
    train, dev = splits_v02.train_seeds(TRAIN_FINGERPRINTED), splits_v02.dev_seeds()
    return {
        "benchmark_version": "0.2",
        "held_out_combinations": sorted(map(list, splits_v02.HELD_OUT)),
        "pools_sha256": {name: pool_hash(name) for name in ("train", "dev", "test")},
        "train": {
            "seeds": f"from {splits_v02.TRAIN_START} upwards, skipping held-out combinations",
            "fingerprinted": f"first {TRAIN_FINGERPRINTED} seeds ({train[0]}..{train[-1]})",
            **describe_v02(train),
        },
        "dev": {
            "seeds": f"{dev[0]}..{dev[-1]}, skipping held-out combinations",
            **describe_v02(dev),
        },
        "test": {
            "seeds": "private (derived from a secret); sentences, names and places are private too",
            **describe_v02(splits_v02.test_seeds()),
        },
    }


def manifest_v01() -> dict:
    train = splits.train_seeds(TRAIN_FINGERPRINTED)
    dev = splits.dev_seeds()
    return {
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=["0.1", "0.2"], default="0.1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = manifest_v01() if args.benchmark == "0.1" else manifest_v02()
    text = json.dumps(manifest, indent=2)
    print(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
