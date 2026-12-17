"""Splits of benchmark v0.2 (ADR-0013, ADR-0024).

Train and dev are public seed ranges that draw their sentences and names from disjoint pools. Test
seeds come from a secret, and test sentences and names from a private pool; the manifest publishes
only hashes. Five combinations of request and complication occur only in test.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Callable, Iterator
from dataclasses import asdict, fields

from stromdesk.splits import test_secret
from stromdesk.v02.tasks import DEV_START, TEST_START, Task, generate_task

DEV_SIZE = 1_000
DEV_QUICK = 500
TEST_SIZE = 1_000
TRAIN_START = 0
HELD_OUT = frozenset(
    {
        ("cancel", "switch"),
        ("move", "namesake"),
        ("bank", "authorised"),
        ("reading", "second_later"),
        ("installment", "fault_lasting"),
    }
)


def is_held_out(task: Task) -> bool:
    return any((task.intent, c) in HELD_OUT for c in task.complications)


def _first(n: int, start: int, keep: Callable[[Task], bool]) -> list[int]:
    def scan() -> Iterator[int]:
        seed = start
        while True:
            task = generate_task(seed)
            if not is_held_out(task) and keep(task):
                yield seed
            seed += 1

    it = scan()
    return [next(it) for _ in range(n)]


def train_seeds(n: int) -> list[int]:
    return _first(n, TRAIN_START, lambda t: True)


def dev_seeds(n: int = DEV_SIZE) -> list[int]:
    return _first(n, DEV_START, lambda t: True)


def test_seeds(n: int = TEST_SIZE, secret: bytes | None = None) -> list[int]:
    key = secret if secret is not None else test_secret()
    digests = (hmac.new(key, f"v0.2-test-{i}".encode(), hashlib.sha256) for i in range(n))
    return [TEST_START + int(d.hexdigest(), 16) % TEST_START for d in digests]


def fingerprint(task: Task) -> str:
    """SHA-256 of everything that defines a task, its records and its goal included."""
    data = {f.name: getattr(task, f.name) for f in fields(task) if f.name not in ("db", "goal")}
    for key in ("rules", "caller"):
        data[key] = asdict(data[key])
    data["requests"] = [asdict(r) for r in task.requests]
    data["outcomes"] = [asdict(o) for o in task.outcomes]
    data["records"] = task.db.state_hash()
    data["authorised"] = task.db.authorised
    data["goal"] = [task.goal.state, sorted(task.goal.cases), [asdict(f) for f in task.goal.facts]]
    text = json.dumps(data, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def split_hash(seeds: list[int]) -> str:
    h = hashlib.sha256()
    for seed in seeds:
        h.update(fingerprint(generate_task(seed)).encode())
    return h.hexdigest()
