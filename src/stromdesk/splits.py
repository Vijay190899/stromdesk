"""Benchmark splits (EVAL_PROTOCOL, splits and hygiene).

Train and dev are public ranges of task seeds. Test seeds are derived from a
secret that is not in the repository: the generator is public, so a public test
range would let anyone regenerate the test tasks. The benchmark manifest
publishes only a hash of the test tasks.

Two intent x complication combinations are held out of train and dev and occur
only in test, to measure whether a model generalises to combinations it never
trained on.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

from stromdesk.oracle import run_oracle
from stromdesk.tasks import Task, generate_task

BENCHMARK_VERSION = "0.1"
TRAIN_START = 0
DEV_START = 10_000_000
DEV_SIZE = (
    1_000  # chosen at the stage 2 gate so a 5-point paired difference is detectable (EXP-011)
)
DEV_QUICK = 500  # the first 500 dev tasks: the quick subset for development loops
TEST_SIZE = 1_000
TEST_OFFSET = 1_000_000_000  # test seeds lie in [1e9, 2e9): never in the train or dev ranges
HELD_OUT = frozenset({("I4", "C7"), ("I3", "C6")})
SECRET_ENV = "STROMDESK_TEST_SECRET"
SECRET_FILE = Path.home() / ".config" / "stromdesk" / "test_secret"


def is_held_out(task: Task) -> bool:
    return any((task.intent, c) in HELD_OUT for c in task.complications)


def _scan(start: int, keep) -> Iterator[int]:
    seed = start
    while True:
        if keep(generate_task(seed)):
            yield seed
        seed += 1


def train_seeds(n: int) -> list[int]:
    """The first `n` training seeds (held-out combinations skipped)."""
    it = _scan(TRAIN_START, lambda t: not is_held_out(t))
    return [next(it) for _ in range(n)]


def dev_seeds(n: int = DEV_SIZE) -> list[int]:
    it = _scan(DEV_START, lambda t: not is_held_out(t))
    return [next(it) for _ in range(n)]


def seeds_with(intents: set[str], n: int, start: int = DEV_START) -> list[int]:
    """The first `n` tasks of these intents from `start` on: more cases of one calculation."""
    it = _scan(start, lambda t: t.intent in intents and not is_held_out(t))
    return [next(it) for _ in range(n)]


def test_secret() -> bytes:
    """The test secret, from the environment variable or the private file (never the repo)."""
    value = os.environ.get(SECRET_ENV)
    if value is None and SECRET_FILE.exists():
        value = SECRET_FILE.read_text().strip()
    if not value:
        raise RuntimeError(f"test split needs {SECRET_ENV} or {SECRET_FILE}")
    return value.encode()


def test_seeds(n: int = TEST_SIZE, secret: bytes | None = None) -> list[int]:
    key = secret if secret is not None else test_secret()
    out = []
    for i in range(n):
        digest = hmac.new(key, f"test-{i}".encode(), hashlib.sha256).hexdigest()
        out.append(TEST_OFFSET + int(digest, 16) % TEST_OFFSET)
    return out


def fingerprint(task: Task) -> str:
    """SHA-256 of everything that defines a task, including the oracle's target state.

    Any change to the generator, the world, the tools or the oracle changes it.
    """
    data = asdict(task)
    if data.pop("shift") is not None:
        raise ValueError("a shifted task is not part of the benchmark")
    data["oracle_state"] = run_oracle(task).db_after.state_hash()
    text = json.dumps(data, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def split_hash(seeds: list[int]) -> str:
    h = hashlib.sha256()
    for s in seeds:
        h.update(fingerprint(generate_task(s)).encode())
    return h.hexdigest()
