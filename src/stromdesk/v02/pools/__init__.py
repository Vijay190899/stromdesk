"""Sentences, names, streets and cities of the callers.

`train.json` and `dev.json` share no entry (checked in the tests). The test split reads a third file
that is not in the repository: a benchmark whose test sentences are public can be trained on.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

from stromdesk.domain import Language

TEST_POOL_ENV = "STROMDESK_TEST_POOL"
TEST_POOL_FILE = Path.home() / ".config" / "stromdesk" / "test_pool_v02.json"


@dataclass(frozen=True)
class Pool:
    name: str
    first: dict[Language, list[str]]
    last: dict[Language, list[str]]
    say: dict[Language, dict[str, list[str]]]
    streets: list[str]
    cities: list[tuple[str, str]]  # name and the first three digits of its postcodes


def parse(name: str, text: str) -> Pool:
    data = json.loads(text)
    say = {
        lang: {k: v for k, v in data[lang].items() if k not in ("first", "last")}
        for lang in ("de", "en")
    }
    return Pool(
        name=name,
        first={lang: data[lang]["first"] for lang in ("de", "en")},
        last={lang: data[lang]["last"] for lang in ("de", "en")},
        say=say,
        streets=data["streets"],
        cities=[(c, p) for c, p in data["cities"]],
    )


@lru_cache
def load(name: str) -> Pool:
    if name == "test":
        path = Path(os.environ.get(TEST_POOL_ENV) or TEST_POOL_FILE)
        if not path.exists():
            raise RuntimeError(f"the test split needs {TEST_POOL_ENV} or {TEST_POOL_FILE}")
        return parse(name, path.read_text(encoding="utf-8"))
    return parse(name, files(__package__).joinpath(f"{name}.json").read_text(encoding="utf-8"))
