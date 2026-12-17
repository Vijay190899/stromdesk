"""How much of the dev split a model has already seen in its SFT data (EXP-020).

    uv run python scripts/audit/overlap.py --train ~/data/sft/demo-v3.jsonl \
        --val ~/data/sft/demo-v3-val.jsonl --out docs/results/audit/overlap-demo-v3.json

Compares the training conversations with the dev tasks at four levels, from identical tasks to
identical sentence patterns. Patterns are the caller's sentences with every value replaced by a
placeholder, so "my customer number is K-1234567" and "... K-7654321" are the same pattern.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from stromdesk import splits
from stromdesk.customer import MONTHS, ScriptedCustomer
from stromdesk.tasks import generate_task
from stromdesk.world import CITIES, STREETS

_MONTH = "|".join(m for ms in MONTHS.values() for m in ms)


def pattern(text: str, name: str) -> str:
    text = text.replace(name, "<name>")
    for street in STREETS:
        text = text.replace(street, "<street>")
    for city, _ in CITIES:
        text = text.replace(city, "<city>")
    text = re.sub(
        rf"\d{{1,2}}\.? (?:{_MONTH}) \d{{4}}|(?:{_MONTH}) \d{{1,2}}, \d{{4}}", "<v>", text
    )
    text = re.sub(r"DE[\d ]{20,}", "<v>", text)
    return re.sub(r"[\w.,-]*\d[\w.,-]*", "<v>", text)


def facts(task) -> dict[str, str]:
    customer = task.world().customers[task.customer_id]
    contract = task.world().contracts_of(task.customer_id)[0]
    return {
        "customer_id": task.customer_id,
        "name": customer.name,
        "name_and_birth_date": f"{customer.name} {customer.birth_date}",
        "prices": f"{contract.energy_price_ct} {contract.base_price_eur}",
        "prices_and_consumption": f"{contract.energy_price_ct} {contract.installment_eur}",
        "notice_days": str(contract.notice_days),
    }


def share(values: list[str], seen: set[str]) -> dict:
    return {
        "dev_values": len(set(values)),
        "tasks_with_a_value_seen_in_training": round(
            sum(v in seen for v in values) / len(values), 4
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = {
        k: [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
        for k, p in (("train", args.train), ("val", args.val))
    }
    seeds = {k: [int(r["task_seed"]) for r in v] for k, v in rows.items()}
    dev = splits.dev_seeds()
    train_tasks = [generate_task(s) for s in sorted(set(seeds["train"]))]
    dev_tasks = [generate_task(s) for s in dev]
    out: dict = {
        "train_sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
        "train_tasks": len(train_tasks),
        "dev_tasks": len(dev_tasks),
        "seeds_in_both": {
            "train_dev": len(set(seeds["train"]) & set(dev)),
            "val_dev": len(set(seeds["val"]) & set(dev)),
            "train_val": len(set(seeds["train"]) & set(seeds["val"])),
        },
        "world_seeds_in_both": len(
            {t.world_seed for t in train_tasks} & {t.world_seed for t in dev_tasks}
        ),
        "held_out_combinations_in_train": sum(splits.is_held_out(t) for t in train_tasks),
        "identical_tasks": len(
            {splits.fingerprint(t) for t in train_tasks}
            & {splits.fingerprint(t) for t in dev_tasks}
        ),
    }
    seen, values = [facts(t) for t in train_tasks], [facts(t) for t in dev_tasks]
    out["values"] = {k: share([v[k] for v in values], {s[k] for s in seen}) for k in values[0]}

    def openings(tasks):
        return [(ScriptedCustomer(t).opening(), t.knows["name"]) for t in tasks]

    a, b = openings(train_tasks), openings(dev_tasks)
    known = Counter(pattern(*x) for x in a)
    out["openings"] = {
        "identical_text": len({t for t, _ in a} & {t for t, _ in b}),
        "patterns_in_train": len(known),
        "patterns_in_dev": len({pattern(*x) for x in b}),
        "dev_tasks_with_a_pattern_seen_in_training": round(
            sum(pattern(*x) in known for x in b) / len(b), 4
        ),
        "patterns_not_in_training": sorted({pattern(*x) for x in b} - set(known))[:10],
    }
    print(json.dumps(out, indent=1, ensure_ascii=False))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
