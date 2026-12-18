"""Which of two agents talks more like a good human agent? A model judges (ADR-0029, EXP-023).

Both run files must be v0.2 dev runs with transcripts. Contacts are paired by task; each pair is
judged twice, with the sides swapped, by the model behind an OpenAI-compatible server:

    python scripts/eval/judge_manner.py old.json new.json --url http://127.0.0.1:8001/v1 \\
        --model Qwen/Qwen3.5-9B --out judged.json --blind pairs.json --key key.json

`--blind` writes pairs for a person to judge without knowing the sides (and `--key` the sides), so
that the judge's verdicts can be checked against a person's.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, help="first N shared tasks")
    parser.add_argument("--max-tokens", type=int, default=120)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blind", type=Path, help="pairs for a person, sides hidden")
    parser.add_argument("--key", type=Path, help="which side is which in --blind")
    parser.add_argument("--blind-n", type=int, default=30)
    args = parser.parse_args()

    from stromdesk.customer_client import HTTPCustomer
    from stromdesk.v02.judge import blind_pairs, combine, preference, prompt, spoken, verdict

    runs = [json.loads(p.read_text(encoding="utf-8")) for p in (args.old, args.new)]
    for run in runs:
        if run.get("benchmark_version") != "0.2" or run.get("split") != "dev":
            parser.error("both files must be v0.2 dev runs")
    by_task = [{t["task"]: t for t in run["transcripts"]} for run in runs]
    tasks = [t for t in by_task[0] if t in by_task[1]][: args.limit]
    old = [by_task[0][t] for t in tasks]
    new = [by_task[1][t] for t in tasks]
    solved = [{e["task"]: e["reward"] for e in run["episodes"]} for run in runs]

    server = HTTPCustomer(args.url, args.model)
    server.check()

    def ask(messages: list[dict[str, str]]) -> str:
        out = server._send(
            "/chat/completions",
            {
                "model": args.model,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": args.max_tokens,
                "seed": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        return out["choices"][0]["message"]["content"] or ""

    jobs = []
    for a, b in zip(old, new, strict=True):
        jobs += [prompt(spoken(a), spoken(b)), prompt(spoken(b), spoken(a))]
    with ThreadPoolExecutor(64) as pool:
        answers = list(pool.map(ask, jobs))
    rows, outcomes = [], []
    for i, task in enumerate(tasks):
        straight, swapped = answers[2 * i], answers[2 * i + 1]
        outcome = combine(verdict(straight), verdict(swapped))
        outcomes.append(outcome)
        rows.append({"task": task, "outcome": outcome, "straight": straight, "swapped": swapped})
    both = [o for t, o in zip(tasks, outcomes, strict=True) if solved[0][t] and solved[1][t]]
    consistent = sum(
        combine(verdict(r["straight"]), verdict(r["swapped"])) != "same"
        or verdict(r["straight"]) == verdict(r["swapped"]) == "same"
        for r in rows
    )
    report = {
        "old": {
            "file": args.old.name,
            "adapter": runs[0].get("adapter"),
            "git": runs[0]["git_sha"],
        },
        "new": {
            "file": args.new.name,
            "adapter": runs[1].get("adapter"),
            "git": runs[1]["git_sha"],
        },
        "judge": {"model": args.model, "temperature": 0.0, "thinking": False},
        "all": preference(outcomes),
        "both_solved": preference(both) if both else None,
        "verdicts_kept_after_swap": round(consistent / len(rows), 4),
        "pairs": rows,
    }
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "pairs"}, indent=1))
    if args.blind:
        pairs, key = blind_pairs(old, new, args.blind_n)
        args.blind.write_text(json.dumps(pairs, indent=1, ensure_ascii=False), encoding="utf-8")
        if args.key:
            args.key.write_text(json.dumps(key, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
