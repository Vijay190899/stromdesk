"""Compare agents with the scripted and with the model-played customer (EXP-018).

Every training run meets one simulator seed. Per data set the report gives the mean over its
runs, the paired difference to the scripted runs of the same models, and the failures with the
model customer sorted by what happened. Intervals are bootstrapped over tasks.

Usage:
    python scripts/eval/customer_report.py --out docs/results/customer/compare-customers.json
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from stromdesk.evaluate import bootstrap_ci
from stromdesk.llm_customer import audit
from stromdesk.tasks import generate_task

RESULTS = Path(__file__).resolve().parents[2] / "docs" / "results"
SUFFIX = "customer-qwen3.5-9b-sim"
#: data set -> (run with the model customer, run of the same model with the scripted one)
RUNS = {
    "demo-v3": [
        (f"dev-demo-v3-s0-{SUFFIX}0", "dev-sft-demo-v3-s0"),
        (f"dev-demo-v3-s1-{SUFFIX}1", "dev-sft-demo-v3-s1"),
        (f"dev-demo-v3-s2-{SUFFIX}2", "dev-sft-demo-v3-s2"),
    ],
    "demo-v2": [
        (f"dev-demo-v2-{SUFFIX}0", "dev-sft-demo-v2"),
        (f"dev-demo-v2-s1-{SUFFIX}1", "dev-sft-demo-v2-s1"),
    ],
    "zero-shot": [(f"dev-zero-shot-{SUFFIX}0", "dev1000-qwen3.5-2b")],
}


def load(folder: str, name: str) -> dict:
    return json.loads((RESULTS / folder / f"{name}.json").read_text(encoding="utf-8"))


def flagged(transcript: dict) -> str | None:
    """What the audit of the caller found. Digits read out one by one are not an invention."""
    task = generate_task(int(transcript["task"][1:]))
    found = audit(task, [tuple(m[:2]) for m in transcript["messages"]])
    if found["leaked"]:
        return "leaked"
    if not found["invented"]:
        return None
    digits = all(re.fullmatch(r"number \d", value) for value in found["invented"])
    return "read out digit by digit" if digits else "invented"


def kind_of_failure(episode: dict, transcript: dict) -> str:
    """The first thing that went wrong, from the tool calls and the audit of the caller."""
    calls = transcript["calls"]
    names = [call[0] for call in calls]
    invented = flagged(transcript) == "invented"
    verified = any(c[0] == "verify_identity" and c[2].get("verified") for c in calls)
    wrong_person = "C1" in episode["complications"]
    transferred = "transfer_to_human" in names and episode["intent"] != "I7"
    if "P2" in episode["violations"]:
        return "acted without verifying the caller"
    if invented:
        return "the caller invented a value"
    if "P4" in episode["violations"]:
        return "recorded a reading below the last one"
    if transferred and episode["intent"] == "I2" and "C4" in episode["complications"]:
        return "transferred a refused instalment (allowed by the policy, failed by the scorer)"
    if transferred:
        return "other transfer"
    if episode["intent"] == "I3" and "cancel_contract" in names:
        return "entered a move as a cancellation"
    if not verified and not wrong_person:
        return "caller not identified"
    return "other"


def audit_run(run: dict) -> dict[str, int]:
    """Episodes flagged by the audit, counted again from the transcripts."""
    counts = Counter(flagged(transcript) for transcript in run["transcripts"])
    return {key: counts[key] for key in ("leaked", "invented", "read out digit by digit")}


def mean(rewards: list[dict]) -> dict[str, float]:
    return {task: sum(r[task] for r in rewards) / len(rewards) for task in rewards[0]}


def estimate(values: dict[str, float]) -> dict:
    data = list(values.values())
    return {
        "value": round(sum(data) / len(data), 4),
        "ci95": [round(x, 4) for x in bootstrap_ci(data, 5000)],
    }


def minus(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    assert a.keys() == b.keys()
    return {task: a[task] - b[task] for task in a}


def report() -> dict:
    out: dict = {"check": "model customer against scripted customer", "data_sets": {}}
    rewards: dict[str, list[dict]] = {}
    for data_set, pairs in RUNS.items():
        with_model, scripted, per_run, failures = [], [], [], Counter()
        for name, scripted_name in pairs:
            run, reference = load("customer", name), load("stage4", scripted_name)
            with_model.append({e["task"]: e["reward"] for e in run["episodes"]})
            scripted.append({e["task"]: e["reward"] for e in reference["episodes"]})
            transcripts = {t["task"]: t for t in run["transcripts"]}
            kinds = Counter(
                kind_of_failure(e, transcripts[e["task"]])
                for e in run["episodes"]
                if e["reward"] < 1
            )
            failures += kinds
            per_run.append(
                {
                    "run": name,
                    "pass1": run["metrics"]["pass1"],
                    "pass1_scripted": reference["metrics"]["pass1"],
                    "critical_violation_rate": run["metrics"]["critical_violation_rate"],
                    "episodes_flagged_by_the_audit": audit_run(run),
                    "failures": dict(kinds.most_common()),
                }
            )
        rewards[data_set] = with_model
        out["data_sets"][data_set] = {
            "model_customer": estimate(mean(with_model)),
            "scripted_customer": estimate(mean(scripted)),
            "difference": estimate(minus(mean(with_model), mean(scripted))),
            "failures": dict(failures.most_common()),
            "runs": per_run,
        }
    out["demo-v3 minus demo-v2, seeds 0 and 1"] = estimate(
        minus(mean(rewards["demo-v3"][:2]), mean(rewards["demo-v2"]))
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = report()
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=1))
