"""Two SFT models on the same dev tasks, text and voice, compared task by task (EXP-016).

    uv run python scripts/sft/compare_runs.py \
        --old demo-v1 docs/results/stage4/dev-sft-demo-v1.json \
              docs/results/stage4/voice-dev-sft-demo-v1.json \
        --new demo-v2 docs/results/stage4/dev-sft-demo-v2.json \
              docs/results/stage4/voice-dev-sft-demo-v2.json \
        --ceiling docs/results/stage4/voice-ceiling.json \
        --out docs/results/stage4/compare-demo-v2.json

Writes the paired pass@1 difference per track and language, the text failures by intent, the
instalment changes that were refused although they are allowed, the voice failures by cause,
and how many of them an agent that only has the transcript could have solved (EXP-015).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from gate_report import voice_cause

from stromdesk.evaluate import bootstrap_ci, paired_bootstrap
from stromdesk.policy import installment_band
from stromdesk.tasks import generate_task


def episodes(report: dict) -> dict[str, dict]:
    return {e["task"]: e for e in report["episodes"]}


def transcripts(report: dict) -> dict[str, dict]:
    return {t["task"]: t for t in report["transcripts"]}


def paired(old: dict[str, dict], new: dict[str, dict]) -> dict:
    if set(old) != set(new):
        raise SystemExit("the reports are not on the same tasks")
    out = {}
    for lang in ("all", "de", "en"):
        tasks = [t for t, e in new.items() if lang in ("all", e["language"])]
        a, b = [old[t]["reward"] for t in tasks], [new[t]["reward"] for t in tasks]
        pb, (lo, hi) = paired_bootstrap(b, a), bootstrap_ci(b)
        out[lang] = {
            "n": len(tasks),
            "old": round(sum(a) / len(a), 4),
            "new": round(sum(b) / len(b), 4),
            "new_ci": [round(lo, 4), round(hi, 4)],
            "diff": round(pb["diff"], 4),
            "diff_ci": [round(pb["ci_low"], 4), round(pb["ci_high"], 4)],
            "only_new_passes": sum(x < y for x, y in zip(a, b, strict=True)),
            "only_old_passes": sum(x > y for x, y in zip(a, b, strict=True)),
        }
    return out


def refused_installments(report: dict) -> dict:
    """Allowed instalment changes without a write, with the minimum the model named."""
    trs, rows, n = transcripts(report), [], 0
    for task_id, e in episodes(report).items():
        if e["intent"] != "I2" or {"C1", "C2", "C4"} & set(e["complications"]):
            continue
        n += 1
        tr = trs[task_id]
        if any(c[0] == "update_installment" for c in tr["calls"]):
            continue
        task = generate_task(int(task_id[1:]))
        db = task.world()
        contract = next(c for c in db.contracts.values() if c.customer_id == task.customer_id)
        low, _ = installment_band(contract, db)
        reply = [m[1] for m in tr["messages"] if m[0] != "customer"][-1]
        rows.append(
            {
                "task": task_id,
                "wanted": task.wants["installment_eur"],
                "true_minimum": low,
                "named_in_reply": [int(x) for x in re.findall(r"\d+", reply)],
            }
        )
    return {"allowed_changes": n, "refused": len(rows), "cases": rows}


def text_failures(report: dict) -> dict:
    failed = [e for e in report["episodes"] if e["reward"] < 1]
    return {
        "n": len(failed),
        "by_intent": dict(sorted(Counter(e["intent"] for e in failed).items())),
        "critical_violations": report["metrics"]["critical_violation_rate_by_clause"],
        "refused_installments": refused_installments(report),
    }


def voice_failures(voice: dict, text: dict, text_ref: dict, ceiling: dict) -> dict:
    text_e, ref, trs = episodes(text), transcripts(text_ref), transcripts(voice)
    lost = set(ceiling["misheard_request_tasks"]) | set(ceiling["not_verified_tasks"])
    failed = [e["task"] for e in voice["episodes"] if e["reward"] < 1]
    causes: Counter[str] = Counter()
    examples: dict[str, list[str]] = defaultdict(list)
    for t in failed:
        cause = "fails as text too" if text_e[t]["reward"] < 1 else voice_cause(trs[t], ref[t])
        causes[cause] += 1
        examples[cause].append(t)
    solvable = [t for t in failed if t not in lost]
    checks: Counter[str] = Counter()
    for e in voice["episodes"]:
        tries = [c for c in trs[e["task"]]["calls"] if c[0] == "verify_identity"]
        if tries and "C1" not in e["complications"]:
            ok = "verified" if any(c[2].get("verified") for c in tries) else "not verified"
            checks[f"{ok} after {len(tries)}"] += 1
    return {
        "n": len(failed),
        "beyond_any_agent": len(failed) - len(solvable),
        "solvable_from_transcript": len(solvable),
        "solvable_but_fail_as_text_too": sum(text_e[t]["reward"] < 1 for t in solvable),
        "solvable_and_pass_as_text": [t for t in solvable if text_e[t]["reward"] == 1],
        "identity_checks_without_C1": dict(sorted(checks.items())),
        "causes": [
            {"cause": c, "n": n, "examples": examples[c][:3]} for c, n in causes.most_common()
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for side in ("--old", "--new"):
        parser.add_argument(side, nargs=3, required=True, metavar=("NAME", "TEXT", "VOICE"))
    parser.add_argument("--ceiling", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    def load(p: str | Path) -> dict:
        return json.loads(Path(p).read_text(encoding="utf-8"))

    (old, old_text, old_voice), (new, new_text, new_voice) = (
        (name, load(t), load(v)) for name, t, v in (args.old, args.new)
    )
    ceiling = load(args.ceiling)
    text = paired(episodes(old_text), episodes(new_text))
    voice = paired(episodes(old_voice), episodes(new_voice))
    broken = [
        t
        for t, e in episodes(new_voice).items()
        if e["reward"] < 1 <= episodes(old_voice)[t]["reward"]
    ]
    out = {
        "old": old,
        "new": new,
        "git_sha": {"old": old_text["git_sha"], "new": new_text["git_sha"]},
        "text": text,
        "voice": voice,
        "voice_lost_by_new": {
            "n": len(broken),
            "of_these_fail_as_text_too": sum(episodes(new_text)[t]["reward"] < 1 for t in broken),
        },
        "text_failures": {old: text_failures(old_text), new: text_failures(new_text)},
        "voice_failures": {
            old: voice_failures(old_voice, old_text, old_text, ceiling),
            new: voice_failures(new_voice, new_text, old_text, ceiling),
        },
    }
    for track, r in (("text", text), ("voice", voice)):
        a = r["all"]
        print(
            f"{track}: {old} {a['old']:.3f}  {new} {a['new']:.3f}  {a['diff']:+.3f} {a['diff_ci']}"
        )
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
