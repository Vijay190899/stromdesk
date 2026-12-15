"""Stage 4 gate: an SFT model against the zero-shot model of the same size, task by task.

    python scripts/sft/gate_report.py \
        --sft docs/results/stage4/dev-sft-demo-v1.json \
        --zero-shot docs/results/stage4/dev1000-qwen3.5-2b.json \
        --voice docs/results/stage4/voice-dev-sft-demo-v1.json \
        --out docs/results/stage4/gate-demo-v1.json

Writes the paired pass@1 difference with its 95 % bootstrap CI (overall, per language, intent
and complication), every SFT text failure with its gates, violations and missing facts, and the
causes of the tasks that pass as text but fail by voice (EXP-014).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from stromdesk.evaluate import bootstrap_ci, paired_bootstrap
from stromdesk.voice import listen

ID_KEYS = {"customer_id", "contract_id", "meter_number", "malo_id"}


def _norm(key: str, value: object) -> str:
    text = str(value)
    return re.sub(r"[\W_]", "", text.casefold()) if key in ID_KEYS else text


def _group(sft: dict, zs: dict, select) -> dict:
    tasks = [t for t, e in sft.items() if select(e)]
    a = [sft[t]["reward"] for t in tasks]
    b = [zs[t]["reward"] for t in tasks]
    pb = paired_bootstrap(a, b)
    lo, hi = bootstrap_ci(a)
    zlo, zhi = bootstrap_ci(b)
    return {
        "n": len(tasks),
        "sft": round(sum(a) / len(a), 4),
        "sft_ci": [round(lo, 4), round(hi, 4)],
        "zero_shot": round(sum(b) / len(b), 4),
        "zero_shot_ci": [round(zlo, 4), round(zhi, 4)],
        "diff": round(pb["diff"], 4),
        "diff_ci": [round(pb["ci_low"], 4), round(pb["ci_high"], 4)],
    }


def voice_cause(voice_tr: dict, text_tr: dict) -> str:
    """Why a task that passes as text fails by voice, from the two runs' tool calls."""
    calls = voice_tr["calls"]
    checks = [c for c in calls if c[0] == "verify_identity"]
    if checks and not any(c[2].get("verified") for c in checks):
        heard = [m[2] for m in voice_tr["messages"] if m[0] == "customer" and len(m) > 2]
        true = next(c[1] for c in text_tr["calls"] if c[0] == "verify_identity")
        readable = any(listen.customer_id(h) == true.get("customer_id") for h in heard) and any(
            str(listen.birth_date(h)) == true["birth_date"] for h in heard[1:]
        )
        how = "only the letter of the ID wrong" if readable else "ID or birth date misheard"
        tries = "once" if len(checks) == 1 else f"{len(checks)} times"
        return f"identity not verified ({how}), checked {tries}"
    text_calls = {c[0]: c[1] for c in text_tr["calls"]}
    wrong = sorted(
        f"{tool}.{key}"
        for tool, args, _ in calls
        if tool in text_calls
        for key, value in args.items()
        if key in text_calls[tool]
        and _norm(key, value) != _norm(key, text_calls[tool][key])
        and key != "reason"
    )
    if wrong:
        return "wrong value written: " + ", ".join(wrong)
    if [c[0] for c in calls] != [c[0] for c in text_tr["calls"]]:
        return "different tool calls"
    return "same tool calls; the reply missed a fact"


def report(sft_report: dict, zs_report: dict, voice_report: dict | None) -> dict:
    sft = {e["task"]: e for e in sft_report["episodes"]}
    zs = {e["task"]: e for e in zs_report["episodes"]}
    if set(sft) != set(zs):
        raise SystemExit("the reports are not on the same tasks")
    out: dict = {
        "sft_git_sha": sft_report["git_sha"],
        "zero_shot_git_sha": zs_report["git_sha"],
        "sft_adapter": sft_report.get("adapter"),
        "model": sft_report["model"],
        "model_revision": sft_report["model_revision"],
        "all": _group(sft, zs, lambda e: True),
    }
    gate = out["all"]
    out["gate_passed"] = gate["sft_ci"][0] > gate["zero_shot_ci"][1]
    out["by_language"] = {
        lang: _group(sft, zs, lambda e, lang=lang: e["language"] == lang) for lang in ("de", "en")
    }
    intents = sorted({e["intent"] for e in sft.values()})
    out["by_intent"] = {i: _group(sft, zs, lambda e, i=i: e["intent"] == i) for i in intents}
    comps = sorted({c for e in sft.values() for c in e["complications"]})
    out["by_complication"] = {
        c: _group(sft, zs, lambda e, c=c: c in e["complications"]) for c in comps
    }
    out["by_complication"]["none"] = _group(sft, zs, lambda e: not e["complications"])
    out["critical_violations"] = {
        "sft": sft_report["metrics"]["critical_violation_rate_by_clause"],
        "zero_shot": zs_report["metrics"]["critical_violation_rate_by_clause"],
    }
    out["sft_failures"] = [
        {k: e[k] for k in ("task", "intent", "complications", "language", "gates", "violations")}
        | {"missing_facts": e["missing_facts"]}
        for e in sft.values()
        if e["reward"] < 1
    ]
    if voice_report is not None:
        text_tr = {t["task"]: t for t in sft_report["transcripts"]}
        voice_tr = {t["task"]: t for t in voice_report["transcripts"]}
        flips = [e for e in voice_report["episodes"] if e["reward"] < 1 <= sft[e["task"]]["reward"]]
        causes: Counter[str] = Counter()
        examples: dict[str, list[str]] = defaultdict(list)
        for e in flips:
            cause = voice_cause(voice_tr[e["task"]], text_tr[e["task"]])
            causes[cause] += 1
            if len(examples[cause]) < 3:
                examples[cause].append(e["task"])
        out["voice_only_failures"] = {
            "n": len(flips),
            "of_tasks": len(voice_report["episodes"]),
            "causes": [
                {"cause": c, "n": n, "examples": examples[c]} for c, n in causes.most_common()
            ],
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft", type=Path, required=True)
    parser.add_argument("--zero-shot", type=Path, required=True)
    parser.add_argument("--voice", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    def load(p: Path) -> dict:
        return json.loads(p.read_text(encoding="utf-8"))

    result = report(load(args.sft), load(args.zero_shot), load(args.voice) if args.voice else None)
    a = result["all"]
    print(
        f"SFT {a['sft']:.3f} {a['sft_ci']}  zero-shot {a['zero_shot']:.3f} {a['zero_shot_ci']}  "
        f"diff {a['diff']:+.3f} {a['diff_ci']}  gate passed: {result['gate_passed']}"
    )
    for c in result.get("voice_only_failures", {}).get("causes", []):
        print(f"  {c['n']:4d}  {c['cause']}")
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
