"""The text-voice gap: one model's text and voice results on the same tasks, compared pairwise.

    python scripts/voice/text_voice_gap.py \
        --pair Qwen3.5-2B docs/results/stage2/dev-qwen3.5-2b.json \
                          docs/results/stage3/voice-dev-qwen3.5-2b.json \
        --out docs/results/stage3/text-voice-gap.json

Per model and language: pass@1 on both tracks, the paired difference (voice minus text) with
its 95 % bootstrap CI, the policy-gate failure difference, entity accuracy, and how the model
does on the tasks where a value was misheard (EXP-013).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from stromdesk.evaluate import bootstrap_ci, paired_bootstrap
from stromdesk.tasks import generate_task
from stromdesk.voice.metrics import entity_hits, task_values


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _paired(voice: list[float], text: list[float]) -> dict:
    pb = paired_bootstrap(voice, text)
    return {
        "diff": round(pb["diff"], 4),
        "ci": [round(pb["ci_low"], 4), round(pb["ci_high"], 4)],
        "p_le_0": pb["p_le_0"],
    }


def heard(voice_report: dict) -> dict[str, dict]:
    """Per task: entity hits of every transcribed customer turn, and whether any was missed."""
    out = {}
    for tr in voice_report["transcripts"]:
        values = task_values(generate_task(int(tr["task"][1:])))
        hits = []
        for i, msg in enumerate(tr["messages"]):
            if msg[0] == "customer" and len(msg) > 2:
                hits += [(i, kind, ok) for kind, ok in entity_hits(msg[1], msg[2], values)]
        out[tr["task"]] = {
            "hits": hits,
            "missed": any(not ok for *_, ok in hits),
            "missed_in_opening": any(not ok for i, _, ok in hits if i == 0),
        }
    return out


def compare(text_report: dict, voice_report: dict) -> dict:
    text = {e["task"]: e for e in text_report["episodes"]}
    voice = voice_report["episodes"]
    if any(e["task"] not in text for e in voice):
        raise SystemExit("the reports are not on the same tasks")
    ears = heard(voice_report)
    row: dict = {
        "voice_git_sha": voice_report["git_sha"],
        "text_git_sha": text_report["git_sha"],
        "wall_seconds": {
            "text": text_report["wall_seconds"],
            "voice": voice_report["wall_seconds"],
        },
    }
    for lang in ("all", "de", "en"):
        sel = [e for e in voice if lang == "all" or e["language"] == lang]
        v = [e["reward"] for e in sel]
        t = [text[e["task"]]["reward"] for e in sel]
        v_policy = [1.0 - e["gates"][0] for e in sel]
        t_policy = [1.0 - text[e["task"]]["gates"][0] for e in sel]
        hits = [ok for e in sel for *_, ok in ears[e["task"]]["hits"]]
        lo, hi = bootstrap_ci(v)
        row[lang] = {
            "n": len(sel),
            "pass1_text": _mean(t),
            "pass1_voice": _mean(v),
            "pass1_voice_ci": [round(lo, 4), round(hi, 4)],
            "pass1_diff": _paired(v, t),
            "only_text_passes": sum(a < b for a, b in zip(v, t, strict=True)),
            "only_voice_passes": sum(a > b for a, b in zip(v, t, strict=True)),
            "policy_gate_fail_text": _mean(t_policy),
            "policy_gate_fail_voice": _mean(v_policy),
            "policy_gate_fail_diff": _paired(v_policy, t_policy),
            "failed_tool_calls": {
                "text": sum(text[e["task"]]["failed_tool_calls"] for e in sel),
                "voice": sum(e["failed_tool_calls"] for e in sel),
            },
            "entity_accuracy": _mean([float(x) for x in hits]),
            "entity_n": len(hits),
        }
    by_kind: dict[str, list[bool]] = defaultdict(list)
    for e in voice:
        for _, kind, ok in ears[e["task"]]["hits"]:
            by_kind[f"{e['language']}/{kind}"].append(ok)
    row["entity_hits_by_language_and_kind"] = {
        k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_kind.items())
    }
    missed = [e for e in voice if ears[e["task"]]["missed"]]
    clean = [e for e in voice if not ears[e["task"]]["missed"]]
    row["misheard_tasks"] = {
        "n": len(missed),
        "n_in_opening": sum(ears[e["task"]]["missed_in_opening"] for e in voice),
        "pass1_voice": _mean([e["reward"] for e in missed]),
        "pass1_text_same_tasks": _mean([text[e["task"]]["reward"] for e in missed]),
        "pass1_voice_other_tasks": _mean([e["reward"] for e in clean]),
        "pass1_text_other_tasks": _mean([text[e["task"]]["reward"] for e in clean]),
    }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair", nargs=3, action="append", required=True, metavar=("NAME", "TEXT", "VOICE")
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {}
    for name, text_path, voice_path in args.pair:
        text = json.loads(Path(text_path).read_text(encoding="utf-8"))
        voice = json.loads(Path(voice_path).read_text(encoding="utf-8"))
        report[name] = compare(text, voice)
        a = report[name]["all"]
        print(
            f"{name}: text {a['pass1_text']:.3f} voice {a['pass1_voice']:.3f} "
            f"diff {a['pass1_diff']['diff']:+.3f} {a['pass1_diff']['ci']} "
            f"entities {a['entity_accuracy']}"
        )
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
