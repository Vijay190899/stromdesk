"""The voice ceiling: how far can an agent get that only has the transcript (EXP-015, issue #32)?

    uv run python scripts/voice/voice_ceiling.py --cache ~/runs/voice-cache.jsonl \
        --model-voice docs/results/stage4/voice-dev-sft-demo-v1.json \
        --out docs/results/stage4/voice-ceiling.json

The demonstrator plays quick dev over the voice channel. It identifies the caller from the
transcripts alone and asks again up to N times. An episode counts as reachable when it scores
1.0 and every value of the caller's request is in the transcript of the opening, because the
scripted customer of v0.1 does not repeat the request. With `--model-voice`, the failures of a
model's voice run are split into those such an agent would have solved and the rest.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from datetime import date
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=500, help="first N dev tasks")
    parser.add_argument("--retries", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--model-voice", type=Path, help="voice result file of a model")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from stromdesk import splits
    from stromdesk.demonstrator import run_by_ear
    from stromdesk.evaluate import bootstrap_ci
    from stromdesk.voice.channel import VoiceChannel
    from stromdesk.voice.listen import misheard_request

    def rate(values: list[float]) -> dict:
        lo, hi = bootstrap_ci(values)
        return {
            "mean": round(sum(values) / len(values), 4),
            "ci": [round(lo, 4), round(hi, 4)],
            "n": len(values),
        }

    seeds = splits.dev_seeds(args.n)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    report: dict = {
        "git_sha": sha.strip(),
        "benchmark_version": splits.BENCHMARK_VERSION,
        "split": f"dev, first {args.n}",
        "customer_simulator": "scripted",
        "date": date.today().isoformat(),
        "by_retries": {},
    }
    reachable: dict[int, dict[str, bool]] = {}
    with VoiceChannel.local(Path(__file__).with_name("worker.py"), cache=args.cache) as channel:
        for retries in args.retries:
            played = run_by_ear(seeds, channel, retries=retries)
            rows = []
            for env, _ in played:
                missing = misheard_request(env.task, env.episode.messages[0].heard or "")
                rows.append((env, missing, env.result.reward == 1.0))
            reachable[retries] = {e.task.task_id: ok and not miss for e, miss, ok in rows}
            report["by_retries"][retries] = {
                "reachable": rate([float(ok and not miss) for _, miss, ok in rows]),
                "reachable_by_language": {
                    lang: rate(
                        [float(ok and not m) for e, m, ok in rows if e.task.language == lang]
                    )
                    for lang in ("de", "en")
                },
                "request_misheard": sum(bool(miss) for _, miss, _ in rows),
                "identity_not_verified": sum(not ok for *_, ok in rows),
                "both": sum(bool(miss) and not ok for _, miss, ok in rows),
                "agent_messages_per_episode": round(
                    sum(e.result.diagnostics["agent_messages"] for e, *_ in rows) / len(rows), 2
                ),
            }
            print(retries, json.dumps(report["by_retries"][retries]), flush=True)
        report["misheard_request_values"] = dict(
            Counter(v for _, miss, _ in rows for v in miss).most_common()
        )
        report["not_verified_tasks"] = [e.task.task_id for e, _, ok in rows if not ok]
        report["misheard_request_tasks"] = {e.task.task_id: miss for e, miss, _ in rows if miss}
        report["voice"] = {**channel.info, "stats": channel.stats}
    if args.model_voice:
        model = json.loads(args.model_voice.read_text(encoding="utf-8"))
        reward = {e["task"]: e["reward"] for e in model["episodes"]}
        report["model"] = {
            "file": args.model_voice.name,
            "pass1": model["metrics"]["pass1"]["mean"],
        }
        for retries, ok in reachable.items():
            report["model"][f"retries_{retries}"] = {
                "model_fails": sum(r < 1 for r in reward.values()),
                "of_these_reachable": sum(reward[t] < 1 and ok[t] for t in reward),
                "model_passes_but_not_counted_reachable": sum(
                    reward[t] == 1 and not ok[t] for t in reward
                ),
            }
        print(json.dumps(report["model"], indent=1))
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
