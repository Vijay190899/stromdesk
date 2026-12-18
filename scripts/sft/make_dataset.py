"""Build the SFT dataset from demonstrator trajectories on train seeds (issue #29).

Every trajectory must score 1.0 and pass the grounding check; one that does not stops the
script, because it would be a bug in the demonstrator. Each conversation is also encoded with
the model's tokenizer, which checks that every agent turn sits exactly where the evaluation's
generation prompt puts it (`stromdesk.sft.encode`).

The data is written outside the repository (it is regenerated from code); the statistics and
the file's sha256 are committed:

    uv run python scripts/sft/make_dataset.py --n 3000 \
        --out ~/data/sft/demo-v1.jsonl --stats docs/results/stage4/sft-data-demo-v1.json

With `--voice`, the demonstrator hears the caller over the voice channel and identifies them
from the transcripts, asking again up to `--retries` times (EXP-015). Episodes in which a value
of the request was lost on the line are dropped, because a model trained on them would learn to
invent it; seeds are played until `--n` conversations are kept.

With `--benchmark 0.2` the conversations are those of the v0.2 reference agent on v0.2 train
seeds, with its notes (ADR-0023, ADR-0029) when `--notes` is given (EXP-023).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter
from datetime import date
from pathlib import Path

MODEL = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
CHUNK = 250  # voice: tasks played in step
# copied values whose origin the grounding check can tell in v0.2 conversations
IDENTIFIERS = {"customer_id", "meter_number", "malo_id", "contract_id", "iban", "holder", "name"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=["0.1", "0.2"], default="0.1")
    parser.add_argument("--n", type=int, default=3000, help="number of train tasks")
    parser.add_argument("--skip", type=int, default=0, help="start after this many train seeds")
    parser.add_argument("--variant", type=int, default=0, help="demonstrator phrasing variant")
    parser.add_argument("--voice", action="store_true", help="play over the voice channel")
    parser.add_argument("--retries", type=int, default=2, help="voice: how often to ask again")
    parser.add_argument("--voice-cache", type=Path)
    parser.add_argument("--notes", action="store_true", help="calculations first (ADR-0023)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    args = parser.parse_args()
    v02 = args.benchmark == "0.2"
    if v02 and (args.voice or args.variant):
        parser.error("--benchmark 0.2: text only, variant 0")

    from transformers import AutoTokenizer

    from stromdesk import splits
    from stromdesk.demonstrator import run_by_ear, run_demonstrator
    from stromdesk.grounding import ungrounded
    from stromdesk.sft import encode, openai_chat, tool_schemas
    from stromdesk.voice.channel import VoiceChannel
    from stromdesk.voice.listen import misheard_request

    played = Counter()
    repaired: Counter = Counter()  # values that differ from the transcript's spelling

    def by_text():
        if v02:
            from stromdesk.v02 import splits as splits_v02
            from stromdesk.v02.agent import run_reference

            seeds, play = splits_v02.train_seeds(args.skip + args.n), run_reference
        else:
            seeds, play = splits.train_seeds(args.skip + args.n), run_demonstrator
        for seed in seeds[args.skip :]:
            env, messages = play(seed, args.variant, args.notes)
            problems = ungrounded(messages)
            if v02:  # amounts and dates are computed (notes) or spoken; the reward checks them
                problems = [p for p in problems if p[1] in IDENTIFIERS]
            if env.result.reward != 1.0 or problems:
                raise SystemExit(f"demonstrator failed on train seed {seed}")
            played["tasks"] += 1
            yield seed, env, messages

    def by_voice():
        worker = Path(__file__).resolve().parents[1] / "voice" / "worker.py"
        seeds = splits.train_seeds(args.skip + 2 * args.n)[args.skip :]
        kept = 0
        with VoiceChannel.local(worker, cache=args.voice_cache) as channel:
            for start in range(0, len(seeds), CHUNK):
                chunk = seeds[start : start + CHUNK]
                for seed, (env, messages) in zip(
                    chunk,
                    run_by_ear(chunk, channel, args.retries, args.variant, args.notes),
                    strict=True,
                ):
                    played["tasks"] += 1
                    if misheard_request(env.task, messages[1]["content"]):
                        played["dropped: request misheard"] += 1
                    elif env.result.reward != 1.0:
                        played["dropped: caller not identified"] += 1
                    else:
                        repaired.update(key for _, key, _ in ungrounded(messages))
                        yield seed, env, messages
                        kept += 1
                        if kept == args.n:
                            return
                print(dict(played), flush=True)
        raise SystemExit("not enough usable voice episodes")

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    if v02:
        from stromdesk.v02.env import StromdeskEnv as env_class
    tools = tool_schemas(env_class if v02 else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, Counter] = {
        "intent": Counter(),
        "complication": Counter(),
        "language": Counter(),
    }
    tokens, trained, turns = [], [], []
    with args.out.open("w", encoding="utf-8") as f:
        for seed, env, messages in by_voice() if args.voice else by_text():
            chat = openai_chat(messages)
            enc = encode(tokenizer, chat, tools)
            t = env.task
            counts["intent"][t.intent] += 1
            counts["language"][t.language] += 1
            counts["complication"].update(t.complications or ["none"])
            tokens.append(len(enc["input_ids"]))
            trained.append(sum(lab != -100 for lab in enc["labels"]))
            turns.append(sum(m["role"] == "assistant" for m in chat))
            row = {"task_seed": seed, "variant": args.variant, "messages": chat}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def summary(values: list[int]) -> dict:
        return {
            "min": min(values),
            "mean": round(statistics.mean(values), 1),
            "max": max(values),
            "total": sum(values),
        }

    stats = {
        "dataset": ("v0.2 reference agent" if v02 else "demonstrator")
        + " trajectories, scripted customer, "
        + ("voice" if args.voice else "text"),
        "benchmark": args.benchmark,
        "date": date.today().isoformat(),
        "split": "train",
        "seeds": f"train seeds {args.skip} to {args.skip + played['tasks'] - 1} "
        "(splits.train_seeds order)",
        "variant": args.variant,
        "working_notes": args.notes,
        "n_conversations": args.n,
        "all_reward_1_and_grounded": True,
        "voice": {
            "retries": args.retries,
            "played": dict(played),
            "values_not_spelled_as_heard": dict(repaired),
        }
        if args.voice
        else None,
        "tokenizer": f"{MODEL}@{REVISION}",
        "tokens_per_conversation": summary(tokens),
        "trained_tokens_per_conversation": summary(trained),
        "agent_turns_per_conversation": summary(turns),
        "by_intent": dict(sorted(counts["intent"].items())),
        "by_complication": dict(sorted(counts["complication"].items())),
        "by_language": dict(sorted(counts["language"].items())),
        "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
    }
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    args.stats.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
