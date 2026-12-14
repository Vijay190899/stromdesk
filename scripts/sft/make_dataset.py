"""Build the SFT dataset from demonstrator trajectories on train seeds (issue #29).

Every trajectory must score 1.0 and pass the grounding check; one that does not stops the
script, because it would be a bug in the demonstrator. Each conversation is also encoded with
the model's tokenizer, which checks that every agent turn sits exactly where the evaluation's
generation prompt puts it (`stromdesk.sft.encode`).

The data is written outside the repository (it is regenerated from code); the statistics and
the file's sha256 are committed:

    uv run python scripts/sft/make_dataset.py --n 3000 \
        --out ~/data/sft/demo-v1.jsonl --stats docs/results/stage4/sft-data-demo-v1.json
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=3000, help="number of train tasks")
    parser.add_argument("--skip", type=int, default=0, help="start after this many train seeds")
    parser.add_argument("--variant", type=int, default=0, help="demonstrator phrasing variant")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    from stromdesk import splits
    from stromdesk.demonstrator import run_demonstrator
    from stromdesk.grounding import ungrounded
    from stromdesk.sft import encode, openai_chat, tool_schemas

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tools = tool_schemas()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, Counter] = {
        "intent": Counter(),
        "complication": Counter(),
        "language": Counter(),
    }
    tokens, trained, turns = [], [], []
    with args.out.open("w", encoding="utf-8") as f:
        for seed in splits.train_seeds(args.skip + args.n)[args.skip :]:
            env, messages = run_demonstrator(seed, args.variant)
            if env.result.reward != 1.0 or ungrounded(messages):
                raise SystemExit(f"demonstrator failed on train seed {seed}")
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
        "dataset": "demonstrator trajectories, scripted customer, text",
        "date": date.today().isoformat(),
        "split": "train",
        "seeds": f"train seeds {args.skip} to {args.skip + args.n - 1} (splits.train_seeds order)",
        "variant": args.variant,
        "n_conversations": args.n,
        "all_reward_1_and_grounded": True,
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
