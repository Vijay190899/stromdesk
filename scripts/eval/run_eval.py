"""Evaluate a model on a benchmark split with vLLM (issue #18, EVAL_PROTOCOL).

Runs in the vLLM tool environment (ADR-0015). The package is installed there once,
editable and without dependencies, so vLLM keeps its own pinned versions:

    uv pip install --python ~/.venvs/vllm/bin/python --no-deps -e .
    VLLM_WSL2_ENABLE_PIN_MEMORY=1 ~/.venvs/vllm/bin/python scripts/eval/run_eval.py \
        --model Qwen/Qwen3.5-2B --split dev --out docs/results/stage2/dev-qwen3.5-2b.json

Decoding follows EVAL_PROTOCOL: greedy for pass^1, thinking off, a fixed token cap per
turn and a turn cap per episode. The scripted customer plays the caller, or with
`--customer-url` a model behind an OpenAI-compatible server (issue #19). `--temperature`,
`--top-p` and `--sample-seed` are for variance measurements (issue #22), not for reported
pass^1 numbers.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from datetime import date
from pathlib import Path

REVISIONS = {
    "Qwen/Qwen3.5-0.8B": "2fc06364715b967f1860aea9cf38778875588b17",
    "Qwen/Qwen3.5-2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
}
MULTIMODAL_PREFIX = "Qwen/Qwen3.5-"  # vision-language checkpoints: load the language model only


def resolve_revision(model: str) -> str:
    if model in REVISIONS:
        return REVISIONS[model]
    from huggingface_hub import HfApi

    return HfApi().model_info(model).sha


def git_sha() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--benchmark", choices=["0.1", "0.2"], default="0.1")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--limit", type=int, help="first N tasks of the split (pilot runs)")
    parser.add_argument(
        "--quick", action="store_true", help="quick dev: the first DEV_QUICK (500) dev tasks"
    )
    parser.add_argument(
        "--split-part",
        choices=["benchmark", "train"],
        default="benchmark",
        help="train: tasks from the start of the train range, to compare with dev (EXP-020)",
    )
    parser.add_argument("--intents", default="", help="only these, e.g. I2,I4 (with --limit)")
    parser.add_argument("--shift", default="", help="changed tasks, e.g. prices=round (EXP-020)")
    parser.add_argument(
        "--id-attempts", type=int, help="v0.2: this limit of dates of birth in every task (EXP-023)"
    )
    parser.add_argument(
        "--identities", default="", help="v0.2 dev: only callers of these kinds, e.g. guess,retry"
    )
    parser.add_argument("--no-policy", action="store_true", help="prompt without the policy text")
    parser.add_argument(
        "--plain-answers",
        choices=["end", "reply"],
        help="a turn without a tool call ends the contact (default in v0.1), or the caller "
        "answers it (default in v0.2, ADR-0026)",
    )
    parser.add_argument("--max-tokens", type=int, default=512, help="per turn")
    parser.add_argument("--max-turns", type=int, help="default: 30 in v0.1, 40 in v0.2")
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument(
        "--max-num-seqs", type=int, default=32, help="EXP-003: the default 256 leaves no KV cache"
    )
    parser.add_argument(
        "--temperature", type=float, default=0.0, help="0 = greedy (the benchmark default)"
    )
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--sample-seed", type=int, default=0, help="engine seed for sampling")
    parser.add_argument(
        "--voice", action="store_true", help="voice track: customer turns via TTS, line, ASR"
    )
    parser.add_argument("--voice-device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--voice-python", default=str(Path.home() / ".venvs/voice/bin/python"))
    parser.add_argument("--voices-dir", default=str(Path.home() / "voices"))
    parser.add_argument("--voice-cache", type=Path, help="transcript cache (JSON lines)")
    parser.add_argument("--customer-url", help="a model plays the caller: server URL, .../v1")
    parser.add_argument("--customer-model", help="model name at --customer-url")
    parser.add_argument("--customer-revision", help="recorded in the report")
    parser.add_argument("--sim-seed", type=int, default=0, help="seed of the model customer")
    parser.add_argument("--cost-eur", type=float, default=0, help="rented GPU cost of this run")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.customer_url and not (args.customer_model and args.customer_revision):
        parser.error("--customer-url needs --customer-model and --customer-revision")

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    import stromdesk
    from stromdesk import splits as splits_v01
    from stromdesk.evaluate import metrics, run_batch, transcript_of
    from stromdesk.sft import openai_chat, tool_schemas
    from stromdesk.shift import Shift
    from stromdesk.voice.metrics import voice_metrics

    v02 = args.benchmark == "0.2"
    splits, env_class = splits_v01, None
    if v02:
        if args.shift or args.intents or args.voice or args.customer_url:
            parser.error("--shift, --intents, --voice and --customer-url: v0.1 only so far")
        from stromdesk.v02 import splits
        from stromdesk.v02.env import StromdeskEnv as env_class
        from stromdesk.v02.metrics import metrics_v02 as metrics
        from stromdesk.v02.tasks import generate_task

        if args.id_attempts is not None:
            env_class = type(env_class.__name__, (env_class,), {"id_attempts": args.id_attempts})
    elif args.id_attempts is not None or args.identities:
        parser.error("--id-attempts and --identities: v0.2 only")
    if args.identities and args.split != "dev":
        parser.error("--identities: dev split only")
    args.max_turns = args.max_turns or (40 if v02 else 30)
    args.plain_answers = args.plain_answers or ("reply" if v02 else "end")
    if args.quick:
        args.limit = splits.DEV_QUICK
    shift = Shift.parse(args.shift)
    if args.intents:
        if args.split == "test" or not args.limit:
            parser.error("--intents needs --limit and the dev split")
        first = splits.TRAIN_START if args.split_part == "train" else splits.DEV_START
        seeds = splits.seeds_with(set(args.intents.split(",")), args.limit, first)
    elif args.split_part == "train":
        seeds = splits.train_seeds(args.limit or splits.DEV_SIZE)
    else:
        seeds = splits.dev_seeds() if args.split == "dev" else splits.test_seeds()
        if args.limit:
            seeds = seeds[: args.limit]
    if args.identities:
        kinds = set(args.identities.split(","))
        seeds = [s for s in seeds if generate_task(s, args.id_attempts).caller.identity in kinds]
    customer = None
    if args.customer_url:
        from stromdesk.customer_client import HTTPCustomer
        from stromdesk.llm_customer import LLMCustomer, audit

        customer = HTTPCustomer(args.customer_url, args.customer_model)
        customer.check()  # before the agent is loaded
    channel = None
    if args.voice:  # started first, so the ASR model is on the GPU before vLLM takes its share
        from stromdesk.voice.channel import VoiceChannel

        channel = VoiceChannel.local(
            Path(__file__).resolve().parents[1] / "voice" / "worker.py",
            cache=args.voice_cache,
            python=args.voice_python,
            voices_dir=args.voices_dir,
            device=args.voice_device,
        )
    # A merged SFT model (scripts/sft/merge_adapter.py) is a local directory that names its base.
    merge_info = Path(args.model) / "stromdesk_merge.json"
    adapter = json.loads(merge_info.read_text()) if merge_info.exists() else None
    base = adapter["base_model"] if adapter else args.model
    revision = adapter["base_revision"] if adapter else resolve_revision(args.model)
    extra = {"language_model_only": True} if base.startswith(MULTIMODAL_PREFIX) else {}
    llm = LLM(
        model=args.model,
        revision=None if adapter else revision,
        dtype="float16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        seed=args.sample_seed,
        **extra,
    )
    tools = tool_schemas(env_class)
    sampling = SamplingParams(
        temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens
    )
    template = {"enable_thinking": False}
    tokenizer = llm.get_tokenizer()
    budget = args.max_model_len - args.max_tokens
    stats = {"generate_calls": 0, "too_long": 0}

    def fits(chat) -> bool:
        ids = tokenizer.apply_chat_template(
            chat, tools=tools, add_generation_prompt=True, tokenize=True, **template
        )
        ids = ids["input_ids"] if hasattr(ids, "keys") else ids
        return len(ids) <= budget

    def generate(chats: list[list[dict]]) -> list[str]:
        stats["generate_calls"] += 1
        converted = [openai_chat(c) for c in chats]
        if args.no_policy:  # keep the role and the date, drop everything after them
            for c in converted:
                c[0] = {**c[0], "content": c[0]["content"].split("\n\n# ")[0]}
        ok = [fits(c) for c in converted]
        stats["too_long"] += ok.count(False)
        todo = [c for c, f in zip(converted, ok, strict=True) if f]
        outs = iter(
            llm.chat(todo, sampling, tools=tools, chat_template_kwargs=template, use_tqdm=False)
            if todo
            else []
        )
        # A chat over the length budget gets an empty answer, which closes its episode.
        return [next(outs).outputs[0].text if f else "" for f in ok]

    start = time.perf_counter()

    def progress(turn: int, active: int, total: int) -> None:
        minutes = (time.perf_counter() - start) / 60
        print(f"turn {turn}: {total - active} of {total} done, {minutes:.1f} min", flush=True)

    envs = run_batch(
        seeds,
        generate,
        max_turns=args.max_turns,
        customer_factory=(lambda t: LLMCustomer(t, args.sim_seed)) if customer else None,
        customer_generate=customer,
        voice=channel,
        shift=shift,
        env_class=env_class,
        plain_answer_ends=args.plain_answers == "end",
        progress=progress,
    )
    wall = time.perf_counter() - start

    customer_info = None
    if customer:
        audits = [
            audit(e.task, [(m.role, m.text) for m in e.episode.messages if m.role != "system"])
            for e in envs
        ]
        customer_info = {
            "model": args.customer_model,
            "revision": args.customer_revision,
            "sim_seed": args.sim_seed,
            "temperature": customer.temperature,
            "max_tokens": customer.max_tokens,
            "stats": customer.stats,
            "episodes_with_leak": sum(bool(a["leaked"]) for a in audits),
            "episodes_with_invention": sum(bool(a["invented"]) for a in audits),
        }

    report = {
        "git_sha": git_sha(),
        "package_version": stromdesk.__version__,
        "benchmark_version": args.benchmark,
        "model": base,
        "model_revision": revision,
        "adapter": adapter,
        "decoding": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "sample_seed": args.sample_seed if args.temperature > 0 else None,
            "max_tokens_per_turn": args.max_tokens,
            "max_turns": args.max_turns,
            "thinking": False,
            "engine": f"vllm {vllm.__version__}",
            "dtype": "float16",
        },
        "customer_simulator": args.customer_model if customer else "scripted",
        "customer": customer_info,
        "split": args.split if args.split_part == "benchmark" else "train",
        "intents": args.intents or "all",
        "shift": args.shift or None,
        "id_attempts": args.id_attempts,
        "identities": args.identities or None,
        "policy_in_prompt": not args.no_policy,
        "plain_answers": args.plain_answers,
        "language": "all",
        "modality": "voice" if channel else "text",
        "voice": None if channel is None else {**channel.info, "stats": channel.stats},
        "n_tasks": len(seeds),
        "seeds": (
            f"the {len(seeds)} tasks of the split whose caller is {args.identities}"
            if args.identities
            else f"first {len(seeds)} of the split"
            if args.limit
            else "all"
        ),
        "hardware": f"{torch.cuda.get_device_name(0)}, {platform.system()}",
        "date": date.today().isoformat(),
        "cost_eur": args.cost_eur,
        "wall_seconds": round(wall, 1),
        "generate_calls": stats["generate_calls"],
        "episodes_over_length_budget": stats["too_long"],
        "metrics": metrics(envs),
        "voice_metrics": None if channel is None else voice_metrics(envs),
        "episodes": [
            {
                "task": e.task.task_id if args.split == "dev" else None,  # test seeds stay private
                "intent": e.task.intent,
                "complications": list(e.task.complications),
                "language": e.task.language,
                "reward": e.result.reward,
                "gates": [e.result.g_policy, e.result.g_state, e.result.g_communication],
                "violations": [v.clause for v in e.result.violations],
                "missing_facts": e.result.missing_facts,
                **e.result.diagnostics,
            }
            for e in envs
        ],
    }
    if args.split == "dev":  # full transcripts only for dev
        report["transcripts"] = [transcript_of(e) for e in envs]
    text = json.dumps(report, indent=1, ensure_ascii=False, default=str)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("model", "n_tasks", "wall_seconds")}, indent=1))
    print(json.dumps(report["metrics"], indent=1))
    if channel is not None:
        channel.close()
        print(json.dumps(report["voice_metrics"], indent=1))


if __name__ == "__main__":
    main()
