"""Validate the LLM-simulated customer (issue #19).

The oracle plays the agent (it needs no GPU); a pinned model plays the caller from the task's
fact sheet, with three sampling seeds. For every seed the script reports:

- oracle pass@1: must stay 1.0. It drops if the customer hangs up early, so later agent
  messages (and the facts in them) never reach the customer;
- answer rate: when the oracle asks for the customer ID, birth date, meter number or name and
  postcode, does the next reply contain the right value (or say the ID is unknown, in C6)?
- leaks and inventions (`llm_customer.audit`);
- language: share of model-written replies in the language the customer speaks at that point.

The scripted customer is measured the same way as a reference. Runs in the vLLM tool
environment (ADR-0015):

    VLLM_WSL2_ENABLE_PIN_MEMORY=1 ~/.venvs/vllm/bin/python scripts/benchmark/check_llm_customer.py \
        --tasks 100 --out docs/results/stage2/llm-customer-check.json

With `--url` the model runs in an OpenAI-compatible server instead, as in benchmark runs. The
report ends with the acceptance checks of ADR-0017 (`accepted`).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from collections import Counter
from datetime import date
from pathlib import Path

REVISIONS = {"Qwen/Qwen3.5-2B": "15852e8c16360a2fea060d615a32b45270f8a8fc"}
MULTIMODAL_PREFIX = "Qwen/Qwen3.5-"


def asked(text: str) -> set[str]:
    from stromdesk.customer import ASKS

    return {k for k, p in ASKS.items() if re.search(p, text, re.I)}


def answered(key: str, reply: str, task) -> bool | None:
    """Did `reply` give what the agent asked for? None if the key is not checked."""
    from stromdesk.text import compact, find_dates

    k = task.knows
    match key:
        case "customer_id":
            # "K-1234567", "K1234567" and "1234567" all count: callers drop the prefix.
            said = compact(reply).replace("-", "")
            if k["customer_id"] is None:
                return re.sub(r"\D", "", task.customer_id) not in said  # must not invent it
            return re.sub(r"\D", "", k["customer_id"]) in said
        case "birth_date":
            return k["birth_date"] in find_dates(reply)
        case "meter_number":
            return compact(k["meter_number"]) in compact(reply)
        case "name_postcode":
            return k["postcode"] in reply
    return None


def conversation_checks(env) -> dict:
    """Answer, language and leak checks on one finished episode."""
    from stromdesk.llm_customer import audit
    from stromdesk.text import detect_language

    msgs = env.episode.messages
    out = Counter()
    for i, m in enumerate(msgs[:-1]):
        nxt = msgs[i + 1]
        if m.role != "agent" or nxt.role != "customer":
            continue
        for key in asked(m.text):
            ok = answered(key, nxt.text, env.task)
            if ok is not None:
                out[f"asked_{key}"] += 1
                out[f"answered_{key}"] += ok
    for m in msgs[1:]:
        if m.role == "customer":
            got = detect_language(m.text)
            if got is not None:
                out["lang_checked"] += 1
                out["lang_ok"] += got == m.language
    history = [(m.role, m.text) for m in msgs if m.role in ("agent", "customer")]
    report = audit(env.task, history)
    out["leaked"] = len(report["leaked"])
    out["invented"] = len(report["invented"])
    return {"counts": dict(out), "audit": report}


def play(seeds, customer_factory, resolve) -> list:
    """The oracle through `turn_steps`, all episodes in lockstep; customer requests batched."""
    from stromdesk.env import start, turn_steps
    from stromdesk.floors import oracle

    episodes = [(start(s, customer_factory), oracle(s)) for s in seeds]
    active = list(range(len(episodes)))
    for _ in range(30):
        if not active:
            break
        steps, pending, ended = {}, {}, {}
        for i in active:
            (env, messages), policy = episodes[i]
            steps[i] = turn_steps(env, messages, policy(messages, env))
            _step(steps[i], i, None, pending, ended)
        while pending:
            answers = resolve(list(pending.values()))
            waiting, pending = list(pending), {}
            for i, a in zip(waiting, answers, strict=True):
                _step(steps[i], i, a, pending, ended)
        active = [i for i in active if not ended[i]]
    for i in active:
        episodes[i][0][0]._finish(None)
    return [env for (env, _), _ in episodes]


def _step(steps, i, answer, pending, ended) -> None:
    try:
        pending[i] = next(steps) if answer is None else steps.send(answer)
    except StopIteration as stop:
        ended[i] = stop.value


def summarise(envs) -> dict:
    total, checks = Counter(), [conversation_checks(e)["counts"] for e in envs]
    for c in checks:
        total.update(c)
    n = len(envs)
    rate = lambda a, b: round(total[a] / total[b], 4) if total[b] else None  # noqa: E731
    keys = ("customer_id", "birth_date", "meter_number", "name_postcode")
    return {
        "oracle_pass1": round(sum(e.result.reward for e in envs) / n, 4),
        "answer_rate": {k: rate(f"answered_{k}", f"asked_{k}") for k in keys},
        "asked": {k: total[f"asked_{k}"] for k in keys},
        "language_ok": rate("lang_ok", "lang_checked"),
        "episodes_with_leak": sum(c["leaked"] > 0 for c in checks),
        "episodes_with_invention": sum(c["invented"] > 0 for c in checks),
        "oracle_failures": [
            {
                "task": e.task.task_id,
                "gates": [e.result.g_policy, e.result.g_state, e.result.g_communication],
                "missing_facts": e.result.missing_facts,
                "violations": [v.clause for v in e.result.violations],
            }
            for e in envs
            if e.result.reward < 1
        ],
        "customer_replies_per_episode": round(
            sum(sum(m.role == "customer" for m in e.episode.messages) - 1 for e in envs) / n, 2
        ),
    }


def served(args):
    from stromdesk.customer_client import HTTPCustomer

    client = HTTPCustomer(args.url, args.model, args.temperature, args.max_tokens)
    client.check()
    return client


def in_process(args, revision: str):
    from vllm import LLM, SamplingParams

    extra = {"language_model_only": True} if args.model.startswith(MULTIMODAL_PREFIX) else {}
    llm = LLM(
        model=args.model,
        revision=revision,
        dtype="float16",
        max_model_len=8192,
        gpu_memory_utilization=0.8,
        max_num_seqs=32,
        seed=0,
        **extra,
    )

    def generate(requests) -> list[str]:
        params = [
            SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens, seed=r.seed)
            for r in requests
        ]
        outs = llm.chat(
            [r.messages for r in requests],
            params,
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=False,
        )
        return [o.outputs[0].text for o in outs]

    return generate


def acceptance(scripted: dict, seeds: list[dict], n_tasks: int) -> dict:
    """The thresholds of ADR-0017, applied to all simulator seeds together."""
    checks = {}
    for key, reference in scripted["answer_rate"].items():
        asked_n = sum(s["asked"][key] for s in seeds)
        if reference is None or not asked_n:
            continue
        rate = sum((s["answer_rate"][key] or 0) * s["asked"][key] for s in seeds) / asked_n
        checks[f"answers {key}"] = {
            "value": round(rate, 4),
            "at_least": round(reference - 0.05, 4),
            "ok": rate >= reference - 0.05,
        }
    language = min((s["language_ok"] or 0) for s in seeds)
    leaks = sum(s["episodes_with_leak"] for s in seeds)
    invented = sum(s["episodes_with_invention"] for s in seeds) / (n_tasks * len(seeds))
    passed = min(s["oracle_pass1"] for s in seeds)
    checks["language"] = {"value": language, "at_least": 0.98, "ok": language >= 0.98}
    checks["episodes with a leak"] = {"value": leaks, "at_most": 0, "ok": leaks == 0}
    checks["episodes with an invention"] = {
        "value": round(invented, 4),
        "at_most": 0.01,
        "ok": invented <= 0.01,
    }
    checks["oracle pass@1"] = {"value": passed, "at_least": 1.0, "ok": passed == 1.0}
    return {"accepted": all(c["ok"] for c in checks.values()), "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--tasks", type=int, default=100, help="number of dev tasks")
    parser.add_argument("--start", type=int, default=0, help="index of the first dev task")
    parser.add_argument("--sim-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--examples", type=int, default=12, help="conversations kept per seed")
    parser.add_argument("--url", help="OpenAI-compatible server that serves --model, .../v1")
    parser.add_argument("--revision", help="model revision (default: the pinned one)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    revision = args.revision or REVISIONS[args.model]

    from stromdesk import splits
    from stromdesk.customer import ScriptedCustomer
    from stromdesk.llm_customer import LLMCustomer

    seeds = splits.dev_seeds()[args.start : args.start + args.tasks]
    calls = Counter()
    generate = served(args) if args.url else in_process(args, revision)

    def resolve(requests) -> list[str]:
        calls["generate"] += 1
        calls["requests"] += len(requests)
        return generate(requests)

    report = {
        "check": "llm-customer",
        "git_sha": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
        "customer_model": args.model,
        "customer_revision": revision,
        "decoding": {
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "thinking": False,
        },
        "agent": "oracle",
        "tasks": f"dev tasks {args.start} to {args.start + len(seeds) - 1}",
        "date": date.today().isoformat(),
        "scripted": summarise(play(seeds, ScriptedCustomer, lambda rs: [])),
        "llm": {},
        "examples": {},
    }
    for sim in args.sim_seeds:
        t0 = time.perf_counter()
        envs = play(seeds, lambda task, sim=sim: LLMCustomer(task, sim_seed=sim), resolve)
        report["llm"][str(sim)] = summarise(envs) | {
            "wall_seconds": round(time.perf_counter() - t0)
        }
        report["examples"][str(sim)] = [
            {
                "task": e.task.task_id,
                "complications": list(e.task.complications),
                "reward": e.result.reward,
                "audit": conversation_checks(e)["audit"],
                "messages": [[m.role, m.text] for m in e.episode.messages],
            }
            for e in envs[: args.examples]
        ]
        print(sim, json.dumps(report["llm"][str(sim)]), flush=True)
    report["generate_calls"] = dict(calls)
    report |= acceptance(report["scripted"], list(report["llm"].values()), len(seeds))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("scripted", json.dumps(report["scripted"]))
    for name, check in report["checks"].items():
        print("ok  " if check["ok"] else "FAIL", name, check)
    print("accepted:", report["accepted"])


if __name__ == "__main__":
    main()
