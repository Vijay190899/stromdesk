"""Evaluation harness (EVAL_PROTOCOL): run a model on a split, compute metrics with CIs.

The model is any function from a batch of chats to a batch of raw completions,
so this module has no inference dependency. `scripts/eval/run_eval.py` plugs in
vLLM. Tool calls are parsed from the raw text here, by one parser for every
model, rather than by each inference engine's own parser, so that all models
in a comparison are read the same way.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from typing import Any

from stromdesk.env import StromdeskEnv, Turn, start, turn_steps
from stromdesk.llm_customer import CustomerRequest
from stromdesk.shift import Shift
from stromdesk.tasks import Task
from stromdesk.voice import VoiceRequest

Generate = Callable[[list[list[dict[str, Any]]]], list[str]]

_TOOL_CALL = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
_XML_FUNCTION = re.compile(r"<function=([\w.-]+)>(.*?)(?:</function>|$)", re.S)
_XML_PARAMETER = re.compile(r"<parameter=([\w.-]+)>\s*(.*?)\s*</parameter>", re.S)
_THINK = re.compile(r"<think>.*?</think>", re.S)


def _value(text: str) -> Any:
    """A parameter value: JSON numbers, booleans and objects are decoded, anything else is text.

    Numbers with a leading zero (postcodes such as 04122) stay text.
    """
    text = text.strip()
    if re.fullmatch(r"0\d+", text):
        return text
    try:
        return json.loads(text)
    except ValueError:
        return text


def parse_turn(text: str) -> Turn:
    """Split a raw completion into tool calls and visible text.

    Understands Qwen3's JSON form (`<tool_call>{"name": ..., "arguments": {...}}</tool_call>`)
    and Qwen3.5's XML form (`<tool_call><function=name><parameter=p>v</parameter>...`).
    A call that cannot be read becomes a call to the tool name "unparseable", so it is
    logged as a failed call instead of silently ending the episode.
    """
    text = _THINK.sub("", text)
    calls = []
    for block in _TOOL_CALL.findall(text):
        block = block.strip()
        fn = _XML_FUNCTION.search(block)
        if fn:
            args = {k: _value(v) for k, v in _XML_PARAMETER.findall(fn.group(2))}
            calls.append({"name": fn.group(1), "arguments": args})
            continue
        try:
            data = json.loads(block)
            args = data.get("arguments", data.get("parameters", {}))
            if isinstance(args, str):
                args = json.loads(args)
            calls.append({"name": str(data["name"]), "arguments": dict(args)})
        except (ValueError, KeyError, TypeError, AttributeError):
            calls.append({"name": "unparseable", "arguments": {}})
    content = _TOOL_CALL.sub("", text).strip()
    return {"tool_calls": calls, "content": content} if calls else {"content": content}


def run_batch(
    seeds: Sequence[int],
    generate: Generate,
    max_turns: int = 30,
    customer_factory: Callable[[Task], Any] | None = None,
    customer_generate: Callable[[Sequence[CustomerRequest]], list[str]] | None = None,
    voice: Callable[[Sequence[VoiceRequest]], list[str]] | None = None,
    shift: Shift | None = None,
    env_class: type[StromdeskEnv] | None = None,
    plain_answer_ends: bool | None = None,
    progress: Callable[[int, int, int], None] | None = None,
) -> list[StromdeskEnv]:
    """Play all tasks in lockstep: one `generate` call per turn for every unfinished episode.

    With an LLM customer, the customer answers of all episodes in a turn are generated
    together too: one `customer_generate` call per round of answers. On the voice track
    (`voice` given), every customer turn, the opening included, is transcribed in batches
    the same way, and the agent sees only the transcripts. `progress(turn, active, total)` is
    called after every turn, so a long run shows how far it has come.
    """
    episodes = [
        start(
            s,
            customer_factory,
            voice=voice is not None,
            shift=shift,
            env_class=env_class,
            plain_answer_ends=plain_answer_ends,
        )
        for s in seeds
    ]
    if voice is not None:
        heard = voice([env._opening_request() for env, _ in episodes])
        for (env, messages), h in zip(episodes, heard, strict=True):
            env._hear_opening(h)
            messages[1]["content"] = h
    active = list(range(len(episodes)))
    for turn in range(max_turns):
        if not active:
            break
        texts = generate([episodes[i][1] for i in active])
        steps, pending, ended = {}, {}, {}
        for i, text in zip(active, texts, strict=True):
            env, messages = episodes[i]
            steps[i] = turn_steps(env, messages, parse_turn(text))
            _advance(steps[i], i, None, pending, ended)
        while pending:
            answers = _resolve(pending, customer_generate, voice)
            pending = {}
            for i, answer in answers.items():
                _advance(steps[i], i, answer, pending, ended)
        active = [i for i in active if not ended[i]]
        if progress is not None:
            progress(turn + 1, len(active), len(episodes))
    for i in active:  # out of turns: scored as they stand
        episodes[i][0]._finish(None)
    return [env for env, _ in episodes]


def _resolve(pending: dict, customer_generate, voice) -> dict[int, str]:
    """Answer every pending request: customer requests in one batch, voice requests in one."""
    out: dict[int, str] = {}
    for kind, resolver, missing in (
        (CustomerRequest, customer_generate, "the customer needs a model: pass customer_generate"),
        (VoiceRequest, voice, "the voice track needs a channel: pass voice"),
    ):
        ids = [i for i, r in pending.items() if isinstance(r, kind)]
        if not ids:
            continue
        if resolver is None:
            raise RuntimeError(missing)
        out |= dict(zip(ids, resolver([pending[i] for i in ids]), strict=True))
    return out


def _advance(steps, i: int, answer: str | None, pending: dict, ended: dict) -> None:
    """Run one episode's turn until it needs a customer answer or the turn is over."""
    try:
        pending[i] = next(steps) if answer is None else steps.send(answer)
    except StopIteration as stop:
        ended[i] = stop.value


def transcript_of(env: StromdeskEnv) -> dict[str, Any]:
    """The saved form of one contact, as `scripts/eval/run_eval.py` writes it for dev."""
    e = env.episode
    return {
        "task": env.task.task_id,
        "messages": [
            [m.role, m.text] if m.heard is None else [m.role, m.text, m.heard] for m in e.messages
        ],
        "calls_before": [m.calls_before for m in e.messages],
        "tags": [list(m.tags) for m in e.messages],
        "calls": [[c.name, c.args, c.result] for c in e.calls],
        "notes": e.notes,
    }


# statistics -------------------------------------------------------------------


def bootstrap_ci(
    values: Sequence[float], n: int = 10_000, seed: int = 0, level: float = 0.95
) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean, resampling tasks."""
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(values[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    lo = means[int((1 - level) / 2 * n)]
    hi = means[min(int((1 + level) / 2 * n), n - 1)]
    return (lo, hi)


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n: int = 10_000, seed: int = 0
) -> dict[str, float]:
    """Mean difference a - b on the same tasks, its 95 % CI, and the share of resamples <= 0."""
    if len(a) != len(b):
        raise ValueError("paired bootstrap needs results on the same tasks")
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    lo, hi = bootstrap_ci(diffs, n, seed)
    rng = random.Random(seed + 1)
    k = len(diffs)
    le0 = sum(sum(diffs[rng.randrange(k)] for _ in range(k)) <= 0 for _ in range(n)) / n
    return {"diff": sum(diffs) / k, "ci_low": lo, "ci_high": hi, "p_le_0": le0}


# metrics ----------------------------------------------------------------------


def _rate(values: Sequence[float]) -> dict[str, float]:
    lo, hi = bootstrap_ci(values)
    return {
        "mean": round(sum(values) / len(values), 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
    }


def metrics(envs: Sequence[StromdeskEnv]) -> dict[str, Any]:
    """pass^1 with CI, gate breakdown, critical-violation rates and efficiency (EVAL_PROTOCOL)."""
    results = [e.result for e in envs]
    rewards = [r.reward for r in results]
    critical = [[v.clause for v in r.violations if v.severity == "critical"] for r in results]
    by: dict[str, dict[str, list[float]]] = {
        "language": defaultdict(list),
        "intent": defaultdict(list),
    }
    for e, r in zip(envs, rewards, strict=True):
        by["language"][e.task.language].append(r)
        by["intent"][e.task.intent].append(r)
    clause_counts = Counter(c for cs in critical for c in set(cs))
    wins = [e for e in envs if e.result.reward == 1.0]
    n = len(envs)
    return {
        "n_tasks": n,
        "pass1": _rate(rewards),
        "gate_fail_share": {
            "policy": round(sum(1 - r.g_policy for r in results) / n, 4),
            "state": round(sum(1 - r.g_state for r in results) / n, 4),
            "communication": round(sum(1 - r.g_communication for r in results) / n, 4),
        },
        "critical_violation_rate": round(sum(bool(cs) for cs in critical) / n, 4),
        "critical_violation_rate_by_clause": {
            k: round(v / n, 4) for k, v in sorted(clause_counts.items())
        },
        "pass1_by_language": {k: _rate(v) for k, v in sorted(by["language"].items())},
        "pass1_by_intent": {k: round(sum(v) / len(v), 4) for k, v in sorted(by["intent"].items())},
        "efficiency": {
            "tool_calls_per_success": round(
                sum(e.result.diagnostics["tool_calls"] for e in wins) / len(wins), 2
            )
            if wins
            else None,
            "failed_tool_call_share": round(
                sum(e.result.diagnostics["failed_tool_calls"] for e in envs)
                / max(sum(e.result.diagnostics["tool_calls"] for e in envs), 1),
                4,
            ),
            "agent_messages_per_episode": round(
                sum(e.result.diagnostics["agent_messages"] for e in envs) / n, 2
            ),
        },
    }
