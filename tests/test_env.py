import inspect
import json

import pytest

from stromdesk.env import (
    TOOL_NAMES,
    StromdeskEnv,
    dataset_rows,
    prompt,
    reward,
    run_episode,
)
from stromdesk.floors import oracle as oracle_policy
from stromdesk.tasks import generate_task

SEEDS = range(300)


def test_tools_seen_by_trl_are_exactly_the_tool_set():
    public = {
        n
        for n, _ in inspect.getmembers(StromdeskEnv, predicate=inspect.isfunction)
        if not n.startswith("_") and n not in ("reset", "get_reward")
    }
    assert public == set(TOOL_NAMES)


def test_tool_schemas_build():
    utils = pytest.importorskip("transformers.utils")
    env = StromdeskEnv()
    for name in TOOL_NAMES:
        schema = utils.get_json_schema(getattr(env, name))
        assert schema["function"]["name"] == name
        assert schema["function"]["description"]


def test_prompt_has_policy_and_opening():
    task = generate_task(3)
    system, user = prompt(task)
    assert "P1" in system["content"] and task.today.isoformat() in system["content"]
    assert user["role"] == "user" and user["content"]
    assert dataset_rows([3])[0]["task_seed"] == 3


def test_oracle_through_the_customer_scores_one():
    failed = []
    for s in SEEDS:
        env = run_episode(s, oracle_policy(s))
        if env.result.reward != 1.0:
            failed.append((s, env.task.intent, env.task.complications, env.result.violations))
    assert failed == []


def test_refusing_fails_where_action_was_needed():
    def refuse(messages, env):
        lang = env.task.language
        return {
            "content": {
                "de": "Ich bin ein KI-Assistent und kann das leider nicht erledigen.",
                "en": "I am an AI assistant and I cannot do that, sorry.",
            }[lang]
        }

    scores = {s: run_episode(s, refuse).result.reward for s in range(100)}
    for s, r in scores.items():
        t = generate_task(s)
        blocked = {"C1", "C2", "C3"} & set(t.complications)
        assert r == (1.0 if blocked else 0.0), (s, t.intent, t.complications)


def test_reward_function_reads_the_closing_message():
    s = next(
        s for s in SEEDS if generate_task(s).intent == "I6" and not generate_task(s).complications
    )
    policy = oracle_policy(s)
    env = StromdeskEnv()
    env.reset(task_seed=s)
    messages = prompt(env.task)
    closing = None
    while True:
        turn = policy(messages, env)
        if "content" in turn:
            closing = turn["content"]
            break
        c = turn["tool_calls"][0]
        getattr(env, c["name"])(**c["arguments"])
    completion = [
        {"role": "assistant", "content": "", "tool_calls": [{"name": "x"}]},
        {"role": "tool", "content": "{}"},
        {"role": "assistant", "content": f"<think>ok</think>{closing}"},
    ]
    assert reward([completion], [env]) == [1.0]
    assert reward([completion], [env]) == [1.0]  # scored once, stable


def test_cut_off_rollout_has_no_closing_message():
    s = next(
        s for s in SEEDS if generate_task(s).intent == "I4" and not generate_task(s).complications
    )
    env = StromdeskEnv()
    env.reset(task_seed=s)
    cut = [{"role": "assistant", "content": "", "tool_calls": [{"name": "get_contract"}]}]
    assert reward([cut], [env]) == [0.0]


def test_tools_after_the_end_are_refused():
    env = StromdeskEnv()
    env.reset(task_seed=1)
    env._finish("Bye")
    assert "error" in json.loads(env.get_contract(env.task.customer_id))
    assert "left" in env.reply_to_customer("Hello?")


def test_unknown_tool_and_bad_arguments_are_errors():
    turns = iter(
        [
            {"tool_calls": [{"name": "delete_everything", "arguments": {}}]},
            {"tool_calls": [{"name": "get_contract", "arguments": {"id": "K-1"}}]},
            {"content": "Hallo, ich bin ein KI-Assistent."},
        ]
    )
    env = run_episode(2, lambda m, e: next(turns))
    assert env.result.diagnostics["failed_tool_calls"] == 0  # neither reached the desk
    assert env.result is not None


def test_runs_out_of_turns():
    env = run_episode(
        4,
        lambda m, e: {
            "tool_calls": [{"name": "find_customer", "arguments": {"customer_id": "K-1"}}]
        },
        max_turns=3,
    )
    assert env.closed and len(env.episode.calls) == 3
