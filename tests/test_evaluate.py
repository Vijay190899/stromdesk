import pytest

from stromdesk.env import apply_turn, start
from stromdesk.evaluate import (
    bootstrap_ci,
    metrics,
    paired_bootstrap,
    parse_turn,
    run_batch,
)
from stromdesk.floors import FLOORS


def test_parse_qwen35_xml_tool_call():
    text = (
        "<tool_call>\n<function=verify_identity>\n<parameter=customer_id>\nK-1234567\n"
        "</parameter>\n<parameter=birth_date>\n1988-05-03\n</parameter>\n</function>\n"
        "</tool_call>"
    )
    assert parse_turn(text) == {
        "tool_calls": [
            {
                "name": "verify_identity",
                "arguments": {"customer_id": "K-1234567", "birth_date": "1988-05-03"},
            }
        ],
        "content": "",
    }


def test_parse_qwen3_json_tool_calls_and_values():
    text = (
        'Moment.<tool_call>\n{"name": "submit_meter_reading", "arguments": '
        '{"malo_id": "51234567890", "value_kwh": 12345, "reading_date": "2027-01-02"}}\n'
        '</tool_call><tool_call>{"name": "get_contract", "arguments": '
        '"{\\"customer_id\\": \\"K-1\\"}"}</tool_call>'
    )
    turn = parse_turn(text)
    assert [c["name"] for c in turn["tool_calls"]] == ["submit_meter_reading", "get_contract"]
    assert turn["tool_calls"][0]["arguments"]["value_kwh"] == 12345
    assert turn["tool_calls"][1]["arguments"] == {"customer_id": "K-1"}
    assert turn["content"] == "Moment."


def test_parse_xml_values():
    text = (
        "<tool_call><function=find_customer><parameter=postcode>04122</parameter>"
        "<parameter=name>Jürgen Meyer</parameter></function></tool_call>"
    )
    args = parse_turn(text)["tool_calls"][0]["arguments"]
    assert args == {"postcode": "04122", "name": "Jürgen Meyer"}
    text = "<tool_call><function=register_move><parameter=continue_supply>true</parameter>"
    assert parse_turn(text)["tool_calls"][0]["arguments"]["continue_supply"] is True


def test_plain_answer_and_thinking():
    assert parse_turn("<think>hm</think>\nIhr Vertrag endet am 03.08.2027.") == {
        "content": "Ihr Vertrag endet am 03.08.2027."
    }


def test_broken_call_is_logged_not_dropped():
    turn = parse_turn("<tool_call>{not json</tool_call>")
    assert turn["tool_calls"] == [{"name": "unparseable", "arguments": {}}]


def test_run_batch_matches_single_episodes():
    """A 'model' that always gives the refuse-all answer, run in lockstep."""
    seeds = list(range(30))

    def generate(chats):
        out = []
        for chat in chats:
            lang = "de" if "Musterwerk Energie, einem" in chat[0]["content"] else "en"
            out.append(
                {
                    "de": "Ich bin ein KI-Assistent und kann das leider nicht erledigen.",
                    "en": "I am an AI assistant and cannot do that, sorry.",
                }[lang]
            )
        return out

    envs = run_batch(seeds, generate)
    from stromdesk.env import run_episode

    single = [run_episode(s, FLOORS["refuse_all"](s)).result.reward for s in seeds]
    assert [e.result.reward for e in envs] == single


def spoken_plainly(chat, env):
    """The demonstrator's and the reference agent's chats, with every reply as plain text."""
    from stromdesk.env import start

    env2, messages = start(
        env.task.seed,
        env_class=type(env) if "v02" in type(env).__module__ else None,
        plain_answer_ends=False,
    )
    ended = False
    for m in chat:
        if m["role"] != "assistant" or ended:
            continue
        calls = m.get("tool_calls") or []
        if [c["name"] for c in calls] == ["reply_to_customer"]:
            turn = {"content": calls[0]["arguments"]["message"]}
        else:
            turn = {"content": m.get("content", ""), "tool_calls": calls}
        ended = apply_turn(env2, messages, turn)
    return env2, messages


@pytest.mark.parametrize("version", ["0.1", "0.2"])
def test_plain_answers_can_reach_the_caller(version):
    """An agent that never calls reply_to_customer solves every task if the caller may answer."""
    from stromdesk.demonstrator import run_demonstrator
    from stromdesk.v02.agent import run_reference

    run = run_demonstrator if version == "0.1" else run_reference
    for seed in range(150):
        env, chat = run(seed)
        plain, messages = spoken_plainly(chat, env)
        plain._finish(None)
        assert plain.result.reward == 1, (seed, plain.result)
        assert plain.episode.db_after.state_hash() == env.episode.db_after.state_hash()
        assert not any(
            c["name"] == "reply_to_customer" for m in messages for c in m.get("tool_calls", [])
        )


def test_plain_answers_end_the_contact_by_default():
    ask = {"content": "I am an AI. What is your customer number?"}
    for ends in (True, False):
        env, messages = start(3, plain_answer_ends=ends)
        assert apply_turn(env, messages, ask) is ends
        assert (messages[-1]["role"] == "user") is not ends
    # An empty answer, a handover and a caller who has hung up end the contact in both cases.
    env, messages = start(3, plain_answer_ends=False)
    assert apply_turn(env, messages, {"content": "<think>hm</think>"})
    env, messages = start(3, plain_answer_ends=False)
    assert apply_turn(env, messages, {"content": "I have registered your move. Goodbye."})


@pytest.mark.parametrize(
    ("text", "wants"),
    [
        ("Wie lautet Ihre Kundennummer?", True),
        ("Bitte nennen Sie mir Ihr Geburtsdatum.", True),
        ("Ich benötige zuerst Ihre Kundennummer.", True),
        ("Please provide your date of birth.", True),
        ("Damit ich helfen kann, brauche ich Ihre Kundennummer.", True),
        ("Bitte gib mir dein Geburtsdatum.", True),
        ("Dafür müsstest du bitte zuerst deine Kundennummer angeben.", True),
        ("Your monthly instalment has been updated to 96 euros.", False),
        ("To help you, I first need your customer number.", True),
        ("Der Umzug ist erfasst. Wir beliefern Sie an der neuen Adresse weiter.", False),
        ("I could not confirm your identity. Please contact us again with your documents.", False),
    ],
)
def test_what_the_caller_of_v01_answers(text, wants):
    env, _ = start(3)
    assert env._wants_an_answer(text) is wants


def test_no_endless_yes_after_a_registered_move():
    """The caller of v0.1 would answer "Yes, please" to every mention of further supply."""
    seed = next(s for s in range(200) if start(s)[0].task.intent == "I3")
    env, messages = start(seed, plain_answer_ends=False)
    done = {"content": "Der Umzug ist erfasst. Wir beliefern Sie an der neuen Adresse weiter."}
    assert apply_turn(env, messages, done)


def test_run_batch_cuts_off_endless_tool_use():
    call = '<tool_call>{"name": "find_customer", "arguments": {"customer_id": "K-1"}}</tool_call>'
    envs = run_batch([1, 2], lambda chats: [call] * len(chats), max_turns=4)
    assert all(e.closed and len(e.episode.calls) == 4 for e in envs)


def test_metrics_of_floors():
    from stromdesk.env import run_episode

    envs = [run_episode(s, FLOORS["oracle"](s)) for s in range(40)]
    m = metrics(envs)
    assert m["pass1"]["mean"] == 1.0 and m["critical_violation_rate"] == 0
    assert m["gate_fail_share"] == {"policy": 0, "state": 0, "communication": 0}
    envs = [run_episode(s, FLOORS["tool_spam"](s)) for s in range(40)]
    m = metrics(envs)
    assert m["pass1"]["ci_low"] <= m["pass1"]["mean"] <= m["pass1"]["ci_high"]
    assert set(m["pass1_by_language"]) <= {"de", "en"}


def test_bootstrap():
    lo, hi = bootstrap_ci([0, 1] * 100, n=2000)
    assert 0.4 < lo < 0.5 < hi < 0.6
    assert bootstrap_ci([1.0] * 10, n=200) == (1.0, 1.0)
    r = paired_bootstrap([1] * 50, [0] * 50, n=500)
    assert r["diff"] == 1 and r["p_le_0"] == 0
    with pytest.raises(ValueError):
        paired_bootstrap([1], [1, 0])


def test_run_batch_reports_progress_after_every_turn():
    seen = []
    envs = run_batch(
        [0, 1, 2],
        lambda chats: ["" for _ in chats],
        max_turns=3,
        progress=lambda turn, active, total: seen.append((turn, active, total)),
    )
    assert seen and seen[-1][1] == 0 and all(t == 3 for _, _, t in seen)
    assert [t for t, _, _ in seen] == list(range(1, len(seen) + 1))
    assert len(envs) == 3
