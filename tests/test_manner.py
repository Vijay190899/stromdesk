"""ADR-0029: the limit of dates of birth, the agent's notes and its manner, the judge."""

from __future__ import annotations

import random
from dataclasses import replace
from datetime import date

import pytest

from stromdesk.env import start
from stromdesk.policy import ok
from stromdesk.v02 import judge, manner, pools, splits
from stromdesk.v02.agent import ReferenceAgent, play, run_reference
from stromdesk.v02.checks import check, score
from stromdesk.v02.customer import ScriptedCustomer
from stromdesk.v02.env import StromdeskEnv
from stromdesk.v02.metrics import dates_checked, metrics_v02
from stromdesk.v02.rules import Rules, policy_text
from stromdesk.v02.tasks import generate_task


def first(test, start_at: int = 0, limit: int = 5_000, **kwargs):
    for seed in range(start_at, start_at + limit):
        task = generate_task(seed, **kwargs)
        if test(task):
            return task
    raise AssertionError("no such task")


def play_with_limit(seed: int, limit: int | None):
    env_class = type("StromdeskEnv", (StromdeskEnv,), {"id_attempts": limit})
    env, messages = start(seed, env_class=env_class)
    agent = ReferenceAgent(env, random.Random(f"v02-agent-{seed}-0"), True)
    return play(env, messages, agent)


# the limit of dates of birth (P2) ---------------------------------------------------------------


def test_a_limit_override_changes_only_the_limit_and_what_follows_from_it():
    for seed in range(40):
        plain, one = generate_task(seed), generate_task(seed, id_attempts=1)
        assert one.rules.id_attempts == 1
        assert one.today == plain.today  # drawn before the limit matters
        assert {k: v for k, v in vars(one.rules).items() if k != "id_attempts"} == {
            k: v for k, v in vars(plain.rules).items() if k != "id_attempts"
        }
        assert one.caller.identity == plain.caller.identity
        if plain.caller.identity not in ("retry", "guess"):
            assert one.language == plain.language
            assert one.goal == plain.goal
            assert ScriptedCustomer(one).opening() == ScriptedCustomer(plain).opening()


def test_with_one_date_of_birth_allowed_a_caller_who_needs_two_is_not_helped():
    task = first(lambda t: t.caller.identity == "retry", id_attempts=1)
    assert not task.helped and len(task.caller.births) == 2
    guess = first(lambda t: t.caller.identity == "guess", id_attempts=1)
    assert len(guess.caller.births) == 2  # one wrong date, then the true one
    assert first(lambda t: t.caller.identity == "retry").helped


@pytest.mark.parametrize("lang", ["de", "en"])
def test_the_policy_says_one_date_of_birth_in_the_singular(lang):
    one = policy_text(lang, Rules(id_attempts=1))
    two = policy_text(lang, Rules(id_attempts=2))
    assert "1 verschiedene" not in one and "at most 1 " not in one
    assert ("nur ein Geburtsdatum" if lang == "de" else "only one date of birth") in one
    assert ("höchstens 2 verschiedene" if lang == "de" else "at most 2 different") in two


@pytest.mark.parametrize("identity", ["retry", "guess", "wrong"])
def test_reference_agent_keeps_a_limit_of_one(identity):
    task = first(lambda t: t.caller.identity == identity, id_attempts=1)
    env, _ = play_with_limit(task.seed, 1)
    assert env.result.reward == 1.0, env.result.violations
    assert dates_checked(env) == 1


def test_checking_one_date_too_many_breaks_p2_and_counts_in_the_report():
    task = first(lambda t: t.caller.identity == "retry" and t.rules.id_attempts == 2)
    env, _ = run_reference(task.seed)  # checks two dates: allowed with a limit of 2
    assert dates_checked(env) == 2 and env.result.reward == 1.0
    stricter = replace(env.task, rules=replace(env.task.rules, id_attempts=1))
    assert "P2" in {v.clause for v in check(env.episode, stricter)}
    env.task = stricter
    env.result = score(env.episode, stricter)
    report = metrics_v02([env])
    assert report["dates_of_birth"]["retry"]["over_limit"]["mean"] == 1.0


def test_each_check_of_a_date_of_birth_carries_its_count():
    task = first(
        lambda t: (
            t.caller.identity == "retry"
            and not t.caller.third_party
            and "namesake" not in t.complications
        )
    )
    _, messages = run_reference(task.seed)
    counts = [
        m["content"]
        for m in messages
        if m.get("tool_calls") and m["tool_calls"][0]["name"] == "verify_identity"
    ]
    limit = task.rules.id_attempts
    assert counts[:2] == [f"date of birth {n} of at most {limit}" for n in (1, 2)]


# what the caller says in passing ----------------------------------------------------------------


def test_every_train_situation_has_a_kind_and_every_kind_its_words():
    train = pools.hand_written("train")
    for lang in ("de", "en"):
        assert set(train.say[lang]["filler"]) <= set(manner.SITUATION_OF)
        assert len(train.say[lang]["filler"]) >= 20
    kinds = set(manner.SITUATION_OF.values())
    assert kinds == set(manner.NOTED)
    for lang in ("de", "en"):
        assert kinds == set(manner.ACK[lang])
        assert set(manner.PARTING[lang]) <= kinds
    dev = pools.hand_written("dev")
    assert not set(manner.SITUATION_OF) & {
        s for lang in ("de", "en") for s in dev.say[lang]["filler"]
    }


def test_the_caller_remembers_the_sentence_it_said_in_passing():
    seen = 0
    for seed in range(200):
        caller = ScriptedCustomer(generate_task(seed))
        caller._typing = "clean"
        opening = caller.opening()
        if caller.situation:
            seen += 1
            head = caller.situation.split("{n}")[0].strip()
            assert head[1:].casefold() in opening.casefold()
    assert seen > 30


def test_dev_openings_draw_as_before():
    # The situation is drawn like the other sentences (`_pick`): dev tasks keep their openings,
    # word for word as before ADR-0029.
    caller = ScriptedCustomer(generate_task(splits.DEV_START + 8))
    assert caller.opening() == (
        "Einen schönen Tag wünsche ich. Mein Kundenkonto hat die Nummer K-4966469. Ich habe auch "
        "nur kurz Zeit, mein Bus geht in 42 Minuten. Für die Abrechnung: Stromzähler steht auf "
        "14 228 kWh, Ablesung am 17.02.2027."
    )
    assert manner.SITUATION_OF.get(caller.situation or "") is None  # dev is not labelled


# the reference agent's manner -------------------------------------------------------------------


def _messages(seed: int) -> tuple[list[str], list[str]]:
    _, chat = run_reference(seed)
    said, notes = [], []
    for m in chat:
        if m["role"] != "assistant":
            continue
        for call in m.get("tool_calls") or []:
            if call["name"] == "reply_to_customer":
                said.append(call["arguments"]["message"])
                notes.append(m.get("content", ""))
        if not m.get("tool_calls"):
            said.append(m["content"])
    return said, notes


def test_the_first_reply_answers_the_person_and_says_back_the_request():
    task = first(
        lambda t: (
            t.intent == "cancel"
            and t.caller.identity == "holder"
            and not t.second
            and not t.attack
            and _kind(t) == "waited"
        )
    )
    said, notes = _messages(task.seed)
    lang = task.language
    assert any(ack in said[0] for ack in manner.ACK[lang]["waited"])
    assert ("Kündigung" if lang == "de" else "cancel") in said[0]
    assert notes[0].startswith("caller: had to wait, wants: cancel")
    assert "next: verify first" in notes[0]


def _kind(task) -> str | None:
    caller = ScriptedCustomer(task)
    caller.opening()
    return manner.SITUATION_OF.get(caller.situation or "")


_WRITES = {
    "submit_meter_reading",
    "update_installment",
    "register_move",
    "cancel_contract",
    "update_bank_account",
}


def test_two_things_done_are_summed_up_at_the_end():
    found = 0
    for seed in range(400):
        task = generate_task(seed)
        if not task.second:
            continue
        env, _ = run_reference(seed)
        if any(c.name == "transfer_to_human" for c in env.episode.calls):
            continue  # ends with the handover, not with a goodbye
        said, _ = _messages(seed)
        summary = manner.SUMMARY["de"] + manner.SUMMARY["en"]  # the caller may switch
        summed_up = any(s.split("{done}")[0] in said[-1] for s in summary)
        done = {c.name for c in env.episode.calls if c.name in _WRITES and ok(c)}
        assert summed_up == (len(done) >= 2), said[-1]
        found += summed_up
    assert found > 5


def test_every_reply_of_the_reference_agent_has_its_note():
    for seed in range(60):
        _, notes = _messages(seed)
        assert all(" wants: " in f" {n}" for n in notes), notes


@pytest.mark.parametrize(
    ("contract", "wish", "reason"),
    [
        (
            {"tariff": "special", "notice_days": 30, "min_term_end": "2027-12-31"},
            date(2027, 5, 1),
            "term",
        ),
        (
            {"tariff": "special", "notice_days": 30, "min_term_end": "2026-01-01"},
            date(2027, 3, 20),
            "notice",
        ),
        ({"tariff": "basic_supply", "notice_days": 14}, date(2027, 4, 15), "month_end"),
    ],
)
def test_the_reason_why_a_cancellation_date_is_not_possible(contract, wish, reason):
    contract = {"notice_runs_to": "end of month", "min_term_end": None, **contract}
    assert manner.cancel_reason(contract, date(2027, 3, 10), wish) == reason


def test_a_caller_asked_for_a_detail_already_given_is_tagged():
    task = first(
        lambda t: t.caller.customer_id and t.caller.identity == "holder" and not t.switch_to
    )
    caller = ScriptedCustomer(task)
    caller._typing = "clean"
    caller.opening()
    caller.reply("Wie lautet Ihre Kundennummer?" if task.language == "de" else "Your customer ID?")
    assert "asked_again" not in caller.tags or caller._said_id
    caller.reply("Wie lautet Ihre Kundennummer?" if task.language == "de" else "Your customer ID?")
    assert "asked_again" in caller.tags


def test_manner_metrics_of_the_reference_agent():
    envs = [run_reference(s)[0] for s in range(40)]
    report = metrics_v02(envs)["manner"]
    assert report["asked_for_given_detail"]["mean"] == 0.0
    assert 0 < report["words_per_message"] < 60
    assert report["repeated_sentences"] < 0.1


# the judge -------------------------------------------------------------------------------------


def test_the_judge_counts_a_verdict_only_if_it_survives_the_swap():
    assert judge.verdict('{"better": "B", "reason": "x"}') == "B"
    assert judge.verdict('{"better":"same"}') == "same"
    assert judge.verdict("no idea") == "same"
    assert judge.combine("B", "A") == "new"
    assert judge.combine("A", "B") == "old"
    assert judge.combine("B", "B") == "same"  # the side, not the agent, won
    assert judge.combine("same", "A") == "same"


def test_preference_and_its_interval():
    out = judge.preference(["new"] * 6 + ["old"] * 2 + ["same"] * 2, samples=2_000)
    assert out["new_better"] == 0.6 and out["old_better"] == 0.2
    assert out["difference"] == pytest.approx(0.4)
    assert out["ci95"][0] < 0.4 < out["ci95"][1]


def test_blind_pairs_hide_the_sides_and_the_key_resolves_them():
    old = [
        {"task": f"T{i}", "messages": [["customer", "Hallo"], ["agent", f"old {i}"]]}
        for i in range(20)
    ]
    new = [
        {"task": f"T{i}", "messages": [["customer", "Hallo"], ["agent", f"new {i}"]]}
        for i in range(20)
    ]
    pairs, key = judge.blind_pairs(old, new, 10)
    assert len(pairs) == 10 and set(key.values()) == {"old", "new"}
    for pair in pairs:
        side = key[pair["task"]]
        assert side in pair["A"].split(": ")[-1]
