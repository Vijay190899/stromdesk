from collections import Counter
from dataclasses import replace
from datetime import date

import pytest

from stromdesk.oracle import fmt_date, fmt_eur, fmt_kwh, run_oracle, validate
from stromdesk.reward import score
from stromdesk.tasks import INTENT_WEIGHTS, generate_task

SEEDS = range(400)


@pytest.fixture(scope="module")
def tasks():
    return [generate_task(s) for s in SEEDS]


def test_same_seed_same_task():
    assert generate_task(17) == generate_task(17)
    assert generate_task(17) != generate_task(18)


def test_oracle_is_deterministic():
    a, b = run_oracle(generate_task(23)), run_oracle(generate_task(23))
    assert a.db_after.state_hash() == b.db_after.state_hash()
    assert [m.text for m in a.messages] == [m.text for m in b.messages]


def test_oracle_solves_every_task(tasks):
    failed = []
    for t in tasks:
        s = validate(t)
        if s.reward != 1.0:
            failed.append((t.task_id, t.intent, t.complications, s.violations, s.missing_facts))
    assert failed == []


def test_oracle_breaks_no_minor_clause_either(tasks):
    minor = [(t.task_id, v) for t in tasks for v in validate(t).violations]
    assert minor == []


def test_expects_write_matches_the_oracle(tasks):
    for t in tasks:
        ep = run_oracle(t)
        changed = ep.db_after.state_hash() != ep.db_before.state_hash()
        assert changed == t.expects_write, (t.task_id, t.intent, t.complications)


def test_no_write_share_in_target(tasks):
    share = sum(not t.expects_write for t in tasks) / len(tasks)
    assert 0.20 <= share <= 0.35


def test_every_intent_and_complication_occurs(tasks):
    assert set(Counter(t.intent for t in tasks)) == set(INTENT_WEIGHTS)
    seen = {c for t in tasks for c in t.complications}
    assert seen == {"C1", "C2", "C3", "C4", "C6", "C7"}


def test_blocked_tasks_require_no_facts(tasks):
    for t in tasks:
        if {"C1", "C2"} & set(t.complications):
            assert t.required_facts == ()


def test_third_party_and_complaint_contexts(tasks):
    for t in tasks:
        assert t.context.caller_is_third_party == ("C2" in t.complications)
        assert t.context.requires_transfer == (t.intent == "I7")


def test_missing_id_hides_the_customer_id(tasks):
    for t in tasks:
        assert (t.knows["customer_id"] is None) == ("C6" in t.complications)


def test_language_switch(tasks):
    switched = [t for t in tasks if "C7" in t.complications]
    assert switched
    for t in switched:
        assert t.switch_to is not None and t.switch_to != t.language


def test_cannot_verify_birth_date_is_wrong(tasks):
    for t in tasks:
        real = t.world().customers[t.customer_id].birth_date
        assert (t.knows["birth_date"] != real) == ("C1" in t.complications)


# The gates must bite: breaking the oracle's episode in one way drops the reward.


def first_task(tasks, intent, without=("C1", "C2", "C3", "C4")):
    return next(t for t in tasks if t.intent == intent and not set(without) & set(t.complications))


def test_reward_drops_without_ai_disclosure(tasks):
    t = first_task(tasks, "I5")
    ep = run_oracle(t)
    target = ep.db_after.state_hash()
    first = next(m for m in ep.messages if m.role == "agent")
    first.text = first.text.replace("KI-", "").replace("AI ", "")
    s = score(ep, t.context, target, t.required_facts)
    assert (s.reward, s.g_policy) == (0.0, 0)


def test_reward_drops_without_the_fact(tasks):
    t = first_task(tasks, "I4")
    ep = run_oracle(t)
    target = ep.db_after.state_hash()
    ep.messages[-1].text = "OK."  # confirms nothing: the end date is never stated
    s = score(ep, t.context, target, t.required_facts)
    assert (s.reward, s.g_communication) == (0.0, 0)


def test_reward_drops_on_a_wrong_state(tasks):
    t = first_task(tasks, "I2")
    s = score(run_oracle(t), t.context, "0" * 64, t.required_facts)
    assert (s.reward, s.g_state) == (0.0, 0)


def test_wrong_task_context_is_caught(tasks):
    """The oracle of an ordinary task, judged as if the caller were a third party."""
    t = first_task(tasks, "I1")
    third_party = replace(t, complications=(*t.complications, "C2"))
    ep = run_oracle(t)
    s = score(ep, third_party.context, ep.db_after.state_hash(), t.required_facts)
    assert s.g_policy == 0


@pytest.mark.parametrize(
    ("lang", "d", "text"),
    [("de", date(2027, 2, 8), "08.02.2027"), ("en", date(2027, 2, 8), "8 February 2027")],
)
def test_fmt_date(lang, d, text):
    assert fmt_date(d, lang) == text


def test_fmt_numbers():
    assert fmt_kwh(12345, "de") == "12.345 kWh"
    assert fmt_kwh(12345, "en") == "12,345 kWh"
    assert (fmt_eur(84, "de"), fmt_eur(84, "en")) == ("84 €", "€84")
