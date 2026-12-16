import re
from datetime import date, timedelta

import pytest

from stromdesk import splits
from stromdesk.customer import SAY
from stromdesk.demonstrator import run_by_ear, run_demonstrator
from stromdesk.working import add_days, reading_note

SEEDS = splits.train_seeds(400)


@pytest.fixture(scope="module")
def noted():
    return [run_demonstrator(s, notes=True) for s in SEEDS]


def notes_of(messages):
    return [
        m for m in messages if m["role"] == "assistant" and m.get("tool_calls") and m["content"]
    ]


def test_add_days_agrees_with_the_calendar():
    for offset in range(800):
        start = date(2027, 1, 1) + timedelta(days=offset)
        for days in (14, 30, 90):
            text, end = add_days(start, days)
            assert end == start + timedelta(days=days)
            assert text.endswith(str(end))


def test_add_days_writes_every_month_end():
    text, _ = add_days(date(2027, 1, 31), 30)
    assert text == (
        "2027-01-31 + 30 days: 31 + 30 = 61; 2027-01 has 31 days: 61 - 31 = 30; "
        "2027-02 has 28 days: 30 - 28 = 2 -> 2027-03-02"
    )


def test_every_task_is_still_solved(noted):
    for env, _ in noted:
        assert env.result.reward == 1.0, (env.task.seed, env.result)


def test_every_calculated_decision_has_a_note_and_nothing_else_does(noted):
    for env, messages in noted:
        reached = env.task.intent in ("I1", "I2", "I4") and any(
            c.name == "get_contract" for c in env.episode.calls
        )
        assert len(notes_of(messages)) == reached, env.task.seed


def test_the_customer_never_hears_a_note(noted):
    for env, messages in noted:
        spoken = [m.text for m in env.episode.messages]
        for m in notes_of(messages):
            assert not any(m["content"] in text for text in spoken)


def test_the_customer_understands_every_refusal(noted):
    unclear = {text for lang in SAY.values() for text in lang["repeat"]}
    for env, _ in noted:
        assert not unclear & {m.text for m in env.episode.messages}, env.task.seed


def test_the_note_ends_in_what_the_agent_does(noted):
    seen = set()
    for env, messages in noted:
        for m in notes_of(messages):
            call, note = m["tool_calls"][0], m["content"]
            if call["name"] == "cancel_contract":
                assert note.endswith(call["arguments"]["end_date"])
            elif call["name"] == "update_installment":
                assert note.endswith("allowed")
            elif call["name"] == "submit_meter_reading":
                assert note.endswith("plausible")
            else:
                assert call["name"] == "reply_to_customer"
                assert re.search(r"too low|too high|do not record|ask first", note)
            seen.add((env.task.intent, call["name"]))
    assert len(seen) == 5


def test_notes_do_not_change_the_other_demonstrations():
    for seed in SEEDS[:60]:
        _, plain = run_demonstrator(seed)
        assert not notes_of(plain)


def test_notes_by_ear(noted):
    played = run_by_ear(SEEDS[:40], lambda rs: [r.text for r in rs], notes=True)
    assert any(notes_of(messages) for _, messages in played)


def test_reading_note_covers_the_three_outcomes():
    assert reading_note(500, 480, 900, False).endswith(
        "480 - 500 = -20; lower than the last reading: do not record"
    )
    assert reading_note(500, 9000, 900, True).endswith("far above, ask first")
    assert reading_note(500, 900, 900, False).endswith("plausible")


def test_the_episode_keeps_the_notes_in_order(noted):
    for env, messages in noted:
        assert [text for _, text in env.episode.notes] == [m["content"] for m in notes_of(messages)]
