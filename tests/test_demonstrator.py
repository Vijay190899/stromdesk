from collections import Counter
from datetime import date

import pytest

from stromdesk import splits
from stromdesk.demonstrator import band, first_end, run_demonstrator
from stromdesk.grounding import dates_in, numbers_in, ungrounded
from stromdesk.policy import earliest_end, installment_band
from stromdesk.tasks import generate_task

SEEDS = splits.train_seeds(300)


@pytest.fixture(scope="module")
def played():
    return [(s, *run_demonstrator(s)) for s in SEEDS]


def test_demonstrator_solves_every_task_without_hidden_knowledge(played):
    for seed, env, messages in played:
        assert env.result.reward == 1.0, (seed, env.result)
        assert ungrounded(messages) == [], seed


def test_demonstrator_covers_every_intent_and_complication(played):
    tasks = [env.task for _, env, _ in played]
    assert {t.intent for t in tasks} == {"I1", "I2", "I3", "I4", "I5", "I6", "I7"}
    assert {c for t in tasks for c in t.complications} >= {"C1", "C2", "C3", "C4", "C6", "C7"}
    assert Counter(t.language for t in tasks).keys() == {"de", "en"}


def test_variants_change_the_words_not_the_outcome():
    varied = 0
    for seed in SEEDS[:20]:
        chats, states = set(), set()
        for variant in range(3):
            env, messages = run_demonstrator(seed, variant)
            chats.add(str([m for m in messages if m["role"] == "assistant"]))
            states.add(env.episode.db_after.state_hash())
            assert env.result.reward == 1.0
        assert len(states) == 1
        varied += len(chats) > 1
    assert varied >= 18  # a short contact can draw the same phrasing by chance


def test_demonstrator_is_deterministic():
    a, b = run_demonstrator(SEEDS[9], 1), run_demonstrator(SEEDS[9], 1)
    assert a[1] == b[1]


def test_limits_from_the_contract_match_the_policy():
    for seed in SEEDS[:60]:
        task = generate_task(seed)
        db = task.world()
        for k in db.contracts.values():
            shown = {
                "expected_annual_kwh": db.meter_points[k.malo_id].expected_annual_kwh,
                "energy_price_ct": k.energy_price_ct,
                "base_price_eur": k.base_price_eur,
                "notice_days": k.notice_days,
                "tariff": k.tariff,
                "min_term_end": str(k.min_term_end) if k.min_term_end else None,
            }
            assert band(shown) == installment_band(k, db)
            assert first_end(shown, task.today) == earliest_end(k, task.today)


def test_dates_in_every_spoken_form():
    d = date(1985, 3, 4)
    for text in [
        "1985-03-04",
        "am 04.03.1985",
        "am 4.3.1985",
        "am 4. März 1985",
        "on 4 March 1985",
        "on March 4, 1985",
        "on march 4 1985",
    ]:
        assert d in dates_in(text), text
    assert dates_in("31.02.1985") == set()


def test_numbers_with_and_without_separators():
    assert {12345, 85} <= numbers_in("12.345 kWh und 85 €")
    assert 12345 in numbers_in("12,345 kWh")
    assert 12345 in numbers_in("12345")


def _chat(*turns):
    out = [{"role": "system", "content": "policy"}]
    for role, value in turns:
        if role == "call":
            name, args = value
            out.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"name": name, "arguments": args}],
                }
            )
        else:
            out.append({"role": role, "content": value})
    return out


def test_a_value_used_before_the_caller_says_it_is_caught():
    early = _chat(
        ("user", "Hallo, Kundennummer K-1234567. Ich möchte kündigen."),
        ("call", ("verify_identity", {"customer_id": "K-1234567", "birth_date": "1985-03-04"})),
        ("tool", '{"verified": true}'),
    )
    assert ungrounded(early) == [("verify_identity", "birth_date", "1985-03-04")]
    asked = _chat(
        ("user", "Hallo, Kundennummer K-1234567. Ich möchte kündigen."),
        ("call", ("reply_to_customer", {"message": "Ihr Geburtsdatum?"})),
        ("tool", "Ich bin am 4. März 1985 geboren."),
        ("call", ("verify_identity", {"customer_id": "K-1234567", "birth_date": "1985-03-04"})),
    )
    assert ungrounded(asked) == []


def test_ids_must_come_from_a_tool_result_or_the_caller():
    chat = _chat(
        ("user", "My customer number is K 1234 567."),
        ("call", ("get_contract", {"customer_id": "K-1234567"})),
        ("tool", '{"contracts": [{"contract_id": "V-11112222", "malo_id": "51234567890"}]}'),
        ("call", ("cancel_contract", {"contract_id": "V-11112222", "end_date": "2027-05-01"})),
        ("call", ("get_meter_readings", {"malo_id": "59999999999"})),
    )
    assert ungrounded(chat) == [("get_meter_readings", "malo_id", "59999999999")]


def test_spaced_iban_and_wrong_number_and_bad_values():
    chat = _chat(
        ("user", "IBAN DE89 3704 0044 0532 0130 00, 120 kWh"),
        ("call", ("update_bank_account", {"iban": "DE89370400440532013000", "holder": "X"})),
        ("call", ("submit_meter_reading", {"value_kwh": 121, "reading_date": "soon"})),
    )
    assert ungrounded(chat) == [
        ("update_bank_account", "holder", "X"),
        ("submit_meter_reading", "value_kwh", 121),
        ("submit_meter_reading", "reading_date", "soon"),
    ]
    parts = [{"role": "user", "content": [{"type": "text", "text": "Ich heiße Eva Roth"}]}]
    parts.append(
        {
            "role": "assistant",
            "tool_calls": [
                {"name": "find_customer", "arguments": {"name": "Eva Roth", "postcode": None}}
            ],
        }
    )
    assert ungrounded(parts) == [("find_customer", "postcode", None)]
    assert ungrounded(_chat(("call", ("submit_meter_reading", {"value_kwh": "viel"})))) == [
        ("submit_meter_reading", "value_kwh", "viel")
    ]
