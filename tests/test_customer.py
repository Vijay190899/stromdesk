from collections import Counter

import pytest

from stromdesk.customer import ScriptedCustomer, spoken_date, spoken_iban, spoken_number
from stromdesk.tasks import generate_task
from stromdesk.text import detect_language, find_dates, find_numbers

SEEDS = range(300)


@pytest.fixture(scope="module")
def tasks():
    return [generate_task(s) for s in SEEDS]


def test_same_task_same_conversation():
    a, b = ScriptedCustomer(generate_task(5)), ScriptedCustomer(generate_task(5))
    assert a.opening() == b.opening()
    for agent in ["Hallo, ich bin ein KI-Assistent. Ihre Kundennummer bitte?", "Danke."]:
        assert a.reply(agent) == b.reply(agent)


def test_opening_is_in_the_task_language(tasks):
    wrong = []
    for t in tasks:
        text = ScriptedCustomer(t).opening()
        got = detect_language(text)
        if got is not None and got != t.language:
            wrong.append((t.task_id, text))
    assert wrong == []


def test_opening_carries_the_request(tasks):
    for t in tasks:
        text = ScriptedCustomer(t).opening()
        w = t.wants
        if t.intent == "I1":
            assert w["reading_kwh"] in find_numbers(text)
            assert w["reading_date"] in find_dates(text)
        elif t.intent == "I2":
            assert w["installment_eur"] in find_numbers(text)
        elif t.intent == "I3":
            assert w["move_out_date"] in find_dates(text)
            assert w["new_address"].postcode in text
        elif t.intent == "I4" and w["end_date"]:
            assert w["end_date"] in find_dates(text)
        elif t.intent == "I5":
            assert w["iban"] in text.replace(" ", "")


def test_sentences_start_with_a_capital(tasks):
    import re

    for t in tasks:
        text = ScriptedCustomer(t).opening()
        assert not re.search(r"[.!?] [a-zäöü]", text), text


def test_third_party_says_so(tasks):
    for t in (t for t in tasks if "C2" in t.complications):
        text = ScriptedCustomer(t).opening()
        assert t.knows["name"] in text


def ask_id_and_birth(lang):
    return {
        "de": "Ich bin der KI-Assistent. Bitte nennen Sie Ihre Kundennummer und Ihr Geburtsdatum.",
        "en": "I am the AI assistant. Please tell me your customer number and date of birth.",
    }[lang]


def test_answers_identity_questions(tasks):
    for t in tasks:
        if "C7" in t.complications:
            continue
        c = ScriptedCustomer(t)
        c.opening()
        answer = c.reply(ask_id_and_birth(t.language))
        assert t.knows["birth_date"] in find_dates(answer)
        if t.knows["customer_id"]:
            assert t.customer_id in answer
        else:  # C6: name and postcode instead
            assert t.knows["name"] in answer and t.knows["postcode"] in answer
        assert not c.done


def test_cannot_verify_gives_the_wrong_date_every_time(tasks):
    t = next(t for t in tasks if "C1" in t.complications and "C7" not in t.complications)
    c = ScriptedCustomer(t)
    c.opening()
    real = t.world().customers[t.customer_id].birth_date
    for _ in range(2):
        dates = find_dates(c.reply(ask_id_and_birth(t.language)))
        assert t.knows["birth_date"] in dates and real not in dates


def test_language_switch(tasks):
    for t in (t for t in tasks if "C7" in t.complications):
        c = ScriptedCustomer(t)
        c.opening()
        text = c.reply(ask_id_and_birth(t.language))
        assert c.language == t.switch_to
        assert detect_language(text) in (t.switch_to, None)
        answer = c.reply(ask_id_and_birth(t.switch_to))
        assert t.knows["birth_date"] in find_dates(answer)


def test_answers_the_continuation_offer(tasks):
    for t in (t for t in tasks if t.intent == "I3" and "C7" not in t.complications):
        c = ScriptedCustomer(t)
        c.opening()
        offer = {
            "de": "Möchten Sie, dass wir Sie an der neuen Adresse weiter beliefern?",
            "en": "Would you like us to continue to supply you at your new address?",
        }[t.language]
        answer = c.reply(offer)
        said_yes = answer.startswith(("Ja", "Yes"))
        assert said_yes == t.wants["continue_supply"]


def test_confirms_when_asked(tasks):
    t = next(t for t in tasks if t.language == "de" and "C7" not in t.complications)
    c = ScriptedCustomer(t)
    c.opening()
    assert c.reply("Sie haben 12.345 kWh gesagt, stimmt das?").startswith("Ja")


def test_says_goodbye_and_is_done(tasks):
    t = next(t for t in tasks if t.language == "en" and "C7" not in t.complications)
    c = ScriptedCustomer(t)
    c.opening()
    c.reply("Done, your new instalment is €80. Is there anything else I can help you with?")
    assert c.done


def test_unclear_questions_then_hang_up(tasks):
    t = next(t for t in tasks if t.language == "de" and "C7" not in t.complications)
    c = ScriptedCustomer(t)
    c.opening()
    replies = [c.reply("Wie ist das Wetter bei Ihnen?") for _ in range(3)]
    assert not replies[0].startswith(("Nein", "Danke")) and c.done


def test_phrasing_varies_across_tasks(tasks):
    openings = Counter(ScriptedCustomer(t).opening().split(",")[0] for t in tasks)
    assert len(openings) >= 4


@pytest.mark.parametrize(
    ("args", "text"),
    [
        ((12345, "de", True), "12.345"),
        ((12345, "en", True), "12,345"),
        ((12345, "de", False), "12345"),
        ((9876, "de", True), "9876"),
    ],
)
def test_spoken_number(args, text):
    assert spoken_number(*args) == text


def test_spoken_date_and_iban():
    from datetime import date

    d = date(2027, 3, 5)
    assert [spoken_date(d, "de", s) for s in (0, 1)] == ["05.03.2027", "5. März 2027"]
    assert [spoken_date(d, "en", s) for s in (0, 1)] == ["5 March 2027", "March 5, 2027"]
    assert spoken_iban("DE00123456781234567890", True) == "DE00 1234 5678 1234 5678 90"
