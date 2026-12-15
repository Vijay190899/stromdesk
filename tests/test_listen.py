"""The demonstrator on the voice track: reading transcripts, asking again (EXP-015)."""

from datetime import date

import pytest

from stromdesk import splits
from stromdesk.demonstrator import run_by_ear
from stromdesk.tasks import generate_task
from stromdesk.voice import listen

SEEDS = splits.train_seeds(200)


def clean(requests):
    """A line without errors: the agent gets what was said, in its spoken form."""
    return [r.text for r in requests]


def asked_again(messages):
    return sum(
        c["name"] == "reply_to_customer" for m in messages for c in m.get("tool_calls") or []
    )


@pytest.mark.parametrize(
    "text",
    [
        "Meine Kundennummer ist 8 7 9 6 7 4 9. Mein Geburtsdatum ist der 11 Oktober 1966.",
        "A8796749. I was born on June 25, 2001.",
        "Hello, customer IDK8796749. I'd like to change my monthly installment to 95 euros.",
        "Hey, 8796749. My date of birth is June 14, 1964.",
    ],
)
def test_customer_number_with_a_wrong_or_missing_letter(text):
    assert listen.customer_id(text) == "K-8796749"


def test_unreadable_details_are_none():
    assert listen.customer_id("Hey, 561-121. I was born on January 15, 1954.") is None
    assert listen.birth_date("It's K-8561121.") is None
    assert listen.birth_date("born on 5 May 1960 or 6 May 1960") is None
    assert listen.name_and_postcode("Ich heiße Anna Becker, Postleitzahl 791570.") is None
    assert listen.name_and_postcode("Good morning.") is None
    assert listen.meter_number("The meter number is 1MWE1801380.") is None


@pytest.mark.parametrize(
    "text",
    [
        "I was born on 3, June 1973.",
        "born on the third of june nineteen seventy three",
        "My date of birth is June 3, nineteen seventy-three.",
    ],
)
def test_birth_dates_as_the_recogniser_writes_them(text):
    assert listen.birth_date(text) == date(1973, 6, 3)


def test_years_after_2000_in_words():
    assert listen.birth_date("on twenty seventh january two thousand and three") == date(
        2003, 1, 27
    )
    assert listen.birth_date("on 8 March two thousand") == date(2000, 3, 8)
    assert listen.birth_date("on 8 March twenty oh one") == date(2001, 3, 8)


def test_name_postcode_and_meter():
    assert listen.name_and_postcode("Mein Name ist Paul Weber, PLZ24110.") == (
        "Paul Weber",
        "24110",
    )
    assert listen.name_and_postcode("I'm hannah smith post code two four one five one") == (
        "hannah smith",
        "24151",
    )
    assert listen.meter_number("The meter number is 1 M W E 1 8 0 1 3 8 0 2.") == "1MWE18013802"


@pytest.mark.parametrize(
    ("heard", "meant"),
    [
        ("Er steht bei 48.809 und 80 Kilowattstunden.", "48.889"),
        ("auf 9 und 80 Euro", "89"),
        ("Auszug am 27.08.2007 und 20", "27.08.2027"),
        ("durchgeben. Ein und 50.549 Kilowattstunden", "51.549"),
        ("durchgeben, ein und 60.602 und 80 kWh", "61.682"),
        ("geboren am 4 und 20.05.1947", "24.05.1947"),
        ("my meter reading. 45,005, 189 kilowatt hours", "45589"),
        ("my meter reading. 50,600, 182 kilowatt hours", "50682"),
        ("Moving out on 24 August 2020. 7, new address", "2027"),
        ("on 17 August 20, 27. It shows", "August 2027"),
    ],
)
def test_repair_of_split_numbers(heard, meant):
    assert meant in listen.repair(heard)


@pytest.mark.parametrize(
    "text",
    [
        "36.284 kWh, abgelesen an 29.01.2027.",
        "Schillerstraße 38, 30131 Hannover",
        "It shows 49,805 kilowatt hours, read on 30 May 2027. 7 people live here",
        "DE 74 6991 6022 8899 7307 43",
    ],
)
def test_repair_leaves_well_written_numbers_alone(text):
    assert listen.repair(text) == text


def test_clean_line_solves_every_task_from_the_transcript():
    for env, messages in run_by_ear(SEEDS, clean):
        assert env.result.reward == 1.0, (env.task.task_id, env.result)
        assert messages[1]["content"] == env.episode.messages[0].heard
        assert listen.misheard_request(env.task, messages[1]["content"]) == []


def _tasks(test):
    return [s for s in SEEDS if test(generate_task(s))]


def _plain(task):
    return task.intent != "I7" and not task.complications and task.language == "de"


def garble_first(pattern, replacement):
    """The first answer that contains `pattern` is misheard; the repeat is clear."""
    done = set()

    def line(requests):
        out = []
        for r in requests:
            task = r.seed // 100
            if pattern in r.text and r.seed % 100 and task not in done:
                done.add(task)
                out.append(r.text.replace(pattern, replacement))
            else:
                out.append(r.text)
        return out

    return line


def test_misheard_birth_date_is_asked_again():
    seeds = _tasks(_plain)[:15]
    once = run_by_ear(seeds, garble_first(".19", ".18"), retries=0)
    again = run_by_ear(seeds, garble_first(".19", ".18"), retries=1)
    lost = [env.result.reward for env, _ in once].count(0.0)
    assert lost > 0
    assert all(env.result.reward == 1.0 for env, _ in again)


def test_a_name_that_is_not_found_is_replaced_by_the_meter_number():
    seeds = _tasks(lambda t: t.complications == ("C6",) and t.intent != "I7")[:10]

    def line(requests):
        names = {r.seed: generate_task(r.seed // 100).knows["name"] for r in requests}
        return [r.text.replace(names[r.seed], "Wywalker") for r in requests]

    played = run_by_ear(seeds, line, retries=1)
    assert all(
        any("meter_number" in c.args for c in env.episode.calls if c.name == "verify_identity")
        for env, _ in played
    )


def test_details_confirmed_twice_are_not_asked_a_third_time():
    seeds = _tasks(lambda t: t.complications == ("C1",))[:5]
    for env, messages in run_by_ear(seeds, clean, retries=5):
        assert env.result.reward == 1.0
        assert asked_again(messages) == 2  # the first question and one repeat


def test_misheard_request_names_the_lost_values():
    task = generate_task(_tasks(lambda t: t.intent == "I5" and not t.complications)[0])
    iban, holder = task.wants["iban"], task.wants["holder"]
    assert listen.misheard_request(task, f"IBAN DI {iban[2:]}, Inhaber {holder}") == []
    assert listen.misheard_request(task, "Guten Tag") == ["iban", "holder"]
    move = generate_task(_tasks(lambda t: t.intent == "I3" and not t.complications)[0])
    assert listen.misheard_request(move, "Hallo") == ["move_out_date", "new_street", "new_city"]
    reading = generate_task(_tasks(lambda t: t.intent == "I1" and not t.complications)[0])
    assert listen.misheard_request(reading, "Hallo") == ["reading_date", "reading_kwh"]
