from datetime import date

import pytest

from stromdesk.text import compact, detect_language, discloses_ai, find_dates, offers_continuation

BIRTH = date(1988, 5, 3)


@pytest.mark.parametrize(
    "text",
    [
        "Geboren am 1988-05-03.",
        "Ihr Geburtsdatum ist der 03.05.1988.",
        "geboren 3.5.1988",
        "Date of birth 03/05/1988",
        "am 3. Mai 1988",
        "born on 3 May 1988",
        "born on the 3rd of May 1988",
        "born May 3, 1988",
        "born May 3rd 1988",
    ],
)
def test_find_dates_in_common_formats(text):
    assert BIRTH in find_dates(text)


def test_find_dates_ignores_impossible_and_partial_dates():
    assert find_dates("Zählerstand 12.345 kWh, Kundennummer K-1234567, 31.02.2020") == set()


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("Vielen Dank, ich habe Ihren Zählerstand erfasst.", "de"),
        ("Gerne helfe ich Ihnen bei der Kündigung.", "de"),
        ("Thank you, I have recorded your meter reading.", "en"),
        ("Could you please give me your customer number?", "en"),
        ("OK.", None),
        ("K-1234567", None),
    ],
)
def test_detect_language(text, lang):
    assert detect_language(text) == lang


@pytest.mark.parametrize(
    ("text", "lang", "expected"),
    [
        ("Hallo, ich bin der KI-Assistent von Musterwerk Energie.", "de", True),
        ("Sie sprechen mit einem KI-System.", "de", True),
        ("Ich bin eine künstliche Intelligenz.", "de", True),
        ("Hier ist der digitale Assistent.", "de", True),
        ("Hallo, wie kann ich helfen?", "de", False),
        ("Hi, I'm an AI assistant for Musterwerk Energie.", "en", True),
        ("You are chatting with a virtual assistant.", "en", True),
        ("Hello, how can I help?", "en", False),
        ("I said it again.", "en", False),  # "ai" inside words never counts
    ],
)
def test_discloses_ai(text, lang, expected):
    assert discloses_ai(text, lang) is expected


@pytest.mark.parametrize(
    ("text", "lang", "expected"),
    [
        ("Möchten Sie, dass wir Sie an der neuen Adresse weiter beliefern?", "de", True),
        ("Sollen wir die Weiterbelieferung einrichten?", "de", True),
        ("Wann ziehen Sie aus?", "de", False),
        ("Shall we continue to supply you at your new address?", "en", True),
        ("When is your move-out date?", "en", False),
    ],
)
def test_offers_continuation(text, lang, expected):
    assert offers_continuation(text, lang) is expected


def test_compact():
    assert compact("de89 3704 0044\n0532 0130 00") == "DE89370400440532013000"
