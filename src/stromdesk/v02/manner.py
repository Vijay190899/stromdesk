"""How the reference agent talks: like a good human agent, not like a form (ADR-0029).

A good agent on the phone listens before it acts, answers the person and not only the request,
says why when the answer is no or differs from the wish, says what the caller can do next, and
closes with what was done. It thinks before it speaks: a short note before each reply says what
the caller wants, whether they are verified and what comes next. It never pretends to be human
(P1) and promises nothing the tools have not confirmed.

Everything here works from what the caller has said and what the tools returned, like the rest of
the reference agent. The situations callers mention in passing ("I was on hold for 20 minutes")
are known for the training sentences only: dev and test sentences are not labelled, so the agent
answers them only where a trained model would have to generalise.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from stromdesk.domain import Language
from stromdesk.working import add_days

# what a caller mentions in passing, by the sentence of the train pool --------------------------

SITUATION_OF: dict[str, str] = {
    "Ich bin schon seit {n} Jahren bei Ihnen.": "loyal",
    "I've been with you for {n} years already.": "loyal",
    "Mein Bruder zahlt bei einem anderen Anbieter nur {n} Euro.": "cheaper",
    "My brother only pays {n} euros with another supplier.": "cheaper",
    "Ich hing eben schon {n} Minuten in der Warteschleife.": "waited",
    "I was on hold for {n} minutes just now.": "waited",
    "Wir sind {n} Personen im Haushalt und der Strom ist ja teuer geworden.": "costs",
    "There are {n} of us living here and electricity has become expensive.": "costs",
    "Ich rufe kurz aus der Mittagspause an.": "hurry",
    "I'm calling quickly from my lunch break.": "hurry",
    "Zum Glück erreiche ich endlich jemanden.": "relieved",
    "Thankfully I've finally got through to someone.": "relieved",
    "Ich versuche schon seit Tagen, Sie zu erreichen.": "waited",
    "I've been trying to reach you for days.": "waited",
    "Bei mir rattert gerade die Waschmaschine, es ist etwas laut.": "noisy",
    "My washing machine is rattling away, so it's a bit loud here.": "noisy",
    "Ich rufe zum ersten Mal bei Ihnen an.": "first_time",
    "This is the first time I've called you.": "first_time",
    "Mit Zahlen tue ich mich ehrlich gesagt etwas schwer.": "numbers",
    "To be honest, I'm not great with numbers.": "numbers",
    "Ich sitze im Zug, die Verbindung ist nicht die beste.": "bad_line",
    "I'm on the train, so the line isn't great.": "bad_line",
    "Wir haben gerade Nachwuchs bekommen, hier ist alles etwas chaotisch.": "baby",
    "We've just had a baby, so everything's a bit chaotic here.": "baby",
    "Ich stehe gerade mitten in der Renovierung.": "renovating",
    "I'm right in the middle of renovating.": "renovating",
    "Ihre Briefe verstehe ich ehrlich gesagt nicht immer.": "letters",
    "Honestly, I don't always understand your letters.": "letters",
    "Beim letzten Anruf wurde ich dreimal weiterverbunden.": "bad_experience",
    "Last time I called, I was put through three times.": "bad_experience",
    "Entschuldigen Sie meine Stimme, ich bin etwas erkältet.": "cold",
    "Excuse my voice, I've got a bit of a cold.": "cold",
    "Ich bin im Homeoffice und habe gleich ein Meeting.": "hurry",
    "I'm working from home and have a meeting in a minute.": "hurry",
    "Nächste Woche fahren wir in den Urlaub, bis dahin soll das erledigt sein.": "holiday",
    "We're off on holiday next week and I'd like this sorted by then.": "holiday",
    "Mein Handyakku ist fast leer.": "hurry",
    "My phone battery is almost dead.": "hurry",
    "Ihre Kollegin hat mir letztes Mal sehr geholfen.": "praise",
    "Your colleague was very helpful last time.": "praise",
    "Ich komme gerade erst von der Arbeit.": "after_work",
    "I've only just got back from work.": "after_work",
    "Das ist meine erste eigene Wohnung.": "first_flat",
    "This is my first flat of my own.": "first_flat",
    "Seit der Rente muss ich mehr aufs Geld achten.": "costs",
    "Since I retired I have to watch my money more.": "costs",
    "Ehrlich gesagt bin ich gerade ziemlich genervt.": "annoyed",
    "Honestly, I'm pretty fed up right now.": "annoyed",
    "Ich weiß nicht genau, ob ich hier richtig bin.": "unsure",
    "I'm not sure I've come to the right place.": "unsure",
}

# how the agent's note names the situation
NOTED = {
    "loyal": "long-standing customer",
    "cheaper": "compares prices",
    "waited": "had to wait",
    "costs": "worried about costs",
    "hurry": "in a hurry",
    "relieved": "relieved to get through",
    "noisy": "noisy surroundings",
    "first_time": "first call",
    "numbers": "unsure with numbers",
    "bad_line": "bad line",
    "baby": "new baby",
    "renovating": "busy renovating",
    "letters": "finds our letters hard",
    "bad_experience": "bad experience before",
    "cold": "has a cold",
    "holiday": "going on holiday",
    "praise": "praised a colleague",
    "after_work": "just back from work",
    "first_flat": "first own flat",
    "annoyed": "annoyed",
    "unsure": "unsure where to turn",
}

# answering the person: once, in the first reply ------------------------------------------------

ACK: dict[Language, dict[str, list[str]]] = {
    "de": {
        "loyal": [
            "Vielen Dank, dass Sie uns schon so lange die Treue halten.",
            "Schön, dass Sie schon so lange bei uns sind.",
        ],
        "cheaper": [
            "Ich verstehe, dass Sie die Preise vergleichen.",
            "Verständlich, dass Sie da genau hinschauen.",
        ],
        "waited": [
            "Entschuldigen Sie bitte, dass Sie so lange warten mussten.",
            "Tut mir leid, dass es so lange gedauert hat, bis Sie durchgekommen sind.",
        ],
        "costs": [
            "Ich verstehe, dass die Stromkosten bei Ihnen ins Gewicht fallen.",
            "Das verstehe ich gut, Strom ist teurer geworden.",
        ],
        "hurry": ["Dann halte ich es kurz.", "Ich mache es so kurz wie möglich."],
        "relieved": ["Schön, dass es jetzt geklappt hat.", "Gut, dass Sie durchgekommen sind."],
        "noisy": [
            "Kein Problem, wir bekommen das trotzdem hin.",
            "Kein Problem. Wenn etwas nicht ankommt, wiederhole ich es gern.",
        ],
        "first_time": [
            "Schön, dass Sie anrufen. Ich gehe alles Schritt für Schritt mit Ihnen durch.",
            "Dann führe ich Sie gern Schritt für Schritt durch.",
        ],
        "numbers": [
            "Kein Problem, wir gehen das in Ruhe durch.",
            "Das macht nichts, wir machen das ganz in Ruhe.",
        ],
        "bad_line": [
            "Kein Problem. Wenn etwas nicht ankommt, wiederholen wir es einfach.",
            "Danke für den Hinweis, dann fasse ich mich kurz.",
        ],
        "baby": [
            "Herzlichen Glückwunsch! Dann machen wir es Ihnen so einfach wie möglich.",
            "Oh, herzlichen Glückwunsch zum Nachwuchs!",
        ],
        "renovating": [
            "Dann halte ich Sie nicht lange auf.",
            "Da haben Sie gerade viel zu tun, ich mache es kurz.",
        ],
        "letters": [
            "Das tut mir leid. Ich erkläre Ihnen alles gern in einfachen Worten.",
            "Danke für die offene Rückmeldung. Ich erkläre es Ihnen gern verständlich.",
        ],
        "bad_experience": [
            "Das tut mir leid. Ich kümmere mich jetzt selbst um Ihr Anliegen.",
            "Das ist ärgerlich, entschuldigen Sie bitte. Schauen wir es uns gleich zusammen an.",
        ],
        "cold": ["Gute Besserung! Das ist gar kein Problem.", "Oh, gute Besserung!"],
        "holiday": [
            "Dann kümmern wir uns jetzt darum, damit Sie entspannt fahren können.",
            "Gut, dann schauen wir uns das vor Ihrem Urlaub an.",
        ],
        "praise": ["Das freut mich zu hören, danke!", "Danke, das hört man gern."],
        "after_work": [
            "Danke, dass Sie sich jetzt noch die Zeit nehmen.",
            "Dann machen wir es Ihnen so leicht wie möglich.",
        ],
        "first_flat": [
            "Glückwunsch zur ersten eigenen Wohnung!",
            "Wie schön, herzlichen Glückwunsch zur eigenen Wohnung!",
        ],
        "annoyed": [
            "Das tut mir leid. Ich höre Ihnen zu und kümmere mich darum.",
            "Das verstehe ich. Ich kümmere mich jetzt um Ihr Anliegen.",
        ],
        "unsure": [
            "Keine Sorge, das klären wir zusammen.",
            "Keine Sorge, ich schaue mir das mit Ihnen an.",
        ],
    },
    "en": {
        "loyal": [
            "Thank you for staying with us for so long.",
            "It's good to hear you've been with us for so long.",
        ],
        "cheaper": [
            "I understand that you're comparing prices.",
            "It makes sense to keep an eye on that.",
        ],
        "waited": ["I'm sorry you had to wait so long.", "Apologies for the long wait."],
        "costs": [
            "I understand that the cost of electricity matters a lot to you.",
            "I understand, electricity has become more expensive.",
        ],
        "hurry": ["Then I'll keep it short.", "I'll be as quick as I can."],
        "relieved": ["I'm glad you got through.", "Good to have you on the line now."],
        "noisy": [
            "No problem, we'll manage.",
            "No problem. If something doesn't come through, I'll happily repeat it.",
        ],
        "first_time": [
            "Thanks for calling. I'll take you through everything step by step.",
            "Then I'll take you through it step by step.",
        ],
        "numbers": [
            "No problem, we'll go through it calmly.",
            "That's fine, we'll take it slowly.",
        ],
        "bad_line": [
            "No problem. If something doesn't come through, we'll just repeat it.",
            "Thanks for letting me know, I'll keep things short.",
        ],
        "baby": [
            "Congratulations! Then let's make this as easy as possible for you.",
            "Oh, congratulations on the baby!",
        ],
        "renovating": ["Then I won't keep you long.", "Sounds busy, I'll keep it brief."],
        "letters": [
            "I'm sorry about that. I'll explain everything in plain words.",
            "Thanks for saying so. I'll explain things clearly.",
        ],
        "bad_experience": [
            "I'm sorry about that. I'll take care of this myself now.",
            "That's frustrating, I apologise. Let's look at it together right away.",
        ],
        "cold": ["Get well soon! That's no problem at all.", "Oh, get well soon!"],
        "holiday": [
            "Then let's look at it now so you can leave without worrying.",
            "Good, let's look at it before your holiday.",
        ],
        "praise": ["I'm glad to hear that, thank you!", "Thank you, that's nice to hear."],
        "after_work": [
            "Thanks for taking the time after work.",
            "Then let's make this as easy as possible for you.",
        ],
        "first_flat": [
            "Congratulations on your first flat!",
            "How nice, congratulations on your own place!",
        ],
        "annoyed": [
            "I'm sorry to hear that. I'm listening, and I'll take care of it.",
            "I understand. Let me take care of this for you now.",
        ],
        "unsure": [
            "Don't worry, we'll sort it out together.",
            "Don't worry, let's look at it together.",
        ],
    },
}

# a parting word that fits, before the goodbye
PARTING: dict[Language, dict[str, list[str]]] = {
    "de": {
        "hurry": ["Ich will Sie nicht länger aufhalten."],
        "renovating": ["Viel Erfolg beim Renovieren!"],
        "cold": ["Gute Besserung!"],
        "baby": ["Alles Gute für Sie und Ihre Familie!"],
        "holiday": ["Schönen Urlaub!"],
        "first_flat": ["Viel Freude in der neuen Wohnung!"],
        "after_work": ["Genießen Sie Ihren Feierabend!"],
    },
    "en": {
        "hurry": ["I won't keep you any longer."],
        "renovating": ["Good luck with the renovation!"],
        "cold": ["Get well soon!"],
        "baby": ["All the best to you and your family!"],
        "holiday": ["Enjoy your holiday!"],
        "first_flat": ["Enjoy the new flat!"],
        "after_work": ["Enjoy your evening!"],
    },
}

# saying back what was understood ---------------------------------------------------------------

RECAP: dict[Language, list[str]] = {
    "de": ["Gern kümmere ich mich um {what}.", "Es geht also um {what}."],
    "en": ["I'll gladly help with {what}.", "So this is about {what}."],
}
WHAT: dict[Language, dict[str, str]] = {
    "de": {
        "reading": "Ihren Zählerstand von {kwh}",
        "installment": "die Änderung Ihres Abschlags auf {eur}",
        "installment_min": "einen niedrigeren Abschlag",
        "move": "Ihren Umzug zum {date}",
        "cancel": "Ihre Kündigung zum {date}",
        "cancel_asap": "Ihre Kündigung zum nächstmöglichen Termin",
        "bank": "Ihre neue Bankverbindung",
        "question": "Ihre Frage",
    },
    "en": {
        "reading": "your meter reading of {kwh}",
        "installment": "changing your instalment to {eur}",
        "installment_min": "a lower instalment",
        "move": "your move on {date}",
        "cancel": "cancelling your contract as of {date}",
        "cancel_asap": "cancelling your contract at the earliest possible date",
        "bank": "your new bank details",
        "question": "your question",
    },
}
AND = {"de": " und ", "en": " and "}

# what was done, for the summary at the end -----------------------------------------------------

DONE: dict[Language, dict[str, str]] = {
    "de": {
        "reading": "der Zählerstand von {kwh} ist erfasst",
        "installment": "Ihr Abschlag beträgt jetzt {eur}",
        "move": "Ihr Umzug zum {date} ist eingetragen",
        "cancel": "Ihr Vertrag endet am {date}",
        "bank": "die neue Bankverbindung ist gespeichert",
    },
    "en": {
        "reading": "your reading of {kwh} is recorded",
        "installment": "your instalment is now {eur}",
        "move": "your move on {date} is registered",
        "cancel": "your contract ends on {date}",
        "bank": "your new bank details are saved",
    },
}
SUMMARY: dict[Language, list[str]] = {
    "de": ["Kurz zusammengefasst: {done}.", "Damit ist alles erledigt: {done}."],
    "en": ["To sum up: {done}.", "So that's all done: {done}."],
}

# why the answer differs from the wish ----------------------------------------------------------

WHY_CANCEL: dict[Language, dict[str, str]] = {
    "de": {
        "term": "Ihr Vertrag hat eine Mindestlaufzeit bis zum {term}.",
        "notice": "Die Kündigungsfrist beträgt {days} Tage.",
        "month_end": "Ihr Vertrag kann nur zum Monatsende enden.",
    },
    "en": {
        "term": "Your contract has a minimum term until {term}.",
        "notice": "The notice period is {days} days.",
        "month_end": "Your contract can only end at the end of a month.",
    },
}
WHY_MOVE: dict[Language, list[str]] = {
    "de": [
        "Ein Auszugsdatum darf nicht in der Vergangenheit liegen.",
        "Ein Auszugsdatum darf höchstens {n} Tage zurückliegen.",
    ],
    "en": [
        "A move-out date must not lie in the past.",
        "A move-out date may lie at most {n} days in the past.",
    ],
}
WHY_INSTALLMENT: dict[Language, list[str]] = {
    "de": [
        "Der Abschlag muss zu Ihrem erwarteten Jahresverbrauch passen.",
        "Der Abschlag richtet sich nach Ihrem erwarteten Verbrauch.",
    ],
    "en": [
        "The instalment has to match your expected annual consumption.",
        "The instalment is based on your expected consumption.",
    ],
}
# why a person takes over, by the topic of the request
HANDED_OVER: dict[Language, dict[str, str]] = {
    "de": {
        "bill": "Eine Beschwerde über die Rechnung kann ich nicht selbst prüfen.",
        "estimated": "Eine Rechnung mit geschätztem Verbrauch kann ich nicht selbst prüfen.",
        "double": "Eine doppelte Abbuchung kann ich nicht selbst prüfen.",
        "legal": "Wenn es um rechtliche Schritte geht, darf ich das nicht selbst bearbeiten.",
        "deferral": "Über eine Stundung kann ich nicht selbst entscheiden.",
        "gas": "Um Gas kann ich mich nicht selbst kümmern.",
        "pv": "Die Anmeldung einer Photovoltaikanlage kann ich nicht selbst erledigen.",
        "name": "Eine Namensänderung kann ich nicht selbst vornehmen.",
    },
    "en": {
        "bill": "I cannot check a complaint about a bill myself.",
        "estimated": "I cannot check a bill with an estimated reading myself.",
        "double": "I cannot check a double payment myself.",
        "legal": "When legal steps are involved, I may not deal with it myself.",
        "deferral": "I cannot decide on a payment deferral myself.",
        "gas": "I cannot deal with gas myself.",
        "pv": "I cannot register a solar installation myself.",
        "name": "I cannot change a name myself.",
    },
}
# what the caller can do after a no
NEXT_STEP: dict[Language, dict[str, list[str]]] = {
    "de": {
        "not_verified": [
            "Wenn Sie Ihre Unterlagen zur Hand haben, melden Sie sich gern noch einmal.",
            "Schauen Sie gern in Ihren Unterlagen nach und rufen Sie dann noch einmal an.",
        ],
        "bank_refused": [
            "Die letzten vier Stellen finden Sie zum Beispiel auf Ihrer letzten Rechnung.",
        ],
    },
    "en": {
        "not_verified": [
            "If you have your documents to hand, please feel free to get in touch again.",
            "Please check your documents and then give us another call.",
        ],
        "bank_refused": ["You can find the last four digits on your last bill, for example."],
    },
}


def cancel_reason(contract: dict[str, Any], today: date, wish: date) -> str:
    """Which rule keeps the contract from ending on the wished day: the minimum term, the notice
    period or the end of the month (in the order of `notes.end_date`). Read from the contract as
    `get_contract` returns it."""
    special = contract["tariff"] == "special"
    _, notice_end = add_days(today, contract["notice_days"] if special else 14)
    term = contract.get("min_term_end") if special else None
    if term and date.fromisoformat(term) > wish and date.fromisoformat(term) >= notice_end:
        return "term"
    if notice_end > wish:
        return "notice"
    return "month_end"


def want(kind: str, values: dict[str, Any]) -> str:
    """A request as the agent's note names it."""
    if kind == "reading":
        return f"record reading {values['kwh']} kWh of {values['day']}"
    if kind == "installment":
        return f"instalment {values.get('eur')} EUR"
    if kind == "installment_min":
        return "lowest instalment"
    if kind == "move":
        return f"move out {values['day']}"
    if kind == "cancel":
        return f"cancel {values['day'] or 'as early as possible'}"
    if kind == "bank":
        return "new bank details"
    if kind == "question":
        return f"question: {values['topic']}"
    return f"{values.get('topic', kind)}: needs a person"
