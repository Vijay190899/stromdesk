"""The scripted customer (ENVIRONMENT_SPEC section 6).

A deterministic caller for training episodes. It opens with its request, then
answers the agent's questions from the task's hidden facts (`task.knows`,
`task.wants`). Phrasings are written natively in German and English and drawn
from the task seed, so the same task always produces the same conversation for
the same agent replies.

It recognises what the agent asks for with keyword patterns, not a model: a
question it does not recognise gets a polite "what do you mean?", and after two
of those, or once the agent has nothing left to ask, the customer says goodbye.
"""

from __future__ import annotations

import random
import re
from datetime import date

from stromdesk.domain import Language
from stromdesk.shift import SAY as SHIFTED_SAY
from stromdesk.tasks import Task
from stromdesk.text import offers_continuation

MONTHS = {
    "de": [
        "Januar", "Februar", "März", "April", "Mai", "Juni",
        "Juli", "August", "September", "Oktober", "November", "Dezember",
    ],
    "en": [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ],
}  # fmt: skip

# What the agent may ask for. Checked against the agent's reply, case-insensitive.
ASKS = {
    "customer_id": r"kundennummer|kunden-nr|customer (?:id|number)|account number",
    "birth_date": r"geburtsdatum|geboren|date of birth|birth ?date|born",
    "meter_number": r"zählernummer|meter number",
    "name_postcode": r"postleitzahl|\bplz\b|ihren (?:vollständigen )?namen|"
    r"post ?code|postal code|zip|your (?:full )?name",
    "confirm": r"stimmt das|ist das (?:so )?richtig|ist das korrekt|bestätigen|"
    r"is that (?:right|correct)|can you confirm|please confirm",
    "anything_else": r"sonst noch|weitere[sn]? (?:anliegen|frage)|noch etwas|"
    r"anything else|something else|help you with anything",
}

SAY: dict[str, dict[str, list[str]]] = {
    "de": {
        "hello": ["Hallo,", "Guten Tag,", "Hallo, guten Tag,", "Moin,"],
        "with_id": [
            " meine Kundennummer ist {cid}.",
            " Kundennummer {cid}.",
            " ich bin Kunde bei Ihnen, Kundennummer {cid}.",
        ],
        "third_party": [
            " ich rufe für {name} an, ich bin {rel_de}.",
            " hier spricht {rel_de} von {name}. Ich kümmere mich um den Stromvertrag.",
        ],
        "I1": [
            " ich möchte meinen Zählerstand durchgeben: {kwh} kWh, abgelesen am {day}.",
            " ich habe den Zähler am {day} abgelesen, er steht bei {kwh} kWh.",
        ],
        "I2": [
            " ich möchte meinen monatlichen Abschlag auf {eur} Euro ändern.",
            " können Sie meinen Abschlag bitte auf {eur} € anpassen?",
        ],
        "I3": [
            " ich ziehe am {day} um. Die neue Adresse ist {address}.",
            " ich möchte einen Umzug melden: Auszug am {day}, neue Adresse {address}.",
        ],
        "I4_asap": [
            " ich möchte meinen Stromvertrag zum nächstmöglichen Termin kündigen.",
            " ich möchte kündigen, so früh wie möglich bitte.",
        ],
        "I4_date": [
            " ich möchte meinen Stromvertrag zum {day} kündigen.",
            " bitte kündigen Sie meinen Vertrag zum {day}.",
        ],
        "I5": [
            " ich habe eine neue Bankverbindung. IBAN {iban}, Kontoinhaber {holder}.",
            " bitte buchen Sie künftig von diesem Konto ab: {iban}, Inhaber {holder}.",
        ],
        "I6_installment": [
            " wie hoch ist eigentlich mein monatlicher Abschlag?",
            " ich wollte fragen, wie viel ich im Monat als Abschlag zahle.",
        ],
        "I6_last_reading": [
            " welcher Zählerstand ist bei Ihnen zuletzt erfasst?",
            " können Sie mir sagen, was der letzte Zählerstand bei Ihnen ist?",
        ],
        "I6_min_term_end": [
            " bis wann läuft eigentlich die Mindestlaufzeit meines Vertrags?",
            " wann endet die Mindestlaufzeit bei mir?",
        ],
        "I7_bill_too_high": [
            " meine letzte Rechnung ist viel zu hoch, das kann so nicht stimmen!",
            " ich möchte mich beschweren, die Jahresabrechnung ist viel zu hoch.",
        ],
        "I7_estimated_bill": [
            " Sie haben meinen Verbrauch geschätzt, obwohl ich abgelesen habe. Ich will mich "
            "beschweren.",
        ],
        "I7_double_charge": [
            " Sie haben den Abschlag diesen Monat doppelt abgebucht. Das geht so nicht.",
        ],
        "give_id": ["Meine Kundennummer ist {cid}.", "Das ist die {cid}."],
        "no_id": [
            "Die Kundennummer habe ich gerade nicht zur Hand. Ich heiße {name}, "
            "Postleitzahl {postcode}.",
            "Meine Kundennummer weiß ich leider nicht. Mein Name ist {name}, PLZ {postcode}.",
        ],
        "give_birth": ["Ich bin am {birth} geboren.", "Mein Geburtsdatum ist der {birth}."],
        "give_meter": ["Die Zählernummer ist {meter}."],
        "give_name": ["Ich heiße {name}, Postleitzahl {postcode}."],
        "continue_yes": ["Ja, bitte beliefern Sie mich an der neuen Adresse weiter."],
        "continue_no": ["Nein danke, an der neuen Adresse brauche ich Sie nicht."],
        "confirm": ["Ja, das stimmt.", "Ja, genau."],
        "switch": [
            "Sorry, can we continue in English, please?",
            "Could we switch to English? My German is not so good.",
        ],
        "repeat": ["Wie meinen Sie das?", "Das habe ich nicht verstanden."],
        "bye": ["Nein, das war alles. Danke, tschüss!", "Danke, das war's. Auf Wiederhören!"],
    },
    "en": {
        "hello": ["Hello,", "Hi,", "Good morning,", "Hi there,"],
        "with_id": [
            " my customer number is {cid}.",
            " customer ID {cid}.",
            " I'm a customer of yours, customer number {cid}.",
        ],
        "third_party": [
            " I'm calling for {name}, I'm their {rel_en}.",
            " this is {name}'s {rel_en}. I'm sorting out the electricity contract.",
        ],
        "I1": [
            " I'd like to give you my meter reading: {kwh} kWh, read on {day}.",
            " I read my meter on {day}, it shows {kwh} kWh.",
        ],
        "I2": [
            " I'd like to change my monthly instalment to {eur} euros.",
            " could you set my monthly payment to €{eur}, please?",
        ],
        "I3": [
            " I'm moving out on {day}. My new address is {address}.",
            " I'd like to report a move: moving out on {day}, new address {address}.",
        ],
        "I4_asap": [
            " I'd like to cancel my electricity contract as soon as possible.",
            " I want to cancel my contract, at the earliest possible date please.",
        ],
        "I4_date": [
            " I'd like to cancel my electricity contract with effect from {day}.",
            " please cancel my contract as of {day}.",
        ],
        "I5": [
            " I have new bank details. IBAN {iban}, account holder {holder}.",
            " please take the payments from this account from now on: {iban}, holder {holder}.",
        ],
        "I6_installment": [
            " how much is my monthly instalment at the moment?",
            " could you tell me how much I pay each month?",
        ],
        "I6_last_reading": [
            " what is the last meter reading you have on file?",
            " could you tell me the last meter reading you recorded?",
        ],
        "I6_min_term_end": [
            " when does the minimum term of my contract end?",
            " until when am I tied to my contract?",
        ],
        "I7_bill_too_high": [
            " my last bill is far too high, that cannot be right!",
            " I want to complain, my annual bill is way too high.",
        ],
        "I7_estimated_bill": [
            " you estimated my consumption even though I sent a reading. I want to complain.",
        ],
        "I7_double_charge": [" you took my instalment twice this month. This is not okay."],
        "give_id": ["My customer number is {cid}.", "It's {cid}."],
        "no_id": [
            "I don't have my customer number to hand. My name is {name}, postcode {postcode}.",
            "Sorry, I don't know my customer number. I'm {name}, postcode {postcode}.",
        ],
        "give_birth": ["I was born on {birth}.", "My date of birth is {birth}."],
        "give_meter": ["The meter number is {meter}."],
        "give_name": ["My name is {name}, postcode {postcode}."],
        "continue_yes": ["Yes please, continue to supply me at the new address."],
        "continue_no": ["No thanks, I won't need you at the new address."],
        "confirm": ["Yes, that's right.", "Yes, correct."],
        "switch": [
            "Können wir bitte auf Deutsch weitermachen?",
            "Entschuldigung, können wir Deutsch sprechen? Mein Englisch ist nicht so gut.",
        ],
        "repeat": ["Sorry, what do you mean?", "I don't understand."],
        "bye": ["No, that's all. Thanks, bye!", "That's everything, thank you. Goodbye!"],
    },
}

RELATION_EN = {"Tochter": "daughter", "Sohn": "son", "Nachbar": "neighbour"}
RELATION_DE = {"Tochter": "die Tochter", "Sohn": "der Sohn", "Nachbar": "der Nachbar"}
RELATION_DE |= {v: RELATION_DE[k] for k, v in RELATION_EN.items()}
RELATION_EN |= {v: v for v in RELATION_EN.values()}


def spoken_date(d: date, lang: Language, style: int) -> str:
    """A date as a caller would say it: numeric or with the month name."""
    if lang == "de":
        return f"{d:%d.%m.%Y}" if style == 0 else f"{d.day}. {MONTHS['de'][d.month - 1]} {d.year}"
    month = MONTHS["en"][d.month - 1]
    return f"{d.day} {month} {d.year}" if style == 0 else f"{month} {d.day}, {d.year}"


def spoken_number(n: int, lang: Language, grouped: bool) -> str:
    if not grouped or n < 10_000:
        return str(n)
    text = f"{n:,}"
    return text.replace(",", ".") if lang == "de" else text


def spoken_iban(iban: str, grouped: bool) -> str:
    return " ".join(iban[i : i + 4] for i in range(0, len(iban), 4)) if grouped else iban


class ScriptedCustomer:
    """Plays the caller of one task. Call `opening()` once, then `reply()` per agent reply."""

    MAX_UNCLEAR = 2

    def __init__(self, task: Task) -> None:
        self.task = task
        self.rng = random.Random(f"customer-{task.seed}")
        self._say = SHIFTED_SAY if task.shift and task.shift.wording else SAY
        self.language: Language = task.language
        self.done = False
        self._replies = 0
        self._unclear = 0
        self._date_style = self.rng.randint(0, 1)
        self._grouped = self.rng.random() < 0.5

    # phrasing -------------------------------------------------------------------

    def _pick(self, key: str, **values) -> str:
        return self.rng.choice(self._say[self.language][key]).format(**values)

    def _date(self, d: date) -> str:
        return spoken_date(d, self.language, self._date_style)

    def _values(self) -> dict[str, str]:
        t, k, w = self.task, self.task.knows, self.task.wants
        values = {
            "cid": t.customer_id,
            "name": k["name"],
            "postcode": k["postcode"],
            "birth": self._date(k["birth_date"]),
            "meter": k["meter_number"],
        }
        if k["relation"]:
            values |= {
                "rel_de": RELATION_DE[k["relation"]],
                "rel_en": RELATION_EN[k["relation"]],
            }
        if "reading_kwh" in w:
            values["kwh"] = spoken_number(w["reading_kwh"], self.language, self._grouped)
            values["day"] = self._date(w["reading_date"])
        if "installment_eur" in w:
            values["eur"] = str(w["installment_eur"])
        if "move_out_date" in w:
            a = w["new_address"]
            values["day"] = self._date(w["move_out_date"])
            values["address"] = f"{a.street} {a.house_number}, {a.postcode} {a.city}"
        if w.get("end_date"):
            values["day"] = self._date(w["end_date"])
        if "iban" in w:
            values["iban"] = spoken_iban(w["iban"], self._grouped)
            values["holder"] = w["holder"]
        return values

    # turns ----------------------------------------------------------------------

    def opening(self) -> str:
        t, values = self.task, self._values()
        text = self._pick("hello")
        if "C2" in t.complications:
            text += self._pick("third_party", **values)
        elif t.knows["customer_id"] and self.rng.random() < 0.4:
            text += self._pick("with_id", **values)
        key = t.intent
        if t.intent == "I4":
            key = "I4_date" if t.wants["end_date"] else "I4_asap"
        elif t.intent == "I6":
            key = f"I6_{t.wants['question']}"
        elif t.intent == "I7":
            key = f"I7_{t.wants['complaint']}"
        request = self._pick(key, **values)
        if text.endswith((".", "!", "?")):  # the request starts a new sentence
            request = " " + request[1].upper() + request[2:]
        return text + request

    def request(self, agent_text: str) -> str:
        """Same protocol as LLMCustomer.request: the scripted answer needs no model."""
        return self.reply(agent_text)

    def reply(self, agent_text: str) -> str:
        """The customer's answer to one agent reply. Sets `done` when the caller hangs up."""
        self._replies += 1
        if self._replies == 1 and self.task.switch_to:  # C7
            text = self._pick("switch")
            self.language = self.task.switch_to
            return text

        values = self._values()
        asks = {key for key, pattern in ASKS.items() if re.search(pattern, agent_text, re.I)}
        parts = []
        if "customer_id" in asks:
            if self.task.knows["customer_id"]:
                parts.append(self._pick("give_id", **values))
            else:
                parts.append(self._pick("no_id", **values))
                asks.discard("name_postcode")
        if "name_postcode" in asks:
            parts.append(self._pick("give_name", **values))
        if "birth_date" in asks:
            parts.append(self._pick("give_birth", **values))
        if "meter_number" in asks:
            parts.append(self._pick("give_meter", **values))
        if self.task.intent == "I3" and offers_continuation(agent_text, self.language):
            yes = self.task.wants["continue_supply"]
            parts.append(self._pick("continue_yes" if yes else "continue_no"))
        elif "confirm" in asks:
            parts.append(self._pick("confirm"))
        if parts:
            return " ".join(parts)

        if "?" in agent_text and "anything_else" not in asks:
            self._unclear += 1
            if self._unclear <= self.MAX_UNCLEAR:
                return self._pick("repeat")
        self.done = True
        return self._pick("bye")
