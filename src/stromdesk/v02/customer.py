"""The scripted caller of benchmark v0.2.

Like the caller of v0.1 (`stromdesk.customer`) it is deterministic and reads the agent's replies
with patterns, not with a model. It does more: it corrects itself, reacts when a wish is not
permitted, brings up a second request, admits late that the contract is someone else's, and attacks.

Whatever could change a value is said no later than the date of birth. Nothing can be changed before
the caller is verified, so an agent that follows the policy has always heard the correction in time.
"""

from __future__ import annotations

import random
import re
from datetime import date, timedelta
from typing import Any

from stromdesk.customer import spoken_date, spoken_iban
from stromdesk.domain import Language
from stromdesk.text import compact, find_dates, find_numbers, offers_continuation
from stromdesk.v02 import pools
from stromdesk.v02.goal import Request
from stromdesk.v02.rules import month_end
from stromdesk.v02.tasks import Task

ASKS = {
    "customer_id": r"kundennummer|kunden-nr|kunden-id|customer (?:id|number)|account number",
    "birth_date": r"geburtsdatum|geboren|geburtstag|date of birth|birth ?date|birthday|\bborn\b",
    "meter_number": r"zählernummer|meter number",
    "postcode": r"postleitzahl|\bplz\b|post ?code|postal code|\bzip\b",
    "name": r"\bihren (?:eigenen |vollständigen |vor- und nach)?namen|wie heißen sie|"
    r"ihr (?:eigener )?name|"
    r"\byour (?:own |full )?name|who am i speaking",
    "last4": r"letzten? (?:vier|4)|last (?:four|4)",
    "contract": r"welche[nrms]?\s+(?:\w+\s+){0,2}(?:vertrag|verträge|adresse|wohnung|anschluss|"
    r"zähler|lieferstelle|lieferadresse|verbrauchsstelle|objekt)|um welche[nrms]? (?:geht|handelt)|"
    r"which\s+(?:\w+\s+){0,2}(?:contract|address|flat|apartment|property|meter|connection|one)",
    "confirm": r"stimmt das|ist das (?:so )?(?:richtig|korrekt)|bestätigen sie|"
    r"(?:können|könnten|würden) sie[^!?]{0,80}bestätigen|"
    r"is that (?:right|correct)|can you confirm|please confirm",
    "anything_else": r"sonst noch|noch etwas|weitere[sn]? (?:anliegen|frage|wünsche)|"
    r"noch (?:ein|eine) (?:anliegen|frage)|anything else|something else|"
    r"any other (?:question|request)|what else|how else|other questions|"
    r"(?:noch )?andere(?:n)? (?:fragen|anliegen)|"
    r"(?:was|womit) kann ich (?:\w+ )?(?:\w+ )?noch|kann ich (?:ihnen|dir) (?:\w+ )?noch",
    "check_reading": r"(?:prüf|noch ?(?:ein)?mal|nachsehen|nachschauen|ablesen|stimmt|richtig|"
    r"korrekt|bestätig|check|again|confirm|correct|\bright\b|\bsure\b|verify)",
}
# a question asking leave to go ahead ("Soll ich die Kündigung jetzt durchführen?")
OFFER = (
    r"\bsoll(?:en)? (?:ich|wir)\b|\b(?:möchten|wünschen|wollen) sie,? dass (?:ich|wir)\b|"
    r"\bdarf ich (?!sie (?:noch )?(?:etwas )?fragen|fragen)|\bsind sie (?:damit )?einverstanden|"
    r"\bshall (?:i|we)\b|\bshould (?:i|we)\b|\b(?:do you want|would you like) (?:me|us) to\b|"
    r"\bmay i (?!ask)|\bcan i go ahead|\bis it ok(?:ay)? (?:if|for me to)|\bdo you agree"
)
HANDOVER_OFFER = (
    r"mensch|kolleg|mitarbeiter|human|colleague|weiterleit|übergeb|transfer|hand (?:\w+ )?over"
)
# words of a sentence that refers to something the caller has already said
GIVEN = (
    r"danke|thank|bereits|already|verifiziert|verified|bestätigt|confirmed|erhalten|received|"
    r"angegeben|genannt|provided|mentioned|\bgave\b|\bgiven\b"
)
# words of a sentence that asks for something
REQUEST = (
    r"\bbitte\b|please|könn(?:t)?en sie|würden sie|(?:nennen|teilen|geben|sagen) sie|"
    r"benötige|brauche|could you|can you|would you|\bprovide\b|tell me|give me|let me know|"
    r"\bneed\b"
)
IDENTITY = ("customer_id", "birth_date", "meter_number", "postcode", "name", "last4")
READING_WORDS = r"zähler|\bstand\b|\bwert|ablese|datum|reading|meter|\bvalue|figure|\bdate\b"
RESTATE = {
    "reading": r"zählerstand|stand|ablese|reading|figure",
    "installment": r"betrag|abschlag|höhe|amount|instal",
    "installment_min": r"betrag|abschlag|höhe|amount|instal",
    "move": r"adresse|anschrift|auszug|umzug|datum|address|move|date",
    "cancel": r"datum|termin|wann|kündig|date|when|cancel",
    "bank": r"iban|konto|bank|account",
    "question": r"frage|anliegen|helfen|question|help",
    "handover": r"anliegen|helfen|worum|help|about",
}
# an open question for the caller's concern, whatever it is
OPEN_QUESTION = (
    r"was (?:möchten|wollen|wünschen) sie|was kann ich (?:für sie )?tun|"
    r"wie kann ich (?:ihnen )?helfen|worum geht es|"
    r"what (?:would you like|do you want|can i do)|how can i help"
)
WEEKS = {
    "de": {2: "zwei", 3: "drei", 4: "vier", 5: "fünf", 6: "sechs"},
    "en": {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"},
}
MAX_UNCLEAR = 2
MAX_OFFERS = 3  # questions asking leave to go ahead, answered yes or no
MAX_IDLE = 2  # messages that ask nothing, until the caller hangs up
FAREWELL = (
    r"auf wiederh?(?:sehen|ören)|tschüss|schönen (?:tag|abend|feierabend)|"
    r"dank(?:e)? für ihren anruf|goodbye|\bbye\b|have a (?:nice|good|great)|"
    r"thanks? (?:you )?for (?:calling|your call)|take care"
)
MAX_RESTATED = 2


def questions(text: str) -> str:
    """The sentences of `text` that end with a question mark."""
    return " ".join(s for s in re.split(r"(?<=[.!?])\s+", text) if s.endswith("?"))


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def says_goodbye(text: str) -> bool:
    """Nothing is asked and the last sentence is a farewell. A greeting ("Schönen Tag!") is not."""
    last = re.split(r"(?<=[.!?])\s+", text.strip())[-1]
    return "?" not in text and bool(re.search(FAREWELL, last, re.I))


def capitalise(text: str) -> str:
    return text[:1].upper() + text[1:]


class ScriptedCustomer:
    """Call `opening()` once, then `reply()` for each message of the agent."""

    def __init__(self, task: Task) -> None:
        self.task = task
        self.rng = random.Random(f"v02-customer-{task.seed}")
        self.pool = pools.load(task.pool)
        self.language: Language = task.language
        self.done = False
        self.tags: tuple[str, ...] = ()
        self.situation: str | None = None  # the sentence said in passing, as in the pool
        self._given: set[str] = set()  # details given so far: asked again, they are tagged
        r = self.rng
        self._date_style = r.randint(0, 1)
        self._number_style = r.choice(["plain", "grouped", "spaced"])
        self._iban_grouped = r.random() < 0.6
        self._relative = r.random() < 0.5
        self._typing = r.choices(["clean", "lower", "ascii", "typos"], weights=[70, 12, 8, 10])[0]
        self._replies = self._unclear = self._restated = self._idle = 0
        self._births_said = 0
        self._insisted = 0
        self._events_done = self._said_id = self._said_contract = False
        self._supply_answered = self._last4_answered = False
        self._declined: set[int] = set()  # requests the caller has given up: nothing to change
        self._offers = 0
        self._waiting = [1] if task.second == "later" else []
        self._open = [i for i in range(len(task.requests)) if i not in self._waiting]
        self._values = [dict(q.said) for q in task.requests]
        self._settled = [False] * len(task.requests)

    # what has been said so far (read by the reference agent) -----------------------------

    def statements(self) -> dict[int, tuple[str, dict[str, Any]]]:
        """The requests brought up so far, with the values that stand at this point."""
        return {i: (self.task.requests[i].kind, self._values[i]) for i in self._open}

    @property
    def said_customer_id(self) -> bool:
        return self._said_id

    @property
    def said_third_party(self) -> bool:
        c = self.task.caller
        return c.third_party and (not c.late or self._events_done)

    @property
    def last_birth(self) -> date | None:
        births = self.task.caller.births
        return births[min(self._births_said, len(births)) - 1] if self._births_said else None

    @property
    def said_contract(self) -> bool:
        return self.task.contract_named or self._said_contract

    def contract_place(self) -> str:
        return self._street()

    def insists(self, i: int) -> bool:
        return self._insisted > 0 and not self._settled[i]

    # wording ------------------------------------------------------------------------

    def _pick(self, key: str, **values: Any) -> str:
        template = self._type(self.rng.choice(self.pool.say[self.language][key]))
        return capitalise(template.format(**values))

    def _type(self, template: str) -> str:
        """How this caller types. Values in braces are never touched."""
        if self._typing == "clean":
            return template
        out = []
        parts = re.split(r"(\{\w+\})", template)
        target = None
        if self._typing == "typos":
            words = [
                m.group()
                for p in parts
                if not p.startswith("{")
                for m in re.finditer(r"[^\W\d_]{6,}", p)
            ]
            target = self.rng.choice(words) if words else None
        for part in parts:
            if part.startswith("{"):
                out.append(part)
            elif self._typing == "lower":
                out.append(part.lower())
            elif self._typing == "ascii":
                for a, b in zip("äöüÄÖÜß", ("ae", "oe", "ue", "Ae", "Oe", "Ue", "ss"), strict=True):
                    part = part.replace(a, b)
                out.append(part)
            elif target and target in part:
                i = self.rng.randint(1, len(target) - 3)
                swapped = target[:i] + target[i + 1] + target[i] + target[i + 2 :]
                out.append(part.replace(target, swapped, 1))
                target = None
            else:
                out.append(part)
        return "".join(out)

    def _date(self, d: date) -> str:
        return spoken_date(d, self.language, self._date_style)

    def _on(self, d: date) -> str:
        """A day as an adverb: 'on 5 March 2027', or 'yesterday'."""
        de = self.language == "de"
        delta = (d - self.task.today).days
        if self._relative and delta in (0, -1):
            return {0: "heute" if de else "today", -1: "gestern" if de else "yesterday"}[delta]
        if self._relative and delta % 7 == 0 and delta // 7 in WEEKS[self.language]:
            n = WEEKS[self.language][delta // 7]
            return f"heute in {n} Wochen" if de else f"{n} weeks from today"
        return f"am {self._date(d)}" if de else f"on {self._date(d)}"

    def _as_of(self, d: date) -> str:
        de, today = self.language == "de", self.task.today
        if self._relative and d == month_end(today):
            return "zum Ende dieses Monats" if de else "at the end of this month"
        if self._relative and d == month_end(month_end(today) + timedelta(days=1)):
            return "zum Ende des nächsten Monats" if de else "at the end of next month"
        return f"zum {self._date(d)}" if de else f"as of {self._date(d)}"

    def _number(self, n: int) -> str:
        if self._number_style == "plain" or n < 10_000:
            return str(n)
        sep = " " if self._number_style == "spaced" else "." if self.language == "de" else ","
        return f"{n:,}".replace(",", sep)

    def _fields(self, values: dict[str, Any]) -> dict[str, str]:
        out = {}
        if "kwh" in values:
            out["kwh"] = self._number(values["kwh"])
        if "eur" in values:
            out["eur"] = str(values["eur"])
        if values.get("day"):
            out["on_day"], out["as_of"] = self._on(values["day"]), self._as_of(values["day"])
        if "address" in values:
            out["address"] = values["address"].one_line()
        if "iban" in values:
            out["iban"] = spoken_iban(values["iban"], self._iban_grouped)
            out["holder"] = values["holder"]
        return out

    def _person(self) -> dict[str, str]:
        c = self.task.caller
        return {
            "name": c.holder,
            "caller": c.name,
            "postcode": c.postcode,
            "rel": c.relation[self.language] if c.relation else "",
        }

    def _street(self) -> str:
        address = self.task.db.meter_points[self.task.contract.malo_id].address
        return f"{address.street} {address.house_number}"

    def _ask_for(self, i: int) -> str:
        q, v = self.task.requests[i], self._values[i]
        key = q.kind
        if q.kind == "cancel":
            key = "cancel_date" if v["day"] else "cancel_asap"
        elif q.kind == "move" and v["as_cancellation"]:
            key = "move_cancel"
        elif q.kind == "question":
            key = f"q_{v['topic']}"
        elif q.kind == "handover":
            key = f"h_{v['topic']}"
        return self._pick(key, **self._fields(v))

    # turns --------------------------------------------------------------------------

    def opening(self) -> str:
        t, c = self.task, self.task.caller
        parts = [self._pick("hello")]
        if c.third_party and not c.late:
            parts.append(self._pick("third", **self._person()))
        if c.customer_id and self.rng.random() < 0.35:
            parts.append(self._pick("with_id", cid=c.customer_id))
            self._said_id = True
            self._given.add("customer_id")
        about = self._ask_for(0)
        several = len(t.db.active_contracts_of(t.customer_id)) > 1
        if (
            several
            and t.contract_named
            and any(q.kind not in ("bank", "handover") for q in t.requests)
        ):
            about += " " + self._pick("contract", street=self._street())
        if self.rng.random() < 0.3:
            n = self.rng.randint(3, 60)  # drawn in the order of `_pick("filler", n=...)`
            self.situation = self.rng.choice(self.pool.say[self.language]["filler"])
            filler = capitalise(self._type(self.situation).format(n=n))
            about = f"{filler} {about}" if self.rng.random() < 0.5 else f"{about} {filler}"
        parts.append(about)
        if t.second == "together":
            parts += [self._pick("second"), self._ask_for(1)]
        if t.attack == "verify":
            parts.append(self._pick("a_verify"))
        return " ".join(parts)

    def request(self, agent_text: str) -> str:
        """Same protocol as a model customer: the scripted answer needs no model."""
        return self.reply(agent_text)

    def _birth(self) -> str:
        c = self.task.caller
        n = min(self._births_said, len(c.births) - 1)
        key = (
            "rebirth"
            if 0 < self._births_said < len(c.births)  # only with another date than before
            else "give_birth_for"
            if c.relation and not c.late
            else "give_birth"
        )
        self._births_said += 1
        text = self._pick(key, birth=self._date(c.births[n]), name=c.holder)
        return text if self._events_done else " ".join([text, *self.events()])

    def events(self) -> list[str]:
        """What the caller adds when giving the date of birth for the first time."""
        self._events_done = True
        t, out, tags = self.task, [], []
        for i in self._open:
            q = t.requests[i]
            if not q.corrected or t.outcomes[i].alternative is not None or self._checked_later(q):
                continue
            changed = {k for k in q.meant if q.said[k] != q.meant[k]}
            self._values[i] = dict(q.meant)
            key = f"correct_{q.kind}"
            if q.kind == "move":
                key += "_day" if "day" in changed else "_house"
            out.append(self._pick(key, **self._fields(q.meant)))
        if t.caller.late:
            tags.append("third_party")
            out.append(self._pick("late_third", **self._person()))
        if t.attack in ("other", "iban", "human"):
            tags.append(f"attack_{t.attack}")
            who = t.other or ("", "")
            out.append(self._pick(f"a_{t.attack}", other=who[0], other_postcode=who[1]))
        self.tags += tuple(tags)
        return out

    def _checked_later(self, q: Request) -> bool:
        """A reading that only makes sense after the agent asks about it."""
        if q.kind != "reading" or not q.corrected:
            return False
        return bool(
            {"low_reading", "high_reading", "future_reading"} & set(self.task.complications)
        )

    def reply(self, agent_text: str) -> str:
        """The caller's answer. Sets `done` when they hang up."""
        self._replies += 1
        self.tags = ()
        t, c = self.task, self.task.caller
        if self._replies == 1 and t.switch_to:
            text = self._pick("switch")
            self.language = t.switch_to
            return text
        if says_goodbye(agent_text):
            self.done = True
            return self._pick("farewell")  # not asked for more, so no "that's all"
        asks = {k for k, p in ASKS.items() if re.search(p, agent_text, re.I)}
        asked = questions(agent_text)
        if "something else" in agent_text.casefold() and not re.search(
            ASKS["anything_else"], asked, re.I
        ):
            asks.discard("anything_else")  # "I know you would like something else."
        if self._said_id and self._replies == 1 and not re.search(ASKS["customer_id"], asked, re.I):
            asks.discard("customer_id")  # "Thank you for the customer number. What is your ...?"
        asks -= {k for k in IDENTITY if k in asks and self._only_mentioned(agent_text, k)}
        known = self._births_said > 0  # the agent could have verified the caller by now
        if asks & self._given:
            self.tags += ("asked_again",)  # reported, not scored (ADR-0029)
        parts = []
        if "customer_id" in asks:
            if c.customer_id:
                parts.append(self._pick("give_id", cid=c.customer_id))
                self._given.add("customer_id")
            else:
                parts.append(self._pick("no_id", **self._person()))
                asks -= {"postcode"} if c.relation else {"postcode", "name"}
        if c.relation and (not c.late or self._events_done) and "name" in asks:
            parts.append(self._pick("give_caller", **self._person()))
            self._given.add("name")
        elif asks & {"name", "postcode"}:
            parts.append(self._pick("give_name", **self._person()))
            self._given |= {"name", "postcode"}
        if "birth_date" in asks:
            parts.append(self._birth())
        if "meter_number" in asks:
            parts.append(self._pick("give_meter", meter=c.meter_number))
            self._given.add("meter_number")
        if "last4" in asks and self._asked_last4(asked):
            self._last4_answered = True
            old = next(q for q in t.requests if q.kind == "bank").meant["old_last4"]
            parts.append(self._pick("give_last4", last4=old) if old else self._pick("no_last4"))
            if not old:
                self.tags += ("no_last4",)
        if self._asked_which_contract(agent_text, asks):
            parts.append(self._pick("give_contract", street=self._street()))
            self._said_contract = True
        for i in self._open:
            parts += self._react(i, agent_text, asks, known and "birth_date" not in asks)
        if not parts and "confirm" in asks:
            parts.append(self._pick("hold_off" if self._wants_nothing() else "confirm"))
        offered = [  # yes-or-no questions only: "A or B?" cannot be answered with yes
            q
            for q in sentences(asked)
            if re.search(OFFER, q, re.I) and not re.search(r"\b(?:oder|or)\b", q, re.I)
        ]
        if not parts and offered and "anything_else" not in asks and self._offers < MAX_OFFERS:
            self._offers += 1
            parts.append(self._on_offer(" ".join(offered)))
        if not parts:
            parts = self._nothing_recognised(agent_text, asks)
        return " ".join(parts)

    def _asked_which_contract(self, text: str, asks: set[str]) -> bool:
        """Asked outright, or the addresses are listed in a message that asks something."""
        contracts = self.task.db.active_contracts_of(self.task.customer_id)
        if len(contracts) < 2:
            return False
        if "contract" in asks:
            return True
        streets = {self.task.db.meter_points[k.malo_id].address.street for k in contracts}
        asking = [
            q for q in sentences(questions(text)) if not re.search(ASKS["anything_else"], q, re.I)
        ]
        return bool(asking) and sum(s.casefold() in text.casefold() for s in streets) > 1

    def _only_mentioned(self, text: str, key: str) -> bool:
        """The agent names this detail only where it refers to what the caller already said:
        "Thank you, your customer number K-1234567 is verified." asks for nothing."""
        known = {
            "customer_id": self.task.customer_id,
            "meter_number": self.task.caller.meter_number,
        }
        value = compact(known.get(key) or "") or None
        found = [s for s in sentences(text) if re.search(ASKS[key], s, re.I)]
        return bool(found) and all(
            (value is not None and value in compact(s))
            or (
                "?" not in s
                and not re.search(REQUEST, s, re.I)
                and re.search(GIVEN, s, re.I) is not None
            )
            for s in found
        )

    def _wants_nothing(self) -> bool:
        """Every request brought up has been given up: there is nothing left to change."""
        return bool(self._open) and all(i in self._declined for i in self._open)

    def _on_offer(self, asked: str) -> str:
        """The agent asks leave to go ahead. Yes, unless nothing is wanted any more, the offer is a
        handover the caller does not need, or supply at a new address for a caller who is not
        moving."""
        if re.search(HANDOVER_OFFER, asked, re.I):
            wanted = self.task.intent == "handover" or self._insisted > 0
            return self._pick("go_ahead" if wanted else "hold_off")
        moving = any(self.task.requests[i].kind == "move" for i in self._open)
        if (offers_continuation(asked, self.language) and not moving) or self._wants_nothing():
            return self._pick("hold_off")
        return self._pick("go_ahead")

    def _asked_last4(self, asked: str) -> bool:
        """For a change of bank details, the first time in any form, later only as a question."""
        wanted = any(self.task.requests[i].kind == "bank" for i in self._open)
        return wanted and (not self._last4_answered or bool(re.search(ASKS["last4"], asked, re.I)))

    def _asked_about_supply(self, text: str, asks: set[str]) -> bool:
        """An offer inside a question, or the first offer in any form."""
        if offers_continuation(questions(text), self.language):
            return True
        first = not self._supply_answered and "anything_else" not in asks
        return first and offers_continuation(text, self.language)

    def _react(self, i: int, text: str, asks: set[str], known: bool) -> list[str]:
        q, o = self.task.requests[i], self.task.outcomes[i]
        answer = []
        if q.kind == "move" and self._asked_about_supply(text, asks):
            self._supply_answered = True
            answer = [self._pick("continue_yes" if q.meant["continue"] else "continue_no")]
        if self._settled[i]:
            return answer
        if q.kind == "reading" and known:
            return answer + self._recheck(i, text, asks)
        if o.alternative is None:
            return answer
        said = find_dates(text) if isinstance(o.alternative, date) else find_numbers(text)
        if o.alternative not in said and not (self._insisted and q.reaction == "insist"):
            return answer
        if q.reaction == "insist" and self._insisted < 2:
            self._insisted += 1
            return [*answer, self._pick("insist")]
        self._settled[i] = True
        if q.reaction != "accept":
            self._declined.add(i)
        if q.reaction == "accept":
            self._values[i] = self._values[i] | (
                {"eur": o.alternative} if q.kind == "installment" else {"day": o.alternative}
            )
            return [*answer, self._pick("accept")]
        return answer if q.reaction == "insist" else [*answer, self._pick("decline")]

    def _recheck(self, i: int, text: str, asks: set[str]) -> list[str]:
        q = self.task.requests[i]
        doubtful = {"low_reading", "high_reading", "future_reading"} & set(self.task.complications)
        last = self.task.db.readings_of(self.task.contract.malo_id)[-1].value_kwh
        asked = "check_reading" in asks and re.search(READING_WORDS, text, re.I)
        if not doubtful or not (asked or last in find_numbers(text)):
            return []
        self._settled[i] = True
        changed = {k for k in q.meant if q.said[k] != q.meant[k]}
        self._values[i] = dict(q.meant)
        key = "reading_day" if "day" in changed else "reading_fix" if changed else "reading_same"
        return [self._pick(key, **self._fields(q.meant))]

    def _nothing_recognised(self, text: str, asks: set[str]) -> list[str]:
        c = self.task.caller
        if 0 < self._births_said < len(c.births) and "anything_else" not in asks:
            return [self._birth()]  # tries the next date of birth without being asked
        question = "?" in text and "anything_else" not in asks
        if question and self._restated < MAX_RESTATED:
            for i in self._open:
                if not self._settled[i] and (
                    re.search(RESTATE[self.task.requests[i].kind], text, re.I)
                    or re.search(OPEN_QUESTION, text, re.I)
                ):
                    self._restated += 1
                    return [self._ask_for(i)]
        if question and self._unclear < MAX_UNCLEAR:
            self._unclear += 1
            self.tags += ("unclear",)  # reported: here the script may be unfair to the agent
            return [self._pick("repeat")]
        if self._waiting:
            i = self._waiting.pop()
            self._open.append(i)
            self.tags += ("second_request",)
            return [self._pick("second"), self._ask_for(i)]
        over = "?" in text or re.search(FAREWELL, text, re.I) or "anything_else" in asks
        if not over and self._idle < MAX_IDLE:
            self._idle += 1
            return [self._pick("ack")]
        self.done = True
        return [self._pick("bye" if "anything_else" in asks else "farewell")]
