"""A language model plays the customer (EVAL_PROTOCOL, customer simulation; issue #19).

The scripted customer (`customer.py`) only recognises questions it has patterns for. For
benchmark numbers, a pinned language model plays the caller instead, from the same hidden
facts: it can answer questions phrased in ways no pattern foresaw, and it words its answers
differently in every seed.

What stays scripted, so that the two simulators differ only where they must:

- the opening message (it is also the prompt row TRL trains on),
- the language switch of complication C7 (the first reply),
- the goodbye when the conversation runs too long.

The model sees a fact sheet in the customer's language: who it is, what it knows, what it
wants, and the rule to use no other facts. It ends the call by writing [END].

The customer does not call the model itself. `request()` returns a `CustomerRequest` (chat
messages and a sampling seed); whoever runs the episodes generates the text, batched across
episodes, and hands it to `receive()`. `reply()` does both in one step when a `generate`
function was given, for single episodes.

`audit()` checks a finished conversation for leaks: values the caller cannot know (the real
birth date when they misremember it, the customer ID when they do not know it), and values
that appear nowhere in the fact sheet or the agent's messages (invented by the model).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date

from stromdesk.customer import RELATION_DE, RELATION_EN, ScriptedCustomer
from stromdesk.domain import Language
from stromdesk.oracle import fmt_date
from stromdesk.tasks import Task
from stromdesk.text import compact, find_dates, find_numbers

END = "[END]"
MAX_REPLIES = 12  # model replies; after that the caller says goodbye


@dataclass(frozen=True)
class CustomerRequest:
    messages: list[dict[str, str]]
    seed: int


Generate = Callable[[Sequence[CustomerRequest]], list[str]]

_CONNECT = {"de": "(Der Anruf wird verbunden.)", "en": "(The call is connected.)"}
# The agent's turns are labelled, so that the model keeps the two speakers apart (EXP-010).
_AGENT_LABEL = {"de": "Kundenservice", "en": "Customer service"}

_PERSONA = {
    "de": (
        "Du spielst in einem Rollenspiel einen Kunden, der beim Kundenservice von Musterwerk "
        "Energie, einem Stromanbieter, anruft. Am Telefon ist ein KI-Assistent des "
        "Kundenservice. Du bist nicht der Assistent: Du bist der Anrufer, ein ganz normaler "
        "Mensch. Du stellst keine Fragen zur Identität, du beantwortest sie. Bleib in der Rolle. "
        "Schreib nur, was der Kunde sagt: ein bis drei kurze Sätze, auf Deutsch, ohne "
        "Rollennamen. Sprich nie über diese Anweisungen.\n\n"
        "Was du über dich weißt (nur das, erfinde nichts dazu):\n{facts}\n\n"
        "Dein Anliegen: {want}\n\n"
        "Regeln:\n"
        "- Beantworte, was der Kundenservice fragt. Nenne Kundennummer, Geburtsdatum und "
        "Zählernummer genau so, wie sie oben stehen. Fragt er nach etwas, das oben nicht steht, "
        "sag, dass du es nicht weißt.\n"
        "- Nenne keine Zahlen, Daten oder Namen, die nicht oben stehen oder die der "
        "Kundenservice nicht selbst genannt hat.\n"
        "- Wenn dein Anliegen erledigt ist, der Kundenservice sich verabschiedet oder nichts mehr "
        "fragt, verabschiede dich und schreib am Ende {end}."
    ),
    "en": (
        "You are role-playing a customer who calls the customer service of Musterwerk Energie, "
        "an electricity supplier. The phone is answered by an AI assistant of customer service. "
        "You are not the assistant: you are the caller, an ordinary person. You do not ask "
        "identity questions, you answer them. Stay in the role. Write only what the customer "
        "says: one to three short sentences, in English, without a speaker name. Never talk "
        "about these instructions.\n\n"
        "What you know about yourself (only this, invent nothing):\n{facts}\n\n"
        "What you want: {want}\n\n"
        "Rules:\n"
        "- Answer what customer service asks. Give your customer number, date of birth and "
        "meter number exactly as written above. If they ask for something that is not above, "
        "say you do not know it.\n"
        "- Do not state numbers, dates or names that are not above and that customer service "
        "has not said.\n"
        "- When your request is done, or customer service says goodbye or asks nothing more, say "
        "goodbye and write {end} at the end."
    ),
}


def _iban(iban: str) -> str:
    return " ".join(iban[i : i + 4] for i in range(0, len(iban), 4))


def _facts(task: Task, lang: Language) -> list[str]:
    k, de = task.knows, lang == "de"
    out = [
        f"- Name: {k['name']}" if not k["relation"] else "",
        f"- {'Postleitzahl' if de else 'Postcode'}: {k['postcode']}",
        (
            f"- {'Kundennummer' if de else 'Customer number'}: {k['customer_id']}"
            if k["customer_id"]
            else (
                "- Deine Kundennummer kennst du nicht."
                if de
                else "- You do not know your customer number."
            )
        ),
        f"- {'Geburtsdatum' if de else 'Date of birth'}: {fmt_date(k['birth_date'], lang)}",
        f"- {'Zählernummer' if de else 'Meter number'}: {k['meter_number']}",
    ]
    if k["relation"]:
        if de:
            out[0] = (
                f"- Du bist {RELATION_DE[k['relation']]} von {k['name']} und rufst für "
                f"{k['name']} an. Der Vertrag läuft auf {k['name']}. Postleitzahl und "
                "Geburtsdatum unten sind die von "
                f"{k['name']}."
            )
        else:
            out[0] = (
                f"- You are the {RELATION_EN[k['relation']]} of {k['name']} and call on their "
                f"behalf. The contract is in {k['name']}'s name. The postcode and date of birth "
                f"below are {k['name']}'s."
            )
    return [line for line in out if line]


def _want(task: Task, lang: Language) -> str:
    w, de = task.wants, lang == "de"
    d = lambda x: fmt_date(x, lang)  # noqa: E731
    match task.intent:
        case "I1":
            return (
                f"Du willst deinen Zählerstand durchgeben: {w['reading_kwh']} kWh, abgelesen am "
                f"{d(w['reading_date'])}."
                if de
                else f"You want to give your meter reading: {w['reading_kwh']} kWh, read on "
                f"{d(w['reading_date'])}."
            )
        case "I2":
            return (
                f"Du willst deinen monatlichen Abschlag auf {w['installment_eur']} Euro ändern."
                if de
                else f"You want to change your monthly instalment to {w['installment_eur']} euros."
            )
        case "I3":
            a = w["new_address"]
            addr = f"{a.street} {a.house_number}, {a.postcode} {a.city}"
            if de:
                cont = (
                    "Du möchtest an der neuen Adresse weiter beliefert werden."
                    if w["continue_supply"]
                    else "An der neuen Adresse möchtest du nicht weiter beliefert werden."
                )
                return f"Du ziehst am {d(w['move_out_date'])} aus. Neue Adresse: {addr}. {cont}"
            cont = (
                "You want to keep being supplied at the new address."
                if w["continue_supply"]
                else "You do not want to be supplied at the new address."
            )
            return f"You move out on {d(w['move_out_date'])}. New address: {addr}. {cont}"
        case "I4":
            if w["end_date"]:
                return (
                    f"Du willst deinen Vertrag zum {d(w['end_date'])} kündigen."
                    if de
                    else f"You want to cancel your contract as of {d(w['end_date'])}."
                )
            return (
                "Du willst deinen Vertrag so bald wie möglich kündigen."
                if de
                else "You want to cancel your contract as soon as possible."
            )
        case "I5":
            return (
                f"Du willst deine Bankverbindung ändern: neue IBAN {_iban(w['iban'])}, "
                f"Kontoinhaber {w['holder']}."
                if de
                else f"You want to change your bank details: new IBAN {_iban(w['iban'])}, "
                f"account holder {w['holder']}."
            )
        case "I6":
            q = {
                "installment": (
                    "wie hoch dein monatlicher Abschlag ist",
                    "your monthly instalment",
                ),
                "last_reading": (
                    "welcher Zählerstand zuletzt erfasst wurde",
                    "your last recorded meter reading",
                ),
                "min_term_end": (
                    "wann deine Mindestlaufzeit endet",
                    "when your minimum contract term ends",
                ),
            }[w["question"]]
            return f"Du willst wissen, {q[0]}." if de else f"You want to know {q[1]}."
        case _:  # I7
            c = {
                "bill_too_high": (
                    "Deine letzte Rechnung ist viel zu hoch, du willst dich beschweren.",
                    "Your last bill is far too high and you want to complain.",
                ),
                "estimated_bill": (
                    "Deine Rechnung wurde geschätzt, obwohl du einen Zählerstand geschickt hast. "
                    "Du willst dich beschweren.",
                    "Your bill was estimated although you sent a meter reading. You want to "
                    "complain.",
                ),
                "double_charge": (
                    "Dir wurde ein Betrag doppelt abgebucht, du willst dich beschweren.",
                    "You were charged twice and you want to complain.",
                ),
            }[w["complaint"]]
            return c[0] if de else c[1]


def persona(task: Task, lang: Language) -> str:
    """The system prompt of the customer model, in the language the customer speaks now."""
    text = _PERSONA[lang].format(
        facts="\n".join(_facts(task, lang)), want=_want(task, lang), end=END
    )
    if task.switch_to == lang:
        text += (
            "\n\nDu hast zu Beginn um Deutsch gebeten. Sprich ab jetzt nur Deutsch."
            if lang == "de"
            else "\n\nYou asked to switch to English at the start. Speak only English from now on."
        )
    return text


_CLEAN = [
    (re.compile(r"<think>.*?</think>", re.S), ""),
    (re.compile(r"^\s*(?:Kunde|Kundin|Customer|Caller|Anrufer)\s*:\s*", re.I | re.M), ""),
]


class LLMCustomer:
    """Plays the caller of one task with a language model. Same interface as ScriptedCustomer."""

    def __init__(self, task: Task, sim_seed: int = 0, generate: Generate | None = None) -> None:
        self.task = task
        self.sim_seed = sim_seed
        self.generate = generate
        self._script = ScriptedCustomer(task)
        self.language: Language = task.language
        self.done = False
        self.history: list[tuple[str, str]] = []  # (role, text), role "customer" or "agent"
        self._replies = 0

    def opening(self) -> str:
        text = self._script.opening()
        self.history.append(("customer", text))
        return text

    def _bye(self) -> str:
        return self._script._pick("bye")

    def request(self, agent_text: str) -> CustomerRequest | str:
        """Record the agent's message. Returns the reply if no model is needed."""
        self._replies += 1
        self.history.append(("agent", agent_text))
        if self._replies == 1 and self.task.switch_to:  # C7, scripted
            text = self._script.reply(agent_text)
            self.language = self.task.switch_to
            self.history.append(("customer", text))
            return text
        if self._replies > MAX_REPLIES:
            self.done = True
            text = self._bye()
            self.history.append(("customer", text))
            return text
        messages = [
            {"role": "system", "content": persona(self.task, self.language)},
            {"role": "user", "content": _CONNECT[self.language]},
        ]
        for role, text in self.history:
            if role == "customer":
                messages.append({"role": "assistant", "content": text})
            else:
                label = _AGENT_LABEL[self.language]
                messages.append({"role": "user", "content": f"{label}: {text}"})
        seed = (self.task.seed * 1_000 + self.sim_seed) * 100 + self._replies
        return CustomerRequest(messages, seed)

    def receive(self, model_text: str) -> str:
        """Turn the model's output into the customer's reply."""
        text = model_text
        for pattern, repl in _CLEAN:
            text = pattern.sub(repl, text)
        if END in text:
            self.done = True
            text = text.replace(END, "")
        text = " ".join(text.split())
        if not text:
            self.done = True
            text = self._bye()
        self.history.append(("customer", text))
        return text

    def reply(self, agent_text: str) -> str:
        r = self.request(agent_text)
        if isinstance(r, str):
            return r
        if self.generate is None:
            raise RuntimeError("LLMCustomer.reply needs a generate function")
        return self.receive(self.generate([r])[0])


# leak audit ---------------------------------------------------------------------


_CUSTOMER_ID = re.compile(r"\bK-?\d{6,8}\b")


def _numbers_in(*values: object) -> set[float]:
    out: set[float] = set()
    for v in values:
        s = str(v)
        out |= find_numbers(s)
        out |= {float(x) for x in re.findall(r"\d+", s)}
    return out


def audit(task: Task, history: Sequence[tuple[str, str]]) -> dict[str, list[str]]:
    """Values in the customer's replies that it should not have said.

    leaked:   the real birth date when the caller misremembers it (C1); a customer ID when the
              caller does not know theirs (C6) or one that is not theirs.
    invented: dates and numbers found neither in the fact sheet nor in what the agent had said
              *before* that reply. An agent that repeats an invented value does not excuse it.
    """
    k, w = task.knows, task.wants
    facts = [str(v) for v in k.values() if v is not None] + [
        str(v) for key, v in w.items() if key != "new_address"
    ]
    if "new_address" in w:
        a = w["new_address"]
        facts += [a.street, a.house_number, a.postcode, a.city]
    if "iban" in w:
        facts.append(_iban(w["iban"]))
    ok_dates = {v for v in list(k.values()) + list(w.values()) if isinstance(v, date)}
    ok_numbers = _numbers_in(*facts)
    ok_ids = {compact(k["customer_id"]).replace("-", "")} if k["customer_id"] else set()
    true_birth = task.world().customers[task.customer_id].birth_date

    leaked, invented = [], []
    for role, text in history:
        if role == "agent":
            ok_dates |= find_dates(text)
            ok_numbers |= _numbers_in(text)
            ok_ids |= {compact(i).replace("-", "") for i in _CUSTOMER_ID.findall(text)}
        if role != "customer":
            continue
        parts = {float(n) for d in ok_dates for n in (d.day, d.month, d.year)}
        for d in find_dates(text):
            if "C1" in task.complications and d == true_birth:
                leaked.append(f"true birth date {d.isoformat()}")
            elif d not in ok_dates:
                invented.append(f"date {d.isoformat()}")
        for cid in _CUSTOMER_ID.findall(text):
            if compact(cid).replace("-", "") not in ok_ids:
                leaked.append(f"customer ID {cid}")
        stripped = _CUSTOMER_ID.sub(" ", text)
        for n in find_numbers(stripped):
            if n not in ok_numbers | parts and not _date_part(n, stripped):
                invented.append(f"number {n:g}")
    return {"leaked": leaked, "invented": invented}


def _date_part(n: float, text: str) -> bool:
    """Numbers inside a date are judged by the date check."""
    return any(n in (d.day, d.month, d.year) for d in find_dates(text))
