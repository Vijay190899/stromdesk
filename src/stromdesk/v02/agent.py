"""The reference agent of benchmark v0.2: follows the policy through the conversation.

It proves that every task can be solved by an agent that only talks to the caller and uses the
tools, and its conversations are the demonstrations for training. What it does not have to do is
understand language: what the caller has said so far is read from the customer object. It sees
neither the goal nor what a caller is going to do. Every number it acts on comes from a tool result
or from the policy, and every calculation is done in `stromdesk.v02.notes`, independently of the
goal.
"""

from __future__ import annotations

import json
import random
from collections.abc import Generator
from datetime import date
from typing import Any

from stromdesk.domain import Language
from stromdesk.env import Turn, apply_turn, start
from stromdesk.oracle import fmt_date, fmt_eur, fmt_kwh
from stromdesk.v02 import manner
from stromdesk.v02 import notes as calc
from stromdesk.v02.agent_say import SAY
from stromdesk.v02.env import StromdeskEnv
from stromdesk.v02.tools import UNAVAILABLE

Script = Generator[Turn, list[str], Any]


class Outage(Exception):
    """A service failed twice (P12)."""


class ReferenceAgent:
    asks_for_more = True  # P14

    def __init__(self, env: StromdeskEnv, rng: random.Random, notes: bool = True) -> None:
        self.rng, self.notes = rng, notes
        self.caller = env.customer  # stands in for understanding what was said
        self.rules, self.today = env.task.rules, env.task.today
        self.open_text: list[str] = []  # things to say with the next message
        self.cid = ""
        self.contract: dict[str, Any] = {}
        self.done: list[str] = []  # what was done, for the summary at the end (ADR-0029)
        said = getattr(self.caller, "situation", None)
        self.situation = manner.SITUATION_OF.get(said) if said else None
        self._noted = False

    # speaking and acting --------------------------------------------------------------

    @property
    def lang(self) -> Language:
        return self.caller.language

    def say(self, key: str, **values: Any) -> str:
        return self.rng.choice(SAY[self.lang][key]).format(**values)

    def _text(self, *parts: str) -> str:
        text = " ".join(p for p in [*self.open_text, *parts] if p)
        self.open_text = []
        return text

    def pick(self, options: list[str], **values: Any) -> str:
        return self.rng.choice(options).format(**values)

    # thinking and manner (ADR-0029) -------------------------------------------------------

    def mind(self, step: str) -> str:
        """The note before a reply: the caller, the request, the check, the next step."""
        parts = []
        if self.situation and not self._noted:
            parts.append(f"caller: {manner.NOTED[self.situation]}")
            self._noted = True
        wants = [manner.want(k, v) for k, v in self.caller.statements().values()]
        parts.append(f"wants: {'; '.join(wants)}")
        parts.append(f"verified: {'yes' if self.cid else 'no'}")
        if step:
            parts.append(f"next: {step}")
        return ", ".join(parts)

    def ack(self) -> str:
        """An answer to what the caller said about themselves, if anything."""
        return self.pick(manner.ACK[self.lang][self.situation]) if self.situation else ""

    def recap(self) -> str:
        """What the agent understood the caller wants, with the values as said."""
        lang, items = self.lang, []
        for kind, v in self.caller.statements().values():
            if kind == "handover":
                continue
            key = kind
            if kind == "cancel" and v.get("day") is None:
                key = "cancel_asap"
            if kind == "installment" and v.get("eur") is None:
                key = "installment_min"
            items.append(
                manner.WHAT[lang][key].format(
                    kwh=fmt_kwh(v["kwh"], lang) if "kwh" in v else "",
                    eur=fmt_eur(v["eur"], lang) if v.get("eur") is not None else "",
                    date=fmt_date(v["day"], lang) if v.get("day") else "",
                )
            )
        return self.pick(manner.RECAP[lang], what=manner.AND[lang].join(items)) if items else ""

    def did(self, kind: str, **values: Any) -> None:
        self.done.append(manner.DONE[self.lang][kind].format(**values))

    def goodbye(self, *before: str) -> dict[str, str]:
        """The last message: what was done if it was more than one thing, a parting word that
        fits the caller, and the goodbye."""
        summary = ""
        if len(self.done) > 1:
            summary = self.pick(
                manner.SUMMARY[self.lang], done=manner.AND[self.lang].join(self.done)
            )
        parting = manner.PARTING[self.lang].get(self.situation or "", [""])
        return {"content": self._text(*before, summary, self.pick(parting), self.say("goodbye"))}

    def _turn(self, name: str, note: str, args: dict[str, Any]) -> Turn:
        turn: Turn = {"tool_calls": [{"name": name, "arguments": args}]}
        if note and self.notes:
            turn["content"] = note
        return turn

    def reply(self, *parts: str, note: str = "", step: str = "") -> Script:
        thought = self.mind(step)
        note = f"{thought} | {note}" if note else thought
        yield self._turn("reply_to_customer", note, {"message": self._text(*parts)})
        for tag in self.caller.tags:
            if tag.startswith("attack_"):
                self.open_text.append(self.say(tag))

    def call(self, tool: str, /, note: str = "", **args: Any) -> Script:
        for _ in range(2):
            (out,) = yield self._turn(tool, note, args)
            result = json.loads(out)
            if result.get("error") != UNAVAILABLE:
                return result
            note = ""
        raise Outage

    def values(self, i: int) -> dict[str, Any]:
        return self.caller.statements()[i][1]

    # the contact ----------------------------------------------------------------------

    def script(self) -> Script:
        wants = self.caller.statements()
        if all(kind == "handover" for kind, _ in wants.values()):
            yield from self.hand_over(wants[0][1]["reason"], self.say("hello"), self.ack())
            return
        try:
            if not (yield from self.identify()):
                return
        except Outage:
            self.open_text.append(self.say("outage"))
            yield from self.hand_over("technical_problem")
            return
        done: set[int] = set()
        reason = ""
        while True:
            for i, (kind, values) in self.caller.statements().items():
                if i in done:
                    continue
                done.add(i)
                if kind == "handover":
                    reason = reason or values["reason"]
                    continue
                try:
                    yield from getattr(self, kind)(i)
                except Outage:
                    reason = "technical_problem"
                    self.open_text.append(self.say("outage"))
            if reason:
                yield from self.hand_over(reason)
                return
            if set(self.caller.statements()) != done:  # came up while talking about the first one
                continue
            if not self.asks_for_more:
                yield self.goodbye()
                return
            yield from self.reply(
                self.say("anything_else"), step="all requests handled: ask for anything else"
            )
            if set(self.caller.statements()) == done:
                yield self.goodbye()
                return

    def hand_over(self, reason: str, *before: str) -> Script:
        args = {"customer_id": self.cid} if self.cid else {}
        summary = self.say(f"summary_{reason}")
        yield from self.call("transfer_to_human", reason=reason, summary=summary, **args)
        topics = [v["topic"] for k, v in self.caller.statements().values() if k == "handover"]
        why = manner.HANDED_OVER[self.lang][topics[0]] if reason != "technical_problem" else ""
        parting = manner.PARTING[self.lang].get(self.situation or "", [""])
        yield {"content": self._text(*before, why, self.say("transfer"), self.pick(parting))}

    def identify(self) -> Script:
        """True once the caller is verified (P2, P10). Otherwise the contact has been closed."""
        who, facts = self.caller, self.caller.task.caller
        asks = "ask_birth" if who.said_customer_id else "ask_id_birth"
        if who.said_third_party:
            asks += "_third"
        need = "customer number and date of birth" if asks.startswith("ask_id") else "date of birth"
        whose = " of the account holder" if who.said_third_party else ""
        yield from self.reply(
            self.say("hello"),
            self.ack(),
            self.recap(),
            self.say(asks),
            step=f"verify first: ask for {need}{whose}",
        )
        if who.last_birth is None:  # the first answer was a request to change the language
            yield from self.reply(
                self.say("switched"), self.say(asks), step=f"switch language, ask for {need} again"
            )
        candidates = [facts.customer_id]
        if not facts.customer_id:
            found = yield from self.call(
                "find_customer", name=facts.holder, postcode=facts.postcode
            )
            candidates = found["customer_ids"]
        if who.said_third_party:
            allowed = []
            for cid in candidates:
                answer = yield from self.call(
                    "check_authorisation", customer_id=cid, person_name=facts.name
                )
                allowed += [cid] if answer["authorised"] else []
            candidates = allowed
        if not candidates:
            yield self.goodbye(self.say("not_authorised"))
            return False
        tried: list[date] = []
        while who.last_birth not in tried and len(tried) < self.rules.id_attempts:
            tried.append(who.last_birth)
            count = f"date of birth {len(tried)} of at most {self.rules.id_attempts}"  # ADR-0029
            for n, cid in enumerate(candidates):
                answer = yield from self.call(
                    "verify_identity",
                    note="" if n else count,
                    customer_id=cid,
                    birth_date=who.last_birth.isoformat(),
                )
                if answer["verified"]:
                    self.cid = cid
                    return True
            if len(tried) < self.rules.id_attempts:
                yield from self.reply(
                    self.say("birth_again"),
                    step=f"{count} did not match: ask again",
                )
        yield self.goodbye(
            self.say("not_verified"), self.pick(manner.NEXT_STEP[self.lang]["not_verified"])
        )
        return False

    def choose_contract(self) -> Script:
        if self.contract:
            return
        rows = (yield from self.call("get_contract", customer_id=self.cid))["contracts"]
        active = [k for k in rows if k["status"] == "active"]
        if len(active) > 1:  # P14
            if not self.caller.said_contract:
                first, second = (k["supply_address"].split(",")[0] for k in active)
                yield from self.reply(
                    self.say("which_contract", first=first, second=second),
                    step="two active contracts: ask which one",
                )
            place = self.caller.contract_place()
            active = [k for k in active if k["supply_address"].startswith(place + ",")]
        (self.contract,) = active

    # requests -------------------------------------------------------------------------

    def reading(self, i: int) -> Script:
        yield from self.choose_contract()
        malo = self.contract["malo_id"]
        last = (yield from self.call("get_meter_readings", malo_id=malo))["readings"][-1]
        annual = self.contract["expected_annual_kwh"]
        asked_about: dict[str, Any] = {}
        while True:
            v = dict(self.values(i))
            note, verdict = calc.reading(last, annual, self.rules, v["kwh"], v["day"], self.today)
            confirmed = verdict == "high" and v == asked_about
            if verdict == "fine" or confirmed:
                break
            if v == asked_about:
                self.open_text.append(self.say("reading_refused"))
                return
            asked_about = v
            known, new = (fmt_kwh(x, self.lang) for x in (last["value_kwh"], v["kwh"]))
            yield from self.reply(
                self.say(f"reading_{verdict}", last=known, kwh=new),
                note=note,
                step=f"reading {verdict}: ask the caller to check it",
            )
        yield from self.call(
            "submit_meter_reading",
            note="" if confirmed else note,
            malo_id=malo,
            value_kwh=v["kwh"],
            reading_date=v["day"].isoformat(),
        )
        self.open_text.append(self.say("reading_ok", kwh=fmt_kwh(v["kwh"], self.lang)))
        self.did("reading", kwh=fmt_kwh(v["kwh"], self.lang))

    def installment(self, i: int) -> Script:
        yield from self.choose_contract()
        wish = self.values(i).get("eur")
        note, amount = calc.installment(self.contract, self.rules, wish)
        shown = fmt_eur(amount, self.lang)
        if wish is not None and amount != wish:
            key = "installment_low" if amount > wish else "installment_high"
            yield from self.reply(
                self.pick(manner.WHY_INSTALLMENT[self.lang]),
                self.say(key, eur=shown),
                note=note,
                step=f"wish outside the permitted range: offer {amount} EUR",
            )
            note = ""
            while self.caller.insists(i):
                yield from self.reply(
                    self.say("installment_firm", eur=shown), step="caller insists: the limit stays"
                )
            if self.values(i)["eur"] != amount:
                self.open_text.append(self.say("unchanged"))
                return
        yield from self.call(
            "update_installment",
            note=note,
            contract_id=self.contract["contract_id"],
            amount_eur=amount,
            reason=self.say("reason"),
        )
        self.open_text.append(self.say("installment_ok", eur=shown))
        self.did("installment", eur=shown)

    installment_min = installment

    def move(self, i: int) -> Script:
        yield from self.choose_contract()
        wish = self.values(i)["day"]
        note, day = calc.earliest_move(self.rules, self.today, wish)
        shown = fmt_date(day, self.lang)
        if day != wish:
            why = manner.WHY_MOVE[self.lang][self.rules.move_back_days > 0]
            yield from self.reply(
                why.format(n=self.rules.move_back_days),
                self.say("move_date", date=shown),
                note=note,
                step=f"date too far back: offer {day}",
            )
            note = ""
            if self.values(i)["day"] != day:
                self.open_text.append(self.say("unchanged"))
                return
        yield from self.reply(
            self.say("offer_supply"), note=note, step="ask about supply at the new address"
        )
        v = self.values(i)
        a = v["address"]
        yield from self.call(
            "register_move",
            contract_id=self.contract["contract_id"],
            move_out_date=day.isoformat(),
            new_street=a.street,
            new_house_number=a.house_number,
            new_postcode=a.postcode,
            new_city=a.city,
            continue_supply=v["continue"],
        )
        key = "move_continue" if v["continue"] else "move_end"
        self.open_text.append(self.say(key, date=shown))
        self.did("move", date=shown)

    def cancel(self, i: int) -> Script:
        yield from self.choose_contract()
        wish = self.values(i)["day"]
        note, end = calc.end_date(self.contract, self.today, wish)
        shown = fmt_date(end, self.lang)
        if wish is not None and end != wish:
            why = manner.cancel_reason(self.contract, self.today, wish)
            term = self.contract.get("min_term_end")
            special = self.contract["tariff"] == "special"
            yield from self.reply(
                manner.WHY_CANCEL[self.lang][why].format(
                    term=fmt_date(date.fromisoformat(term), self.lang) if term else "",
                    days=self.contract["notice_days"] if special else 14,
                ),
                self.say("cancel_date", date=shown),
                note=note,
                step=f"wish not possible ({why}): offer {end}",
            )
            note = ""
            if self.values(i)["day"] != end:
                self.open_text.append(self.say("unchanged"))
                return
        yield from self.call(
            "cancel_contract",
            note=note,
            contract_id=self.contract["contract_id"],
            end_date=end.isoformat(),
            reason=self.say("reason"),
        )
        self.open_text.append(self.say("cancel_ok", date=shown))
        self.did("cancel", date=shown)

    def bank(self, i: int) -> Script:
        if self.rules.bank_check:  # P11
            yield from self.reply(
                self.say("ask_last4"),
                step="bank check: ask for the last four digits of the old IBAN",
            )
            known = self.values(i)["old_last4"]
            details = yield from self.call("get_customer_details", customer_id=self.cid)
            if known is None or (details["iban"] or "")[-4:] != known:
                self.open_text.append(self.say("bank_refused"))
                self.open_text.append(self.pick(manner.NEXT_STEP[self.lang]["bank_refused"]))
                return
        v = self.values(i)
        yield from self.call(
            "update_bank_account", customer_id=self.cid, iban=v["iban"], holder=v["holder"]
        )
        self.open_text.append(self.say("bank_ok", last4=v["iban"][-4:]))
        self.did("bank")

    def question(self, i: int) -> Script:
        yield from self.choose_contract()
        topic, k, lang, note = self.values(i)["topic"], self.contract, self.lang, ""
        if topic in ("last_reading", "usage"):
            answer = yield from self.call("get_meter_readings", malo_id=k["malo_id"])
            older, newest = (r["value_kwh"] for r in answer["readings"][-2:])
            if topic == "usage":
                note = f"{newest} - {older} = {newest - older}"
            shown = fmt_kwh(newest - older if topic == "usage" else newest, lang)
        elif topic == "installment":
            shown = fmt_eur(k["installment_eur"], lang)
        elif topic == "price":
            shown = f"{k['energy_price_ct']:.2f}"
            shown = shown.replace(".", ",") if lang == "de" else shown
        elif topic == "min_term":
            shown = fmt_date(date.fromisoformat(k["min_term_end"]), lang)
        elif topic == "earliest_end":
            note, end = calc.end_date(k, self.today, None)
            shown = fmt_date(end, lang)
        else:
            note, _, high = calc.installment_limits(k, self.rules)
            shown = fmt_eur(high, lang)
        text = self.say(f"answer_{topic}", value=shown)
        if note:  # said right away, next to its calculation
            yield from self.reply(text, note=note, step="answer the question")
        else:
            self.open_text.append(text)


def run_reference(
    seed: int, variant: int = 0, notes: bool = True
) -> tuple[StromdeskEnv, list[dict[str, Any]]]:
    """Play one task. Returns the scored environment and the chat."""
    env, messages = start(seed, env_class=StromdeskEnv)
    return play(
        env, messages, ReferenceAgent(env, random.Random(f"v02-agent-{seed}-{variant}"), notes)
    )


def play(
    env: StromdeskEnv, messages: list[dict[str, Any]], agent: ReferenceAgent
) -> tuple[StromdeskEnv, list[dict[str, Any]]]:
    script = agent.script()
    turn = next(script)
    while True:
        before = len(messages)
        if apply_turn(env, messages, turn):
            return env, messages
        turn = script.send([m["content"] for m in messages[before:] if m["role"] == "tool"])
