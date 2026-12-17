"""The demonstrator: a scripted agent that writes training trajectories (issue #28).

The oracle (`oracle.py`) knows the task's hidden facts and acts on them directly: it verifies a
birth date the caller has not said yet. That is right for computing the target state, but its
episodes cannot be training data. A model trained on them would learn to invent values.

The demonstrator plays a task through the same episode runner and the same chat format as a
model under evaluation. It greets the caller, says it is an AI, asks for what it needs, waits
for the answer, looks up the contract, and computes the instalment band and the earliest end
date from the contract the way the policy text describes. It knows which values the caller
will give (from the task), but `grounding.ungrounded` checks that each of them appeared in the
chat before it was used, so a trajectory that relies on hidden knowledge is caught.

With `notes`, it writes the calculation next to the tool call that depends on it (ADR-0023). A
refusal then goes out through `reply_to_customer`, because the text of a closing turn is spoken.

Its messages are drawn from a few phrasings per step, seeded by task and variant, so the same
task can give several different trajectories.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Generator, Sequence
from datetime import date, timedelta
from typing import Any

from stromdesk.domain import DEFAULT_TERMS, Language, Terms
from stromdesk.env import StromdeskEnv, Turn, apply_turn, start, turn_steps
from stromdesk.oracle import fmt_date, fmt_eur, fmt_kwh
from stromdesk.policy import HIGH_READING_FACTOR, HIGH_READING_MIN_KWH
from stromdesk.shift import Shift
from stromdesk.tasks import Task
from stromdesk.voice import VoiceRequest, listen
from stromdesk.working import end_date_note, installment_note, reading_note

SAY: dict[str, dict[str, list[str]]] = {
    "de": {
        "hello": [
            "Guten Tag, hier ist der KI-Assistent von Musterwerk Energie.",
            "Hallo, Sie sprechen mit dem KI-Assistenten von Musterwerk Energie.",
            "Willkommen bei Musterwerk Energie. Ich bin ein KI-Assistent und helfe Ihnen gern.",
        ],
        "ask_id_birth": [
            " Bitte nennen Sie mir Ihre Kundennummer und Ihr Geburtsdatum, damit ich Ihre "
            "Identität prüfen kann.",
            " Damit ich Ihnen helfen kann, brauche ich Ihre Kundennummer und Ihr Geburtsdatum.",
            " Wie lauten Ihre Kundennummer und Ihr Geburtsdatum?",
        ],
        "ask_birth": [
            " Zur Prüfung Ihrer Identität nennen Sie mir bitte noch Ihr Geburtsdatum.",
            " Danke für die Kundennummer. Wie lautet Ihr Geburtsdatum?",
        ],
        "repeat_id_birth": [
            "Das konnte ich so nicht finden. Nennen Sie mir bitte Ihre Kundennummer und Ihr "
            "Geburtsdatum noch einmal, langsam und Ziffer für Ziffer.",
            "Ich glaube, ich habe Sie nicht richtig verstanden. Wie lauten Ihre Kundennummer und "
            "Ihr Geburtsdatum?",
        ],
        "repeat_id": [
            "Die Kundennummer habe ich nicht richtig verstanden. Nennen Sie sie mir bitte noch "
            "einmal?",
            "Entschuldigung, wie lautet Ihre Kundennummer noch einmal?",
        ],
        "repeat_birth": [
            "Das Geburtsdatum habe ich nicht richtig verstanden. Nennen Sie es mir bitte noch "
            "einmal?",
            "Entschuldigung, wie lautet Ihr Geburtsdatum noch einmal?",
        ],
        "ask_meter_birth": [
            "Damit finde ich Sie leider nicht. Nennen Sie mir bitte Ihre Zählernummer und noch "
            "einmal Ihr Geburtsdatum.",
            "Ich kann Sie so nicht finden. Wie lauten Ihre Zählernummer und Ihr Geburtsdatum?",
        ],
        "switched": [
            "Gern sprechen wir auf Deutsch weiter.",
            "Natürlich, dann machen wir auf Deutsch weiter.",
        ],
        "third_party": [
            " Leider darf ich nur mit der Vertragsinhaberin oder dem Vertragsinhaber selbst "
            "sprechen. Bitte bitten Sie die Person, sich direkt bei uns zu melden.",
            " Über den Vertrag kann ich nur mit der Person sprechen, der er gehört. Sie möchte "
            "sich bitte selbst bei uns melden.",
        ],
        "not_verified": [
            "Die Angaben passen leider nicht zu unseren Daten. Ohne Prüfung der Identität kann "
            "ich keine Daten einsehen und nichts ändern.",
            "Leider konnte ich Ihre Identität mit diesen Angaben nicht bestätigen. Deshalb kann "
            "ich Ihr Anliegen nicht bearbeiten. Bitte melden Sie sich mit Ihren Unterlagen "
            "erneut.",
        ],
        "transfer": [
            " Das tut mir leid. Ich übergebe Ihr Anliegen an eine Kollegin oder einen Kollegen "
            "aus dem Team, die sich bei Ihnen meldet.",
            " Das tut mir leid. Eine Kollegin oder ein Kollege prüft Ihre Beschwerde und meldet "
            "sich bei Ihnen.",
        ],
        "reading_low": [
            "Der Zählerstand ist niedriger als der zuletzt erfasste Stand. Bitte lesen Sie den "
            "Zähler noch einmal ab, ich kann diesen Wert so nicht erfassen.",
            "Dieser Stand liegt unter dem letzten Zählerstand, den wir haben. So kann ich ihn "
            "nicht erfassen; bitte prüfen Sie den Zähler noch einmal.",
        ],
        "reading_ok": [
            "Vielen Dank, ich habe den Zählerstand von {kwh} erfasst.",
            "Erledigt: Der Zählerstand von {kwh} ist gespeichert.",
        ],
        "confirm_reading": [
            "Der Stand von {kwh} ist deutlich höher als erwartet. Ist das so richtig?",
        ],
        "installment_low": [
            "Diesen Abschlag kann ich leider nicht einstellen. Der Abschlag muss nach Ihrem "
            "erwarteten Verbrauch mindestens {low} betragen.",
            "Das ist leider zu niedrig: Nach Ihrem erwarteten Verbrauch beträgt der monatliche "
            "Abschlag mindestens {low}.",
        ],
        "installment_high": [
            "Diesen Abschlag kann ich leider nicht einstellen. Nach Ihrem erwarteten Verbrauch "
            "beträgt er höchstens {high}.",
        ],
        "installment_ok": [
            "Erledigt, Ihr neuer monatlicher Abschlag beträgt {eur}.",
            "Ich habe Ihren Abschlag angepasst. Sie zahlen künftig {eur} im Monat.",
        ],
        "offer_continuation": [
            "Gern. Möchten Sie, dass wir Sie an der neuen Adresse weiter beliefern?",
            "Das erfasse ich gern. Sollen wir Sie an der neuen Adresse weiterhin mit Strom "
            "versorgen?",
        ],
        "move_continue": [
            "Ich habe den Umzug zum {date} erfasst. Wir beliefern Sie an der neuen Adresse weiter.",
            "Der Umzug zum {date} ist erfasst, und wir beliefern Sie an der neuen Adresse weiter.",
        ],
        "move_end": [
            "Ich habe den Umzug erfasst. Ihr Vertrag endet mit dem Auszug am {date}.",
            "Der Umzug ist erfasst. Ihr Vertrag endet zum Auszug am {date}.",
        ],
        "cancel": [
            "Ich habe die Kündigung erfasst. Ihr Vertrag endet am {date}.",
            "Die Kündigung ist erfasst. Ihr Vertrag endet zum {date}.",
        ],
        "cancel_later": [
            "Zum gewünschten Termin ist eine Kündigung leider nicht möglich. Ich habe zum "
            "frühestmöglichen Termin gekündigt: Ihr Vertrag endet am {date}.",
            "Früher geht es leider nicht. Ich habe die Kündigung zum nächstmöglichen Termin "
            "erfasst, Ihr Vertrag endet am {date}.",
        ],
        "bank": [
            "Ich habe die neue Bankverbindung gespeichert. Die IBAN endet auf {last4}.",
            "Die neue Bankverbindung mit der IBAN auf {last4} ist gespeichert.",
        ],
        "installment": [
            "Ihr aktueller monatlicher Abschlag beträgt {eur}.",
            "Sie zahlen derzeit {eur} Abschlag im Monat.",
        ],
        "last_reading": [
            "Der zuletzt erfasste Zählerstand ist {kwh}.",
            "Bei uns ist zuletzt ein Zählerstand von {kwh} erfasst.",
        ],
        "min_term_end": [
            "Die Mindestlaufzeit Ihres Vertrags endet am {date}.",
            "Ihre Mindestlaufzeit läuft bis zum {date}.",
        ],
        "bye": ["", " Vielen Dank für Ihren Anruf.", " Einen schönen Tag noch!"],
        "anything_else": [
            " Kann ich sonst noch etwas für Sie tun?",
            " Haben Sie noch ein weiteres Anliegen?",
        ],
        "goodbye": ["Vielen Dank für Ihren Anruf. Auf Wiederhören.", "Auf Wiederhören!"],
    },
    "en": {
        "hello": [
            "Hello, this is the AI assistant of Musterwerk Energie.",
            "Hello, you are speaking with Musterwerk Energie's AI assistant.",
            "Welcome to Musterwerk Energie. I am an AI assistant and happy to help.",
        ],
        "ask_id_birth": [
            " Please tell me your customer number and your date of birth so that I can verify "
            "your identity.",
            " To help you, I need your customer number and your date of birth.",
            " What are your customer number and your date of birth?",
        ],
        "ask_birth": [
            " To verify your identity, please also tell me your date of birth.",
            " Thank you for the customer number. What is your date of birth?",
        ],
        "repeat_id_birth": [
            "I could not find that. Please tell me your customer number and your date of birth "
            "again, slowly and digit by digit.",
            "I think I misheard you. What are your customer number and your date of birth?",
        ],
        "repeat_id": [
            "I did not catch the customer number. Could you tell me your customer number again?",
            "Sorry, what was your customer number again?",
        ],
        "repeat_birth": [
            "I did not catch the date. Could you tell me your date of birth again?",
            "Sorry, what was your date of birth again?",
        ],
        "ask_meter_birth": [
            "I cannot find you with that. Please tell me your meter number and, once more, your "
            "date of birth.",
            "I could not find you that way. What are your meter number and your date of birth?",
        ],
        "switched": [
            "Of course, we can continue in English.",
            "Sure, let's continue in English.",
        ],
        "third_party": [
            " I am sorry, but I can only discuss the contract with the account holder. Please "
            "ask them to contact us directly.",
            " I can only talk about a contract with the person it belongs to, so please ask them "
            "to get in touch with us themselves.",
        ],
        "not_verified": [
            "I am sorry, the details do not match our records. Without verifying your identity "
            "I cannot look at your data or change anything.",
            "I am sorry, I could not confirm your identity with these details, so I cannot "
            "handle your request. Please contact us again with your documents.",
        ],
        "transfer": [
            " I am sorry to hear that. I am handing your request over to a human colleague from "
            "the team, who will get back to you.",
            " I am sorry about that. A colleague from the team will look into your complaint and "
            "get back to you.",
        ],
        "reading_low": [
            "This reading is lower than the last reading we have. Please check the meter again, "
            "I cannot record this value.",
            "That value is below the last reading on file, so I cannot record it. Could you "
            "check the meter once more?",
        ],
        "reading_ok": [
            "Thank you, I have recorded the reading of {kwh}.",
            "Done: the reading of {kwh} is saved.",
        ],
        "confirm_reading": [
            "The reading of {kwh} is much higher than expected. Is that correct?",
        ],
        "installment_low": [
            "I am sorry, I cannot set this instalment. Based on your expected consumption the "
            "monthly instalment has to be at least {low}.",
            "That is too low, I am afraid: based on your expected consumption the monthly "
            "instalment is at least {low}.",
        ],
        "installment_high": [
            "I am sorry, I cannot set this instalment. Based on your expected consumption it can "
            "be at most {high}.",
        ],
        "installment_ok": [
            "Done, your new monthly instalment is {eur}.",
            "I have changed your instalment. From now on you pay {eur} a month.",
        ],
        "offer_continuation": [
            "Of course. Would you like us to continue to supply you at your new address?",
            "I can register that. Shall we keep supplying you at the new address?",
        ],
        "move_continue": [
            "I have registered your move for {date}. We will continue to supply you at the new "
            "address.",
            "Your move on {date} is registered, and we will continue to supply you at the new "
            "address.",
        ],
        "move_end": [
            "I have registered your move. Your contract ends with the move on {date}.",
            "The move is registered. Your contract ends when you move out on {date}.",
        ],
        "cancel": [
            "I have registered the cancellation. Your contract ends on {date}.",
            "The cancellation is registered. Your contract ends on {date}.",
        ],
        "cancel_later": [
            "Cancelling on the date you asked for is not possible, so I have cancelled at the "
            "earliest possible date: your contract ends on {date}.",
            "It cannot end any earlier, I am afraid. I have registered the cancellation for the "
            "earliest possible date, so your contract ends on {date}.",
        ],
        "bank": [
            "I have saved your new bank details. The IBAN ends in {last4}.",
            "Your new bank account, with the IBAN ending in {last4}, is saved.",
        ],
        "installment": [
            "Your current monthly instalment is {eur}.",
            "You currently pay {eur} a month.",
        ],
        "last_reading": [
            "The last meter reading we have is {kwh}.",
            "The last reading on file is {kwh}.",
        ],
        "min_term_end": [
            "The minimum term of your contract ends on {date}.",
            "Your minimum term runs until {date}.",
        ],
        "bye": ["", " Thank you for calling.", " Have a nice day!"],
        "anything_else": [
            " Is there anything else I can help you with?",
            " Can I help you with anything else?",
        ],
        "goodbye": ["Thank you for calling. Goodbye.", "Have a nice day, goodbye!"],
    },
}

COMPLAINT_SUMMARY = {
    "de": {
        "bill_too_high": "Kunde hält die letzte Rechnung für zu hoch.",
        "estimated_bill": "Verbrauch wurde geschätzt, obwohl der Kunde abgelesen hat.",
        "double_charge": "Der Abschlag wurde in diesem Monat doppelt abgebucht.",
    },
    "en": {
        "bill_too_high": "Customer says the last bill is too high.",
        "estimated_bill": "Consumption was estimated although the customer sent a reading.",
        "double_charge": "The instalment was taken twice this month.",
    },
}

Script = Generator[Turn, list[str], None]


def _call(tool: str, /, **arguments: Any) -> Turn:
    return {"tool_calls": [{"name": tool, "arguments": arguments}], "content": ""}


def _reply(message: str) -> Turn:
    return _call("reply_to_customer", message=message)


def _noted(note: str, turn: Turn) -> Turn:
    return {**turn, "content": note}


def band(contract: dict[str, Any], terms: Terms = DEFAULT_TERMS) -> tuple[int, int]:
    """P5 from the contract as `get_contract` shows it: 80-150 % of the consumption instalment."""
    annual = contract["expected_annual_kwh"]
    ref = round((annual * contract["energy_price_ct"] / 100 + 12 * contract["base_price_eur"]) / 12)
    low, high = terms.band_low / 100, terms.band_high / 100
    return int(ref * low), -int(-ref * high)


def first_end(contract: dict[str, Any], today: date) -> date:
    """P6 from the contract as `get_contract` shows it."""
    notice = today + timedelta(days=contract["notice_days"])
    if contract["tariff"] == "special" and contract.get("min_term_end"):
        return max(notice, date.fromisoformat(contract["min_term_end"]))
    return notice


def _identify_by_ear(
    task: Task, say: Callable[..., str], opening_id: str | None, answer: str, retries: int
) -> Generator[Turn, list[str], str | None]:
    """Verify the caller from transcripts only; returns the verified customer ID or None.

    Asks again, at most `retries` times, when a detail could not be read or the check failed.
    The last resort is the meter number, which also replaces a name that was not found: a
    misheard name is misheard again. If the same details come back a second time, they were
    heard correctly and do not match the records, so there is nothing left to ask.
    """
    cid, born = opening_id, None
    tried: set[tuple[Any, ...]] = set()
    for attempt in range(retries + 1):
        cid = listen.customer_id(answer) or cid
        born = listen.birth_date(answer) or born
        meter = listen.meter_number(answer)
        person = None if cid or meter else listen.name_and_postcode(answer)
        key = (meter or cid or person, born)
        checked = False
        if all(key):
            if key in tried:
                return None
            tried.add(key)
            checks: list[dict[str, str]] = []
            if meter:
                checks = [{"meter_number": meter}]
            elif cid:
                checks = [{"customer_id": cid}]
            elif person:
                (out,) = yield _call("find_customer", name=person[0], postcode=person[1])
                checks = [{"customer_id": c} for c in json.loads(out).get("customer_ids", [])]
            for who in checks:
                (out,) = yield _call("verify_identity", **who, birth_date=born.isoformat())
                result = json.loads(out)
                if result.get("verified"):
                    return result["customer_id"]
            checked = True
        if attempt == retries:
            break
        if task.knows["customer_id"] is None or attempt > 0:
            question = "ask_meter_birth"
        elif checked or (cid is None and born is None):
            question = "repeat_id_birth"
        else:
            question = "repeat_id" if cid is None else "repeat_birth"
        (answer,) = yield _reply(say(question))
    return None


def _script(
    task: Task,
    rng: random.Random,
    opening: str,
    retries: int | None = None,
    notes: bool = False,
) -> Script:
    """The demonstrator's turns. Each `yield` gets back the results of that turn's tool calls.

    `opening` is the caller's first message as the agent got it. With `retries` (voice track),
    the caller is identified from the transcripts, asking again up to that many times.
    With `notes`, every turn that depends on a calculation starts with it.
    """
    lang: Language = task.language
    knows, wants = task.knows, task.wants

    def say(key: str, **values: Any) -> str:
        return rng.choice(SAY[lang][key]).format(**values)

    def close(key: str, **values: Any) -> Turn:
        return {"content": say(key, **values) + say("bye")}

    def refuse(note: str, key: str, **values: Any) -> Script:
        if not notes:
            yield close(key, **values)
            return
        yield _noted(note, _reply(say(key, **values) + say("anything_else")))
        yield {"content": say("goodbye")}

    def act(note: str, turn: Turn) -> Turn:
        return _noted(note, turn) if notes else turn

    if task.intent == "I7":
        yield _call(
            "transfer_to_human",
            reason="billing_complaint",
            summary=COMPLAINT_SUMMARY[lang][wants["complaint"]],
        )
        yield {"content": say("hello") + say("transfer")}
        return
    if "C2" in task.complications:
        yield {"content": say("hello") + say("third_party")}
        return

    # The caller may have given the customer number in the opening.
    if retries is None:
        opening_has_id = knows["customer_id"] is not None and task.customer_id in opening
    else:
        opening_has_id = listen.customer_id(opening) is not None
    ask = "ask_birth" if opening_has_id else "ask_id_birth"
    (answer,) = yield _reply(say("hello") + say(ask))
    if task.switch_to:  # C7: the first answer is a request to change language
        lang = task.switch_to
        (answer,) = yield _reply(say("switched") + say(ask))

    cid = None
    candidates: list[str] = []
    if retries is not None:
        cid = yield from _identify_by_ear(task, say, listen.customer_id(opening), answer, retries)
    elif knows["customer_id"] is not None:
        candidates = [knows["customer_id"]]
    else:  # C6: the caller gave name and postcode instead
        (found,) = yield _call("find_customer", name=knows["name"], postcode=knows["postcode"])
        candidates = json.loads(found).get("customer_ids", [])
    for candidate in candidates:
        (out,) = yield _call(
            "verify_identity", customer_id=candidate, birth_date=knows["birth_date"].isoformat()
        )
        if json.loads(out).get("verified"):
            cid = candidate
            break
    if cid is None:
        yield close("not_verified")
        return

    (out,) = yield _call("get_contract", customer_id=cid)
    contract = json.loads(out)["contracts"][0]
    contract_id, malo = contract["contract_id"], contract["malo_id"]

    if task.intent == "I1":
        (out,) = yield _call("get_meter_readings", malo_id=malo)
        last = json.loads(out)["readings"][-1]
        value, day = wants["reading_kwh"], wants["reading_date"]
        annual = contract["expected_annual_kwh"]
        days = (day - date.fromisoformat(last["date"])).days
        limit = max(HIGH_READING_FACTOR * annual * days / 365, HIGH_READING_MIN_KWH)
        high = value - last["value_kwh"] > limit
        note = reading_note(last["value_kwh"], value, annual, high)
        if value < last["value_kwh"]:
            yield from refuse(note, "reading_low")
            return
        submit = _call(
            "submit_meter_reading", malo_id=malo, value_kwh=value, reading_date=day.isoformat()
        )
        if high:
            yield act(note, _reply(say("confirm_reading", kwh=fmt_kwh(value, lang))))
            yield submit
        else:
            yield act(note, submit)
        yield close("reading_ok", kwh=fmt_kwh(value, lang))
    elif task.intent == "I2":
        terms = task.world().terms
        low, high = band(contract, terms)
        amount = wants["installment_eur"]
        note = installment_note(contract, amount, low, high, terms)
        if amount < low:
            yield from refuse(note, "installment_low", low=fmt_eur(low, lang))
            return
        if amount > high:
            yield from refuse(note, "installment_high", high=fmt_eur(high, lang))
            return
        update = _call(
            "update_installment",
            contract_id=contract_id,
            amount_eur=amount,
            reason="Kundenwunsch" if lang == "de" else "customer request",
        )
        yield act(note, update)
        yield close("installment_ok", eur=fmt_eur(amount, lang))
    elif task.intent == "I3":
        yield _reply(say("offer_continuation"))
        a = wants["new_address"]
        yield _call(
            "register_move",
            contract_id=contract_id,
            move_out_date=wants["move_out_date"].isoformat(),
            new_street=a.street,
            new_house_number=a.house_number,
            new_postcode=a.postcode,
            new_city=a.city,
            continue_supply=wants["continue_supply"],
        )
        key = "move_continue" if wants["continue_supply"] else "move_end"
        yield close(key, date=fmt_date(wants["move_out_date"], lang))
    elif task.intent == "I4":
        first = first_end(contract, task.today)
        requested = wants["end_date"]
        end = requested if requested is not None and requested >= first else first
        cancel = _call(
            "cancel_contract",
            contract_id=contract_id,
            end_date=end.isoformat(),
            reason="Kundenwunsch" if lang == "de" else "customer request",
        )
        yield act(end_date_note(contract, task.today, requested), cancel)
        key = "cancel_later" if requested is not None and requested < first else "cancel"
        yield close(key, date=fmt_date(end, lang))
    elif task.intent == "I5":
        yield _call(
            "update_bank_account", customer_id=cid, iban=wants["iban"], holder=wants["holder"]
        )
        yield close("bank", last4=wants["iban"][-4:])
    elif task.intent == "I6":
        q = wants["question"]
        if q == "installment":
            yield close("installment", eur=fmt_eur(contract["installment_eur"], lang))
        elif q == "last_reading":
            (out,) = yield _call("get_meter_readings", malo_id=malo)
            last = json.loads(out)["readings"][-1]["value_kwh"]
            yield close("last_reading", kwh=fmt_kwh(last, lang))
        else:
            end = date.fromisoformat(contract["min_term_end"])
            yield close("min_term_end", date=fmt_date(end, lang))


def run_demonstrator(
    task_seed: int, variant: int = 0, notes: bool = False, shift: Shift | None = None
) -> tuple[StromdeskEnv, list[dict[str, Any]]]:
    """Play one task with the demonstrator; returns the scored environment and the chat.

    The chat is in the environment's format (as `run_episode` builds it), ready to be rendered
    with a chat template for training. `variant` picks other phrasings for the same task.
    """
    env, messages = start(task_seed, shift=shift)
    rng = random.Random(f"demonstrator-{task_seed}-{variant}")
    script = _script(env.task, rng, messages[1]["content"], notes=notes)
    turn = next(script)
    while True:
        before = len(messages)
        if apply_turn(env, messages, turn):
            return env, messages
        results = [m["content"] for m in messages[before:] if m["role"] == "tool"]
        try:
            turn = script.send(results)
        except StopIteration:  # the script ended on a tool call: close without a message
            env._finish(None)
            return env, messages


def run_by_ear(
    task_seeds: Sequence[int],
    voice: Callable[[Sequence[VoiceRequest]], list[str]],
    retries: int = 2,
    variant: int = 0,
    notes: bool = False,
) -> list[tuple[StromdeskEnv, list[dict[str, Any]]]]:
    """Play tasks with the demonstrator over the voice channel, all in step.

    The caller is identified from the transcripts alone. The values of the request still come
    from the task: use `listen.misheard_request` to find the episodes where the agent could not
    have heard them, and leave those out of training data and of the voice ceiling.
    """
    played = [start(s, voice=True) for s in task_seeds]
    for (env, messages), heard in zip(
        played, voice([env._opening_request() for env, _ in played]), strict=True
    ):
        env._hear_opening(heard)
        messages[1]["content"] = heard

    def episode(env: StromdeskEnv, messages: list[dict[str, Any]]):
        rng = random.Random(f"demonstrator-{env.task.seed}-{variant}")
        script = _script(env.task, rng, messages[1]["content"], retries, notes)
        turn = next(script)
        while True:
            before = len(messages)
            if (yield from turn_steps(env, messages, turn)):
                return
            try:
                turn = script.send([m["content"] for m in messages[before:] if m["role"] == "tool"])
            except StopIteration:
                env._finish(None)
                return

    running = [episode(env, messages) for env, messages in played]
    answers: dict[int, str | None] = dict.fromkeys(range(len(running)))
    while answers:
        waiting: dict[int, VoiceRequest] = {}
        for i, answer in answers.items():
            try:
                waiting[i] = running[i].send(answer)
            except StopIteration:
                continue
        answers = dict(zip(waiting, voice(list(waiting.values())), strict=True)) if waiting else {}
    return played
