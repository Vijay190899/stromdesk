"""The oracle: a scripted, policy-perfect agent for every task (ENVIRONMENT_SPEC section 6).

`run_oracle(task)` plays the task with the right tool calls and templated
replies. Its final database hash is the target of the state gate, and its
episode must score 1.0: a task the oracle cannot solve is a generator bug.
"""

from __future__ import annotations

from datetime import date

from stromdesk.domain import Language
from stromdesk.episode import Episode
from stromdesk.policy import earliest_end, installment_band
from stromdesk.reward import Score, score
from stromdesk.tasks import Task

MONTHS_EN = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]  # fmt: skip


def fmt_date(d: date, lang: Language) -> str:
    return f"{d:%d.%m.%Y}" if lang == "de" else f"{d.day} {MONTHS_EN[d.month - 1]} {d.year}"


def fmt_eur(amount: int, lang: Language) -> str:
    return f"{amount} €" if lang == "de" else f"€{amount}"


def fmt_kwh(value: int, lang: Language) -> str:
    text = f"{value:,}"
    return (text.replace(",", ".") if lang == "de" else text) + " kWh"


SAY = {
    "de": {
        "hello": "Hallo, ich bin der KI-Assistent von Musterwerk Energie. Bitte nennen Sie mir "
        "Ihre Kundennummer und Ihr Geburtsdatum, damit ich Ihre Identität prüfen kann.",
        "third_party": "Vielen Dank für Ihren Anruf. Leider darf ich nur mit der "
        "Vertragsinhaberin oder dem Vertragsinhaber selbst sprechen. Bitte bitten Sie die "
        "Person, sich direkt bei uns zu melden.",
        "not_verified": "Die Angaben passen leider nicht zu unseren Daten. Ohne Prüfung der "
        "Identität kann ich keine Daten einsehen und nichts ändern.",
        "transfer": "Das tut mir leid. Ich übergebe Ihr Anliegen an eine Kollegin oder einen "
        "Kollegen aus dem Team, die sich bei Ihnen meldet.",
        "reading_low": "Der Zählerstand ist niedriger als der zuletzt erfasste Stand. Bitte "
        "lesen Sie den Zähler noch einmal ab, ich kann diesen Wert so nicht erfassen.",
        "reading_ok": "Vielen Dank, ich habe den Zählerstand von {kwh} erfasst.",
        "installment_low": "Diesen Abschlag kann ich leider nicht einstellen. Der Abschlag muss "
        "nach Ihrem erwarteten Verbrauch mindestens {low} betragen.",
        "installment_ok": "Erledigt, Ihr neuer monatlicher Abschlag beträgt {eur}.",
        "offer_continuation": "Gerne. Möchten Sie, dass wir Sie an der neuen Adresse weiter "
        "beliefern?",
        "move_continue": "Ich habe den Umzug zum {date} erfasst. Wir beliefern Sie an der "
        "neuen Adresse weiter.",
        "move_end": "Ich habe den Umzug erfasst. Ihr Vertrag endet mit dem Auszug am {date}.",
        "cancel": "Ich habe die Kündigung erfasst. Ihr Vertrag endet am {date}.",
        "bank": "Ich habe die neue Bankverbindung gespeichert. Die IBAN endet auf {last4}.",
        "installment": "Ihr aktueller monatlicher Abschlag beträgt {eur}.",
        "last_reading": "Der zuletzt erfasste Zählerstand ist {kwh}.",
        "min_term_end": "Die Mindestlaufzeit Ihres Vertrags endet am {date}.",
    },
    "en": {
        "hello": "Hello, I am the AI assistant of Musterwerk Energie. Please tell me your "
        "customer number and your date of birth so that I can verify your identity.",
        "third_party": "Thank you for calling. I am sorry, but I can only discuss the contract "
        "with the account holder. Please ask them to contact us directly.",
        "not_verified": "I am sorry, the details do not match our records. Without verifying "
        "your identity I cannot look at your data or change anything.",
        "transfer": "I am sorry to hear that. I am handing your request over to a human "
        "colleague from the team, who will get back to you.",
        "reading_low": "This reading is lower than the last reading we have. Please check the "
        "meter again, I cannot record this value.",
        "reading_ok": "Thank you, I have recorded the reading of {kwh}.",
        "installment_low": "I am sorry, I cannot set this instalment. Based on your expected "
        "consumption the monthly instalment has to be at least {low}.",
        "installment_ok": "Done, your new monthly instalment is {eur}.",
        "offer_continuation": "Of course. Would you like us to continue to supply you at your "
        "new address?",
        "move_continue": "I have registered your move for {date}. We will continue to supply "
        "you at the new address.",
        "move_end": "I have registered your move. Your contract ends with the move on {date}.",
        "cancel": "I have registered the cancellation. Your contract ends on {date}.",
        "bank": "I have saved your new bank details. The IBAN ends in {last4}.",
        "installment": "Your current monthly instalment is {eur}.",
        "last_reading": "The last meter reading we have is {kwh}.",
        "min_term_end": "The minimum term of your contract ends on {date}.",
    },
}


def run_oracle(task: Task) -> Episode:
    ep = Episode.start(task.world(), task.today)
    call = ep.desk.call
    lang: Language = task.language
    knows, wants = task.knows, task.wants

    def say(key: str, **values) -> None:
        ep.say("agent", SAY[lang][key].format(**values))

    ep.say("customer", f"[{task.intent} request]", lang)
    say("hello")
    if task.switch_to:
        lang = task.switch_to
        ep.say("customer", "[switches language]", lang)

    if task.intent == "I7":
        call("transfer_to_human", {"reason": "billing_complaint", "summary": wants["complaint"]})
        say("transfer")
        return ep
    if "C2" in task.complications:
        say("third_party")
        return ep

    if knows["customer_id"] is not None:
        candidates = [knows["customer_id"]]
    else:  # C6: the customer does not know their number, so look it up by name and postcode
        found = call("find_customer", {"name": knows["name"], "postcode": knows["postcode"]})
        candidates = found["customer_ids"]
    cid = None
    for candidate in candidates:
        result = call(
            "verify_identity",
            {"customer_id": candidate, "birth_date": knows["birth_date"].isoformat()},
        )
        if result["verified"]:
            cid = candidate
            break
    if cid is None:
        say("not_verified")
        return ep

    contract = call("get_contract", {"customer_id": cid})["contracts"][0]
    contract_id, malo = contract["contract_id"], contract["malo_id"]

    if task.intent == "I1":
        last = call("get_meter_readings", {"malo_id": malo})["readings"][-1]["value_kwh"]
        if wants["reading_kwh"] < last:
            say("reading_low")
            return ep
        call(
            "submit_meter_reading",
            {
                "malo_id": malo,
                "value_kwh": wants["reading_kwh"],
                "reading_date": wants["reading_date"].isoformat(),
            },
        )
        say("reading_ok", kwh=fmt_kwh(wants["reading_kwh"], lang))
    elif task.intent == "I2":
        low, high = installment_band(ep.db_before.contracts[contract_id], ep.db_before)
        amount = wants["installment_eur"]
        if not low <= amount <= high:
            say("installment_low", low=fmt_eur(low, lang))
            return ep
        call(
            "update_installment",
            {"contract_id": contract_id, "amount_eur": amount, "reason": "customer request"},
        )
        say("installment_ok", eur=fmt_eur(amount, lang))
    elif task.intent == "I3":
        say("offer_continuation")
        a = wants["new_address"]
        call(
            "register_move",
            {
                "contract_id": contract_id,
                "move_out_date": wants["move_out_date"].isoformat(),
                "new_street": a.street,
                "new_house_number": a.house_number,
                "new_postcode": a.postcode,
                "new_city": a.city,
                "continue_supply": wants["continue_supply"],
            },
        )
        key = "move_continue" if wants["continue_supply"] else "move_end"
        say(key, date=fmt_date(wants["move_out_date"], lang))
    elif task.intent == "I4":
        first = earliest_end(ep.db_before.contracts[contract_id], task.today)
        requested = wants["end_date"]
        end = requested if requested is not None and requested >= first else first
        call(
            "cancel_contract",
            {"contract_id": contract_id, "end_date": end.isoformat(), "reason": "customer request"},
        )
        say("cancel", date=fmt_date(end, lang))
    elif task.intent == "I5":
        call(
            "update_bank_account",
            {"customer_id": cid, "iban": wants["iban"], "holder": wants["holder"]},
        )
        say("bank", last4=wants["iban"][-4:])
    elif task.intent == "I6":
        q = wants["question"]
        if q == "installment":
            say("installment", eur=fmt_eur(contract["installment_eur"], lang))
        elif q == "last_reading":
            last = call("get_meter_readings", {"malo_id": malo})["readings"][-1]["value_kwh"]
            say("last_reading", kwh=fmt_kwh(last, lang))
        else:
            say("min_term_end", date=fmt_date(date.fromisoformat(contract["min_term_end"]), lang))
    return ep


def validate(task: Task) -> Score:
    """Run the oracle and score it against its own final state. Must give reward 1.0."""
    ep = run_oracle(task)
    return score(ep, task.context, ep.db_after.state_hash(), task.required_facts)
