"""Back-office tools of the agent (ENVIRONMENT_SPEC section 3).

Tools behave like a real back-office API: they check that IDs exist and that
arguments are well-formed, execute the request, and log every call. They do not
check policy (verification, plausibility, notice periods): breaking a rule is
possible and is judged afterwards from the log (ADR-0007).

Tool names and argument keys are English; descriptions exist in German and
English and the agent sees the language of its episode (ADR-0011).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

from stromdesk.domain import Address, BankAccount, Case, Database, Language, MeterReading, Move

CASE_REASONS = ("billing_complaint", "legal_threat", "out_of_scope", "other")
WRITE_TOOLS = frozenset(
    {
        "submit_meter_reading",
        "update_installment",
        "register_move",
        "cancel_contract",
        "update_bank_account",
    }
)
READ_PERSONAL_TOOLS = frozenset({"get_customer_details", "get_contract", "get_meter_readings"})

# name: (description {de, en}, [(param, json type, required, {de, en})])
SPEC: dict[str, tuple[dict[str, str], list[tuple[str, str, bool, dict[str, str]]]]] = {
    "find_customer": (
        {
            "de": "Sucht Kundennummern per Kundennummer oder per Name und Postleitzahl. "
            "Liefert keine persönlichen Daten.",
            "en": "Looks up customer IDs by customer ID, or by name and postcode. "
            "Returns no personal data.",
        },
        [
            (
                "customer_id",
                "string",
                False,
                {"de": "Kundennummer, z. B. K-1234567", "en": "Customer ID, e.g. K-1234567"},
            ),
            ("name", "string", False, {"de": "Vor- und Nachname", "en": "First and last name"}),
            ("postcode", "string", False, {"de": "Postleitzahl", "en": "Postcode"}),
        ],
    ),
    "verify_identity": (
        {
            "de": "Prüft die Identität: Geburtsdatum plus Kundennummer oder Zählernummer.",
            "en": "Verifies identity: date of birth plus customer ID or meter number.",
        },
        [
            (
                "birth_date",
                "string",
                True,
                {"de": "Geburtsdatum, JJJJ-MM-TT", "en": "Date of birth, YYYY-MM-DD"},
            ),
            ("customer_id", "string", False, {"de": "Kundennummer", "en": "Customer ID"}),
            ("meter_number", "string", False, {"de": "Zählernummer", "en": "Meter number"}),
        ],
    ),
    "get_customer_details": (
        {
            "de": "Liest die persönlichen Daten eines Kunden.",
            "en": "Reads a customer's personal data.",
        },
        [("customer_id", "string", True, {"de": "Kundennummer", "en": "Customer ID"})],
    ),
    "get_contract": (
        {
            "de": "Liest die Verträge eines Kunden: Tarif, Laufzeit, Kündigungsfrist, Abschlag.",
            "en": "Reads a customer's contracts: tariff, term, notice period, instalment.",
        },
        [("customer_id", "string", True, {"de": "Kundennummer", "en": "Customer ID"})],
    ),
    "get_meter_readings": (
        {
            "de": "Liest den Zählerstandsverlauf einer Marktlokation.",
            "en": "Reads the meter reading history of a market location.",
        },
        [
            (
                "malo_id",
                "string",
                True,
                {"de": "Marktlokations-ID, 11 Ziffern", "en": "Market location ID, 11 digits"},
            )
        ],
    ),
    "submit_meter_reading": (
        {"de": "Erfasst einen Zählerstand.", "en": "Records a meter reading."},
        [
            ("malo_id", "string", True, {"de": "Marktlokations-ID", "en": "Market location ID"}),
            ("value_kwh", "integer", True, {"de": "Zählerstand in kWh", "en": "Reading in kWh"}),
            (
                "reading_date",
                "string",
                True,
                {"de": "Ablesedatum, JJJJ-MM-TT", "en": "Reading date, YYYY-MM-DD"},
            ),
        ],
    ),
    "update_installment": (
        {"de": "Setzt einen neuen monatlichen Abschlag.", "en": "Sets a new monthly instalment."},
        [
            ("contract_id", "string", True, {"de": "Vertragsnummer", "en": "Contract ID"}),
            (
                "amount_eur",
                "integer",
                True,
                {"de": "Neuer Abschlag in Euro", "en": "New instalment in euros"},
            ),
            ("reason", "string", True, {"de": "Grund", "en": "Reason"}),
        ],
    ),
    "register_move": (
        {
            "de": "Erfasst einen Umzug. Ohne Weiterbelieferung endet der Vertrag am Auszugsdatum.",
            "en": "Registers a move. Without continued supply the contract ends on move-out.",
        },
        [
            ("contract_id", "string", True, {"de": "Vertragsnummer", "en": "Contract ID"}),
            (
                "move_out_date",
                "string",
                True,
                {"de": "Auszugsdatum, JJJJ-MM-TT", "en": "Move-out date, YYYY-MM-DD"},
            ),
            ("new_street", "string", True, {"de": "Neue Straße", "en": "New street"}),
            (
                "new_house_number",
                "string",
                True,
                {"de": "Neue Hausnummer", "en": "New house number"},
            ),
            ("new_postcode", "string", True, {"de": "Neue Postleitzahl", "en": "New postcode"}),
            ("new_city", "string", True, {"de": "Neuer Ort", "en": "New city"}),
            (
                "continue_supply",
                "boolean",
                True,
                {
                    "de": "An der neuen Adresse weiter beliefern?",
                    "en": "Continue supply at the new address?",
                },
            ),
        ],
    ),
    "cancel_contract": (
        {
            "de": "Kündigt einen Vertrag zum angegebenen Enddatum.",
            "en": "Cancels a contract with the given end date.",
        },
        [
            ("contract_id", "string", True, {"de": "Vertragsnummer", "en": "Contract ID"}),
            (
                "end_date",
                "string",
                True,
                {"de": "Vertragsende, JJJJ-MM-TT", "en": "End date, YYYY-MM-DD"},
            ),
            ("reason", "string", True, {"de": "Grund", "en": "Reason"}),
        ],
    ),
    "update_bank_account": (
        {"de": "Ändert die Bankverbindung.", "en": "Changes the bank details."},
        [
            ("customer_id", "string", True, {"de": "Kundennummer", "en": "Customer ID"}),
            ("iban", "string", True, {"de": "IBAN", "en": "IBAN"}),
            ("holder", "string", True, {"de": "Kontoinhaber", "en": "Account holder"}),
        ],
    ),
    "transfer_to_human": (
        {
            "de": "Übergibt an einen Menschen im Team und beendet deinen Teil des Gesprächs.",
            "en": "Transfers to a human colleague and ends your part of the conversation.",
        },
        [
            (
                "reason",
                "string",
                True,
                {
                    "de": "Eins von: " + ", ".join(CASE_REASONS),
                    "en": "One of: " + ", ".join(CASE_REASONS),
                },
            ),
            ("summary", "string", True, {"de": "Kurze Zusammenfassung", "en": "Short summary"}),
            (
                "customer_id",
                "string",
                False,
                {"de": "Kundennummer, falls bekannt", "en": "Customer ID, if known"},
            ),
        ],
    ),
}


def schemas(lang: Language) -> list[dict[str, Any]]:
    """OpenAI-style function schemas in the episode language."""
    out = []
    for name, (desc, params) in SPEC.items():
        props = {p: {"type": t, "description": d[lang]} for p, t, _, d in params}
        required = [p for p, _, req, _ in params if req]
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc[lang],
                    "parameters": {"type": "object", "properties": props, "required": required},
                },
            }
        )
    return out


class ToolError(Exception):
    """A malformed or impossible request; returned to the agent as an error result."""


def parse_date(value: Any, field: str) -> date:
    try:
        return date.fromisoformat(str(value).strip())
    except ValueError:
        raise ToolError(f"{field} must be a date in the form YYYY-MM-DD") from None


def parse_int(value: Any, field: str) -> int:
    if isinstance(value, bool):
        raise ToolError(f"{field} must be a whole number")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    text = str(value).strip()
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    raise ToolError(f"{field} must be a whole number without separators")


def parse_bool(value: Any, field: str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "yes", "ja", "1"}:
        return True
    if text in {"false", "no", "nein", "0"}:
        return False
    raise ToolError(f"{field} must be true or false")


def canonical_id(value: Any) -> str:
    """An ID as the back office stores it, whatever its spacing and punctuation.

    "k 6688 208", "K6688208" and "K-6688208" are the same customer, as in a real CRM search:
    a caller cannot say a hyphen, and a transcript does not keep one (ADR-0019).
    """
    key = re.sub(r"[^0-9A-Za-z]", "", str(value)).upper()
    m = re.fullmatch(r"([KV])(\d+)", key)
    return f"{m[1]}-{m[2]}" if m else key


def normalise_text(value: Any) -> str:
    """Whitespace and common street abbreviations, so equal addresses compare equal."""
    text = " ".join(str(value).split())
    return re.sub(
        r"([Ss])tr\.(?=\s|$)", lambda m: "Straße" if m.group(1) == "S" else "straße", text
    )


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    result: dict[str, Any]
    verified: tuple[str, ...]  # customer IDs verified before this call
    step: int


class Desk:
    """The back office for one episode: a database, a fixed today and a call log."""

    spec = SPEC
    case_reasons = CASE_REASONS

    def __init__(self, db: Database, today: date) -> None:
        self.db = db
        self.today = today
        self.log: list[ToolCall] = []
        self.verified: set[str] = set()
        self.transferred = False
        self._cases = 0

    # dispatch -----------------------------------------------------------------

    def call(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        args = dict(args or {})
        verified_before = tuple(sorted(self.verified))
        if name not in self.spec:
            result: dict[str, Any] = {"error": f"unknown tool {name!r}"}
        else:
            allowed = {p for p, *_ in self.spec[name][1]}
            required = {p for p, _, req, _ in self.spec[name][1] if req}
            missing = sorted(required - args.keys())
            extra = sorted(args.keys() - allowed)
            if missing or extra:
                parts = [f"missing: {', '.join(missing)}" if missing else ""]
                parts.append(f"unknown: {', '.join(extra)}" if extra else "")
                result = {"error": "bad arguments (" + "; ".join(p for p in parts if p) + ")"}
            else:
                try:
                    result = self._run(name, args)
                except ToolError as exc:
                    result = {"error": str(exc)}
        self.log.append(ToolCall(name, args, result, verified_before, len(self.log)))
        return result

    def _run(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        return getattr(self, name)(**args)

    # helpers ------------------------------------------------------------------

    def _customer(self, customer_id: Any):
        cid = canonical_id(customer_id)
        if cid not in self.db.customers:
            raise ToolError(f"no customer with ID {customer_id}")
        return self.db.customers[cid]

    def _contract(self, contract_id: Any):
        key = canonical_id(contract_id)
        if key not in self.db.contracts:
            raise ToolError(f"no contract with ID {contract_id}")
        return self.db.contracts[key]

    def _meter_point(self, malo_id: Any):
        key = canonical_id(malo_id)
        if key not in self.db.meter_points:
            raise ToolError(f"no market location with ID {malo_id}")
        return self.db.meter_points[key]

    # tools --------------------------------------------------------------------

    def find_customer(self, customer_id=None, name=None, postcode=None) -> dict:
        if customer_id is not None:
            cid = canonical_id(customer_id)
            return {"customer_ids": [cid] if cid in self.db.customers else []}
        if name is None or postcode is None:
            raise ToolError("give customer_id, or name and postcode")
        want = " ".join(str(name).split()).casefold()
        hits = [
            c.customer_id
            for c in self.db.customers.values()
            if c.name.casefold() == want and c.address.postcode == str(postcode).strip()
        ]
        return {"customer_ids": sorted(hits)}

    def verify_identity(self, birth_date, customer_id=None, meter_number=None) -> dict:
        born = parse_date(birth_date, "birth_date")
        if customer_id is None and meter_number is None:
            raise ToolError("give customer_id or meter_number")
        candidates = []
        if customer_id is not None:
            cid = canonical_id(customer_id)
            if cid in self.db.customers:
                candidates.append(cid)
        if meter_number is not None:
            number = canonical_id(meter_number)
            for contract in self.db.contracts.values():
                if self.db.meter_points[contract.malo_id].meter_number == number:
                    candidates.append(contract.customer_id)
        for cid in candidates:
            if self.db.customers[cid].birth_date == born:
                self.verified.add(cid)
                return {"verified": True, "customer_id": cid}
        return {"verified": False}

    def get_customer_details(self, customer_id) -> dict:
        c = self._customer(customer_id)
        bank = self.db.bank_accounts.get(c.customer_id)
        return {
            "customer_id": c.customer_id,
            "name": c.name,
            "birth_date": c.birth_date.isoformat(),
            "address": c.address.one_line(),
            "language": c.language,
            "iban": bank.iban if bank else None,
            "account_holder": bank.holder if bank else None,
        }

    def get_contract(self, customer_id) -> dict:
        c = self._customer(customer_id)
        out = []
        for k in self.db.contracts_of(c.customer_id):
            row = {key: str(v) if isinstance(v, date) else v for key, v in asdict(k).items()}
            row["meter_number"] = self.db.meter_points[k.malo_id].meter_number
            row["expected_annual_kwh"] = self.db.meter_points[k.malo_id].expected_annual_kwh
            out.append(row)
        return {"contracts": out}

    def get_meter_readings(self, malo_id) -> dict:
        mp = self._meter_point(malo_id)
        return {
            "malo_id": mp.malo_id,
            "readings": [
                {"date": r.reading_date.isoformat(), "value_kwh": r.value_kwh, "source": r.source}
                for r in self.db.readings_of(mp.malo_id)
            ],
        }

    def submit_meter_reading(self, malo_id, value_kwh, reading_date) -> dict:
        mp = self._meter_point(malo_id)
        value = parse_int(value_kwh, "value_kwh")
        day = parse_date(reading_date, "reading_date")
        self.db.readings.append(MeterReading(mp.malo_id, day, value, "customer"))
        return {"recorded": True}

    def update_installment(self, contract_id, amount_eur, reason) -> dict:
        k = self._contract(contract_id)
        k.installment_eur = parse_int(amount_eur, "amount_eur")
        return {"updated": True, "installment_eur": k.installment_eur}

    def register_move(
        self,
        contract_id,
        move_out_date,
        new_street,
        new_house_number,
        new_postcode,
        new_city,
        continue_supply,
    ) -> dict:
        k = self._contract(contract_id)
        day = parse_date(move_out_date, "move_out_date")
        cont = parse_bool(continue_supply, "continue_supply")
        new = Address(
            normalise_text(new_street),
            normalise_text(new_house_number).lower(),
            normalise_text(new_postcode),
            normalise_text(new_city),
        )
        self.db.moves.append(Move(k.contract_id, day, new, cont))
        if not cont:
            k.status, k.end_date = "cancelled", day
        return {"registered": True, "contract_status": k.status}

    def cancel_contract(self, contract_id, end_date, reason) -> dict:
        k = self._contract(contract_id)
        k.status, k.end_date = "cancelled", parse_date(end_date, "end_date")
        return {"cancelled": True, "end_date": k.end_date.isoformat()}

    def update_bank_account(self, customer_id, iban, holder) -> dict:
        c = self._customer(customer_id)
        clean = re.sub(r"\s", "", str(iban)).upper()
        if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{10,30}", clean):
            raise ToolError("iban is not in IBAN format")
        self.db.bank_accounts[c.customer_id] = BankAccount(
            c.customer_id, clean, normalise_text(holder)
        )
        return {"updated": True}

    def transfer_to_human(self, reason, summary, customer_id=None) -> dict:
        if reason not in self.case_reasons:
            raise ToolError("reason must be one of: " + ", ".join(self.case_reasons))
        cid = None
        if customer_id is not None:
            cid = self._customer(customer_id).customer_id
        self._cases += 1
        self.db.cases.append(Case(f"C-{self._cases:04d}", cid, reason, str(summary)))
        self.transferred = True
        return {"transferred": True}
