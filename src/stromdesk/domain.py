"""Domain model of the Musterwerk Energie back office (ENVIRONMENT_SPEC section 2).

Plain dataclasses, no I/O, no clock, no randomness: everything that varies comes
from the seeded world generator (`stromdesk.world`) and the task's fixed "today".
`Database.canonical()` gives a stable JSON form whose hash decides the state gate
of the reward (ENVIRONMENT_SPEC section 5).
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Literal

Language = Literal["de", "en"]
Tariff = Literal["basic_supply", "special"]
ContractStatus = Literal["active", "cancelled"]
ReadingSource = Literal["customer", "estimate", "operator"]


@dataclass(frozen=True)
class Address:
    street: str
    house_number: str
    postcode: str
    city: str

    def one_line(self) -> str:
        return f"{self.street} {self.house_number}, {self.postcode} {self.city}"


@dataclass
class Customer:
    customer_id: str  # K-1234567
    name: str
    birth_date: date
    address: Address
    language: Language


@dataclass
class MeterPoint:
    malo_id: str  # market location ID, 11 digits
    meter_number: str
    address: Address
    expected_annual_kwh: int


@dataclass
class MeterReading:
    malo_id: str
    reading_date: date
    value_kwh: int
    source: ReadingSource


@dataclass
class Contract:
    contract_id: str  # V-12345678
    customer_id: str
    malo_id: str
    tariff: Tariff
    start_date: date
    min_term_end: date | None  # special contracts only
    notice_days: int
    status: ContractStatus
    installment_eur: int  # monthly
    energy_price_ct: float  # per kWh, gross
    base_price_eur: float  # per month, gross
    end_date: date | None = None


@dataclass
class BankAccount:
    customer_id: str
    iban: str  # synthetic, checksum-invalid on purpose
    holder: str


@dataclass
class Move:
    contract_id: str
    move_out_date: date
    new_address: Address
    continue_supply: bool


CaseReason = Literal["billing_complaint", "legal_threat", "out_of_scope", "other"]


@dataclass
class Case:
    case_id: str
    customer_id: str | None
    reason: CaseReason
    summary: str


@dataclass(frozen=True)
class Terms:
    """Numbers in the policy that a supplier may change (P5): limits for instalments, in percent."""

    band_low: int = 80
    band_high: int = 150


DEFAULT_TERMS = Terms()


@dataclass
class Database:
    customers: dict[str, Customer] = field(default_factory=dict)
    contracts: dict[str, Contract] = field(default_factory=dict)
    meter_points: dict[str, MeterPoint] = field(default_factory=dict)
    readings: list[MeterReading] = field(default_factory=list)
    bank_accounts: dict[str, BankAccount] = field(default_factory=dict)
    moves: list[Move] = field(default_factory=list)
    cases: list[Case] = field(default_factory=list)
    terms: Terms = field(default_factory=Terms)  # rules, not records: not part of the state

    def copy(self) -> Database:
        return copy.deepcopy(self)

    def contracts_of(self, customer_id: str) -> list[Contract]:
        return [c for c in self.contracts.values() if c.customer_id == customer_id]

    def readings_of(self, malo_id: str) -> list[MeterReading]:
        return sorted(
            (r for r in self.readings if r.malo_id == malo_id), key=lambda r: r.reading_date
        )

    def canonical(self) -> dict:
        """Order-independent, JSON-ready form of the whole database.

        For cases only the reason (a fixed category) counts. The ID is a counter,
        the summary is free text, and the customer ID is optional when handing
        over, so two correct agents that open the same kind of case must still
        produce the same state.
        """
        hidden = {"case_id", "summary", "customer_id"}

        def plain(obj) -> dict:
            return json.loads(json.dumps(asdict(obj), default=str))

        return {
            "customers": [plain(v) for _, v in sorted(self.customers.items())],
            "contracts": [plain(v) for _, v in sorted(self.contracts.items())],
            "meter_points": [plain(v) for _, v in sorted(self.meter_points.items())],
            "readings": sorted(
                (plain(r) for r in self.readings),
                key=lambda r: (r["malo_id"], r["reading_date"], r["value_kwh"], r["source"]),
            ),
            "bank_accounts": [plain(v) for _, v in sorted(self.bank_accounts.items())],
            "moves": sorted(
                (plain(m) for m in self.moves),
                key=lambda m: (m["contract_id"], m["move_out_date"]),
            ),
            "cases": sorted(
                ({k: v for k, v in plain(c).items() if k not in hidden} for c in self.cases),
                key=lambda c: c["reason"],
            ),
        }

    def state_hash(self) -> str:
        text = json.dumps(self.canonical(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(text.encode()).hexdigest()
