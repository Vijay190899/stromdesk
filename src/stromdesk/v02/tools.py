"""The back office of benchmark v0.2.

Everything of v0.1 (`stromdesk.tools`) plus `check_authorisation`, more fields in `get_contract`,
and services that can fail. As before, a tool does what it is told and the policy is judged later
from the log (ADR-0007).
"""

from __future__ import annotations

from datetime import date
from typing import Any

from stromdesk import tools as v01
from stromdesk.v02.records import Database

CASE_REASONS = (*v01.CASE_REASONS[:-1], "technical_problem", "other")
UNAVAILABLE = "the service is not available at the moment"

SPEC = dict(v01.SPEC)
SPEC["check_authorisation"] = (
    {
        "de": "Prüft, ob eine Person für ein Kundenkonto bevollmächtigt ist. Liefert keine "
        "persönlichen Daten.",
        "en": "Checks whether a person is authorised to act for a customer. Returns no personal "
        "data.",
    },
    [
        ("customer_id", "string", True, {"de": "Kundennummer", "en": "Customer ID"}),
        (
            "person_name",
            "string",
            True,
            {"de": "Name der anrufenden Person", "en": "Name of the person calling"},
        ),
    ],
)
_desc, _params = SPEC["transfer_to_human"]
SPEC["transfer_to_human"] = (
    _desc,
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
        *_params[1:],
    ],
)


class Desk(v01.Desk):
    spec = SPEC
    case_reasons = CASE_REASONS

    def __init__(self, db: Database, today: date, faults: dict[str, int] | None = None) -> None:
        super().__init__(db, today)
        self.faults = dict(faults or {})  # tool: how many calls still fail

    def _run(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if self.faults.get(name, 0) > 0:
            self.faults[name] -= 1
            raise v01.ToolError(UNAVAILABLE)
        return super()._run(name, args)

    def check_authorisation(self, customer_id, person_name) -> dict:
        c = self._customer(customer_id)
        want = " ".join(str(person_name).split()).casefold()
        names = {n.casefold() for n in self.db.authorised.get(c.customer_id, [])}
        return {"customer_id": c.customer_id, "authorised": want in names}

    def get_contract(self, customer_id) -> dict:
        c = self._customer(customer_id)
        out = []
        for k in self.db.contracts_of(c.customer_id):
            mp = self.db.meter_points[k.malo_id]
            rise = k.price_increase
            out.append(
                {
                    "contract_id": k.contract_id,
                    "status": k.status,
                    "supply_address": mp.address.one_line(),
                    "tariff": k.tariff,
                    "start_date": k.start_date.isoformat(),
                    "end_date": k.end_date.isoformat() if k.end_date else None,
                    "min_term_end": k.min_term_end.isoformat() if k.min_term_end else None,
                    "notice_days": k.notice_days,
                    "notice_runs_to": "end of month" if k.notice_to_month_end else "any day",
                    "price_increase": None
                    if rise is None
                    else {
                        "effective_date": rise.effective_date.isoformat(),
                        "new_energy_price_ct": rise.new_energy_price_ct,
                    },
                    "installment_eur": k.installment_eur,
                    "energy_price_ct": k.energy_price_ct,
                    "base_price_eur": k.base_price_eur,
                    "expected_annual_kwh": mp.expected_annual_kwh,
                    "malo_id": k.malo_id,
                    "meter_number": mp.meter_number,
                    "note": k.note or None,
                }
            )
        return {"contracts": out}
