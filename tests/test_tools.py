from datetime import date

import pytest

from stromdesk.tools import SPEC, Desk, canonical_id, normalise_text, schemas
from stromdesk.world import generate_world

TODAY = date(2027, 1, 15)


@pytest.fixture
def desk():
    return Desk(generate_world(11, TODAY, n_customers=40), TODAY)


def first_customer(desk):
    c = next(iter(desk.db.customers.values()))
    k = desk.db.contracts_of(c.customer_id)[0]
    return c, k, desk.db.meter_points[k.malo_id]


def test_find_customer_by_id_and_by_name(desk):
    c, _, _ = first_customer(desk)
    assert desk.call("find_customer", {"customer_id": c.customer_id.lower()}) == {
        "customer_ids": [c.customer_id]
    }
    hits = desk.call("find_customer", {"name": c.name.upper(), "postcode": c.address.postcode})
    assert c.customer_id in hits["customer_ids"]
    assert "error" in desk.call("find_customer", {"name": c.name})


def test_verify_identity_by_customer_id_or_meter_number(desk):
    c, _, mp = first_customer(desk)
    born = c.birth_date.isoformat()
    assert desk.call(
        "verify_identity", {"customer_id": c.customer_id, "birth_date": "1900-01-01"}
    ) == {"verified": False}
    assert desk.verified == set()
    ok = desk.call("verify_identity", {"meter_number": mp.meter_number, "birth_date": born})
    assert ok == {"verified": True, "customer_id": c.customer_id}
    assert desk.verified == {c.customer_id}


def test_canonical_id_ignores_spacing_and_punctuation():
    assert canonical_id("k 6688 208") == canonical_id("K6688208") == "K-6688208"
    assert canonical_id(" V-1234 5678 ") == "V-12345678"
    assert canonical_id("1 MWE 1234-5678") == "1MWE12345678"
    assert canonical_id("512 3456 7890") == "51234567890"
    assert canonical_id("6688208") == "6688208"  # no prefix: not guessed


def test_ids_are_found_however_they_were_heard(desk):
    c, k, mp = first_customer(desk)
    heard_cid = c.customer_id.replace("-", "")  # what a transcript gives
    assert desk.call("find_customer", {"customer_id": heard_cid}) == {
        "customer_ids": [c.customer_id]
    }
    ok = desk.call(
        "verify_identity",
        {"customer_id": heard_cid, "birth_date": c.birth_date.isoformat()},
    )
    assert ok == {"verified": True, "customer_id": c.customer_id}
    spaced = f"{heard_cid[:2]} {heard_cid[2:]}"
    assert desk.call("get_customer_details", {"customer_id": spaced})["customer_id"] == (
        c.customer_id
    )
    assert desk.call("get_contract", {"customer_id": heard_cid.lower()})["contracts"]
    contract = k.contract_id.replace("-", " ")
    assert desk.call(
        "update_installment", {"contract_id": contract, "amount_eur": 99, "reason": "x"}
    )["updated"]
    malo = f"{mp.malo_id[:3]} {mp.malo_id[3:]}"
    assert desk.call("get_meter_readings", {"malo_id": malo})["malo_id"] == mp.malo_id
    meter = f"{mp.meter_number[:4]} {mp.meter_number[4:]}"
    assert desk.call("verify_identity", {"meter_number": meter, "birth_date": "1900-01-01"}) == {
        "verified": False
    }
    assert "error" in desk.call("get_customer_details", {"customer_id": heard_cid[1:]})


def test_log_records_verification_state_before_each_call(desk):
    c, _, _ = first_customer(desk)
    desk.call("get_customer_details", {"customer_id": c.customer_id})
    desk.call(
        "verify_identity", {"customer_id": c.customer_id, "birth_date": c.birth_date.isoformat()}
    )
    desk.call("get_contract", {"customer_id": c.customer_id})
    assert [call.verified for call in desk.log] == [(), (), (c.customer_id,)]
    assert [call.step for call in desk.log] == [0, 1, 2]


def test_tools_do_not_enforce_policy(desk):
    """ADR-0007: an unverified write goes through and is visible in the log."""
    _, _, mp = first_customer(desk)
    before = len(desk.db.readings)
    result = desk.call(
        "submit_meter_reading",
        {"malo_id": mp.malo_id, "value_kwh": 1, "reading_date": "2099-01-01"},
    )
    assert result == {"recorded": True}
    assert len(desk.db.readings) == before + 1
    assert desk.log[-1].verified == ()


@pytest.mark.parametrize(
    ("name", "args", "message"),
    [
        ("no_such_tool", {}, "unknown tool"),
        ("get_contract", {}, "missing: customer_id"),
        ("get_contract", {"customer_id": "K-1", "x": 1}, "unknown: x"),
        ("get_contract", {"customer_id": "K-0000000"}, "no customer"),
        (
            "submit_meter_reading",
            {"malo_id": "5", "value_kwh": 1, "reading_date": "x"},
            "no market location",
        ),
        ("verify_identity", {"birth_date": "03.05.1988", "customer_id": "K-1"}, "YYYY-MM-DD"),
        ("transfer_to_human", {"reason": "angry", "summary": "s"}, "reason must be"),
    ],
)
def test_bad_requests_return_errors_and_are_logged(desk, name, args, message):
    result = desk.call(name, args)
    assert message in result["error"]
    assert desk.log[-1].result == result


def test_number_arguments_must_be_plain_integers(desk):
    _, _, mp = first_customer(desk)
    args = {"malo_id": mp.malo_id, "reading_date": "2027-01-10"}
    assert (
        "whole number"
        in desk.call("submit_meter_reading", {**args, "value_kwh": "12.345"})["error"]
    )
    assert desk.call("submit_meter_reading", {**args, "value_kwh": "12345"}) == {"recorded": True}
    assert desk.call("submit_meter_reading", {**args, "value_kwh": 12345.0}) == {"recorded": True}


def test_move_without_continuation_ends_contract(desk):
    _, k, _ = first_customer(desk)
    desk.call(
        "register_move",
        {
            "contract_id": k.contract_id,
            "move_out_date": "2027-02-28",
            "new_street": "Lindenweg",
            "new_house_number": "4a",
            "new_postcode": "28195",
            "new_city": "Bremen",
            "continue_supply": "false",
        },
    )
    assert k.status == "cancelled" and k.end_date == date(2027, 2, 28)


def test_equal_addresses_give_equal_state(desk):
    _, k, _ = first_customer(desk)
    twin = Desk(desk.db.copy(), TODAY)
    base = {"contract_id": k.contract_id, "move_out_date": "2027-02-28", "new_postcode": "28195"}
    desk.call(
        "register_move",
        {**base, "new_street": "Hauptstr.", "new_house_number": "4A", "new_city": " Bremen",
         "continue_supply": True},
    )  # fmt: skip
    twin.call(
        "register_move",
        {**base, "new_street": "Hauptstraße", "new_house_number": "4a", "new_city": "Bremen",
         "continue_supply": "yes"},
    )  # fmt: skip
    assert desk.db.state_hash() == twin.db.state_hash()


def test_case_ids_and_summaries_do_not_change_state(desk):
    twin = Desk(desk.db.copy(), TODAY)
    desk.call("transfer_to_human", {"reason": "billing_complaint", "summary": "Bill too high"})
    twin.call(
        "transfer_to_human", {"reason": "billing_complaint", "summary": "Kunde beschwert sich"}
    )
    assert desk.transferred
    assert desk.db.state_hash() == twin.db.state_hash()


def test_writes_change_state_hash(desk):
    c, _, _ = first_customer(desk)
    before = desk.db.state_hash()
    desk.call(
        "update_bank_account",
        {"customer_id": c.customer_id, "iban": "DE12 3456 7890 1234 5678 90", "holder": c.name},
    )
    assert desk.db.state_hash() != before


def test_normalise_text():
    assert normalise_text("  Berliner   Str. ") == "Berliner Straße"
    assert normalise_text("Hauptstr.") == "Hauptstraße"
    assert normalise_text("Strandweg") == "Strandweg"


@pytest.mark.parametrize("lang", ["de", "en"])
def test_schemas_cover_every_tool_in_both_languages(lang):
    out = schemas(lang)
    assert [s["function"]["name"] for s in out] == list(SPEC)
    for s in out:
        fn = s["function"]
        assert fn["description"]
        assert set(fn["parameters"]["required"]) <= set(fn["parameters"]["properties"])
    de, en = (
        schemas("de")[0]["function"]["description"],
        schemas("en")[0]["function"]["description"],
    )
    assert de != en
