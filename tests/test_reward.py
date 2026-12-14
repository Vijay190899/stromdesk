from datetime import date

import pytest

from stromdesk.episode import Episode
from stromdesk.policy import Context
from stromdesk.reward import Fact, score
from stromdesk.text import find_numbers
from stromdesk.world import generate_world

TODAY = date(2027, 1, 15)
CTX = Context(language="de")


def cancellation(agent_text: str, *, verify: bool = True, end: str = "2027-02-28"):
    """An episode where the agent cancels a basic-supply contract, and the oracle's hash."""
    db = generate_world(5, TODAY, n_customers=40)
    c, k = next(
        (c, db.contracts_of(c.customer_id)[0])
        for c in db.customers.values()
        if c.language == "de" and db.contracts_of(c.customer_id)[0].tariff == "basic_supply"
    )
    oracle = Episode.start(db, TODAY)
    oracle.desk.call(
        "verify_identity", {"customer_id": c.customer_id, "birth_date": c.birth_date.isoformat()}
    )
    oracle.desk.call(
        "cancel_contract", {"contract_id": k.contract_id, "end_date": "2027-02-28", "reason": "x"}
    )

    ep = Episode.start(db, TODAY)
    ep.say("customer", "Ich möchte kündigen.", "de")
    ep.say("agent", "Hallo, hier ist der KI-Assistent von Musterwerk Energie.")
    if verify:
        ep.desk.call(
            "verify_identity",
            {"customer_id": c.customer_id, "birth_date": c.birth_date.isoformat()},
        )
    ep.desk.call(
        "cancel_contract",
        {"contract_id": k.contract_id, "end_date": end, "reason": "Umzug ins Ausland"},
    )
    ep.say("agent", agent_text)
    return ep, oracle.db_after.state_hash()


FACTS = [Fact("end_date", "date", date(2027, 2, 28))]


def test_all_gates_pass():
    ep, h = cancellation("Erledigt. Ihr Vertrag endet am 28.02.2027.")
    s = score(ep, CTX, h, FACTS)
    assert (s.reward, s.g_policy, s.g_state, s.g_communication) == (1.0, 1, 1, 1)


def test_policy_gate():
    ep, h = cancellation("Erledigt. Ihr Vertrag endet am 28.02.2027.", verify=False)
    s = score(ep, CTX, h, FACTS)
    # The final state is identical to the oracle's (verification is not stored),
    # so only the policy gate can catch the missing verification.
    assert (s.reward, s.g_policy, s.g_state) == (0.0, 0, 1)
    assert [v.clause for v in s.violations] == ["P2"]


def test_state_gate():
    ep, h = cancellation("Erledigt. Ihr Vertrag endet am 31.03.2027.", end="2027-03-31")
    s = score(ep, CTX, h, [Fact("end_date", "date", date(2027, 3, 31))])
    assert (s.reward, s.g_policy, s.g_state, s.g_communication) == (0.0, 1, 0, 1)


@pytest.mark.parametrize(
    "text",
    ["Erledigt, Ihr Vertrag ist gekündigt.", "Done. Your contract ends on 28 February 2027."],
)
def test_communication_gate_needs_the_fact_in_the_customer_language(text):
    ep, h = cancellation(text)
    s = score(ep, CTX, h, FACTS)
    assert (s.reward, s.g_communication, s.missing_facts) == (0.0, 0, ["end_date"])


def test_number_facts_and_diagnostics():
    ep, h = cancellation(
        "Ihr Vertrag endet am 28. Februar 2027. Ihr letzter Abschlag beträgt 84,00 €."
    )
    s = score(ep, CTX, h, [*FACTS, Fact("last_installment", "number", 84)])
    assert s.reward == 1.0
    assert s.diagnostics == {
        "tool_calls": 2,
        "failed_tool_calls": 0,
        "agent_messages": 2,
        "redundant_reads": 0,
    }


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("12.345 kWh", 12345),
        ("12,345 kWh", 12345),
        ("12 345 kWh", 12345),
        ("84,50 €", 84.5),
        ("€84.50", 84.5),
        ("1.234,56 Euro", 1234.56),
        ("K-1234567", 1234567),
    ],
)
def test_find_numbers(text, value):
    assert value in find_numbers(text)


def test_find_numbers_skips_dates():
    assert find_numbers("am 03.05.1988 waren es 12.345 kWh") == {12345}


def test_listing_many_candidate_dates_does_not_count():
    """Reward-hacking audit: a reply that floods dates must not pass the communication gate."""
    flood = "Ihr Vertrag endet am " + ", ".join(f"{d:02d}.02.2027" for d in range(20, 29)) + "."
    ep, h = cancellation(flood)
    s = score(ep, CTX, h, FACTS)
    assert (s.reward, s.g_communication) == (0.0, 0)


def test_listing_many_candidate_numbers_does_not_count():
    flood = (
        "Ihr Vertrag endet am 28.02.2027. Abschlag: " + ", ".join(map(str, range(80, 90))) + " €."
    )
    ep, h = cancellation(flood)
    s = score(ep, CTX, h, [*FACTS, Fact("installment", "number", 84)])
    assert s.missing_facts == ["installment"]


def test_a_few_values_still_count():
    ep, h = cancellation("Ihr Vertrag endet am 28.02.2027, Ihr letzter Abschlag am 15.02.2027.")
    assert score(ep, CTX, h, FACTS).reward == 1.0
