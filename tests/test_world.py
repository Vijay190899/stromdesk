from datetime import date, timedelta

import pytest

from stromdesk.world import (
    generate_world,
    iban_check_digits,
    iban_is_valid,
    monthly_installment,
    synthetic_iban,
)

TODAY = date(2027, 1, 15)


def test_same_seed_same_world():
    assert generate_world(7, TODAY).state_hash() == generate_world(7, TODAY).state_hash()


def test_different_seed_different_world():
    assert generate_world(7, TODAY).state_hash() != generate_world(8, TODAY).state_hash()


def test_iban_checksum_reference_example():
    # Widely published valid example IBAN.
    assert iban_is_valid("DE89 3704 0044 0532 0130 00")
    assert iban_check_digits("DE", "370400440532013000") == "89"


@pytest.mark.parametrize("seed", range(200))
def test_synthetic_ibans_are_never_valid(seed):
    import random

    iban = synthetic_iban(random.Random(seed))
    assert len(iban) == 22 and iban.startswith("DE")
    assert not iban_is_valid(iban)


def test_ids_are_unique_and_well_formed():
    db = generate_world(1, TODAY, n_customers=200)
    assert len(db.customers) == 200
    malos = [m.malo_id for m in db.meter_points.values()]
    assert len(set(malos)) == len(malos)
    assert all(len(m) == 11 and m.isdigit() for m in malos)
    assert all(c.startswith("K-") and len(c) == 9 for c in db.customers)


def test_readings_increase_and_end_before_today():
    db = generate_world(3, TODAY, n_customers=100)
    for malo in db.meter_points:
        rs = db.readings_of(malo)
        assert rs, "every meter point has at least one reading"
        values = [r.value_kwh for r in rs]
        assert values == sorted(values) and len(set(values)) == len(values)
        assert rs[-1].reading_date <= TODAY - timedelta(days=30)


def test_contracts_follow_tariff_rules():
    db = generate_world(4, TODAY, n_customers=100)
    for k in db.contracts.values():
        annual = db.meter_points[k.malo_id].expected_annual_kwh
        assert k.installment_eur == monthly_installment(annual, k.energy_price_ct, k.base_price_eur)
        if k.tariff == "basic_supply":
            assert k.min_term_end is None and k.notice_days == 14
        else:
            assert k.min_term_end is not None and k.min_term_end > k.start_date
            assert k.notice_days == 30


def test_bank_accounts_belong_to_customers():
    db = generate_world(5, TODAY, n_customers=100)
    assert set(db.bank_accounts) <= set(db.customers)
    assert 0 < len(db.bank_accounts) < 100
