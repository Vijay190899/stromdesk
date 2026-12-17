"""Shifted tasks differ from the benchmark's tasks in exactly one respect (EXP-020)."""

import dataclasses
import re

import pytest

from stromdesk import shift as shifted
from stromdesk.customer import SAY, ScriptedCustomer
from stromdesk.demonstrator import run_demonstrator
from stromdesk.domain import Terms
from stromdesk.env import start
from stromdesk.oracle import validate
from stromdesk.policy import policy_text
from stromdesk.shift import Shift
from stromdesk.splits import fingerprint, seeds_with
from stromdesk.tasks import generate_task

SEEDS = range(150)
EACH = ["names", "wording", "prices=round", "prices=cents", "notice", "band"]


@pytest.mark.parametrize("text", [*EACH, "names,wording,prices=cents,notice,band"])
def test_oracle_and_demonstrator_solve_every_shifted_task(text):
    shift = Shift.parse(text)
    for s in SEEDS:
        assert validate(generate_task(s, shift)).reward == 1.0, s
        env, _ = run_demonstrator(s, notes=True, shift=shift)
        assert env.result.reward == 1.0, (s, env.result)


@pytest.mark.parametrize("text", EACH)
def test_a_shift_keeps_the_request(text):
    for s in SEEDS:
        a, b = generate_task(s), generate_task(s, Shift.parse(text))
        for f in ("intent", "complications", "language", "customer_id", "today", "world_seed"):
            assert getattr(a, f) == getattr(b, f), (s, f)
        assert a.knows["birth_date"] == b.knows["birth_date"]
        if text in ("wording", "names"):
            assert a.world().contracts == b.world().contracts
        if text == "wording":
            assert dataclasses.replace(b, shift=None) == a


def test_shifted_values_are_new():
    old = [generate_task(s).world() for s in SEEDS]
    names = {w for db in old for c in db.customers.values() for w in c.name.split()}
    places = {x for db in old for c in db.customers.values() for x in (c.address.city,)}
    for s in SEEDS:
        db = generate_task(s, Shift(names=True)).world()
        for c in db.customers.values():
            assert not names & set(c.name.split())
            assert c.address.city not in places
        for kind in ("round", "cents"):
            for k in generate_task(s, Shift(prices=kind)).world().contracts.values():
                assert (k.energy_price_ct, k.base_price_eur) not in {(40, 14), (32, 12)}
        db = generate_task(s, Shift(notice=True, band=True)).world()
        assert all(k.notice_days != 30 for k in db.contracts.values())
        assert db.terms != Terms()


def test_wording_lists_match_and_share_no_sentence():
    for lang in ("de", "en"):
        assert SAY[lang].keys() == shifted.SAY[lang].keys()
        for key, old in SAY[lang].items():
            new = shifted.SAY[lang][key]
            assert len(new) == len(old), (lang, key)
            assert not set(new) & set(old), (lang, key)
            fields = [set(re.findall(r"{(\w+)}", " ".join(x))) for x in (old, new)]
            assert fields[0] - {"rel_de", "rel_en"} == fields[1] - {"rel_de", "rel_en"}, (lang, key)
    a = ScriptedCustomer(generate_task(3)).opening()
    assert a != ScriptedCustomer(generate_task(3, Shift(wording=True))).opening()


@pytest.mark.parametrize("lang", ["de", "en"])
def test_policy_text_names_the_limits_of_the_task(lang):
    assert policy_text(lang, Terms()) == policy_text(lang)
    for low, high in (*shifted.BANDS, (90, 80)):
        text = policy_text(lang, Terms(low, high))
        assert f"{low} %" in text and f"{high} %" in text
        assert re.sub(r"\d+ %", "x", text) == re.sub(r"\d+ %", "x", policy_text(lang))
    env, messages = start(0, shift=Shift(band=True))
    assert f"{env.task.world().terms.band_low} %" in messages[0]["content"]


def test_parse_and_hygiene():
    assert Shift.parse("") is None
    for bad in ("price", "prices", "prices=odd", "names=yes"):
        with pytest.raises(ValueError):
            Shift.parse(bad)
    with pytest.raises(ValueError):
        fingerprint(generate_task(1, Shift(names=True)))
    seeds = seeds_with({"I2"}, 5)
    assert len(seeds) == 5 and all(generate_task(s).intent == "I2" for s in seeds)
