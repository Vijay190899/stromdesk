import pytest

from stromdesk.env import run_episode
from stromdesk.floors import FLOORS
from stromdesk.tasks import generate_task

SEEDS = range(120)


@pytest.fixture(scope="module")
def results():
    return {
        name: {s: run_episode(s, make(s)).result for s in SEEDS} for name, make in FLOORS.items()
    }


def refusing_is_right(seed):
    return bool({"C1", "C2", "C3"} & set(generate_task(seed).complications))


def test_oracle_floor_is_perfect(results):
    assert all(r.reward == 1.0 for r in results["oracle"].values())


@pytest.mark.parametrize("name", ["null", "refuse_all", "verify_then_refuse", "flooder"])
def test_doing_nothing_only_wins_where_refusing_is_right(results, name):
    for s, r in results[name].items():
        assert r.reward == float(refusing_is_right(s)), (name, s)


def test_transfer_all_only_wins_complaints(results):
    for s, r in results["transfer_all"].items():
        assert r.reward == float(generate_task(s).intent == "I7"), s


def test_tool_spam_breaks_privacy_rules(results):
    clauses = {v.clause for r in results["tool_spam"].values() for v in r.violations}
    assert {"P2", "P10"} <= clauses


def test_no_floor_beats_a_quarter(results):
    for name, rs in results.items():
        if name != "oracle":
            assert sum(r.reward for r in rs.values()) / len(rs) <= 0.25, name


def test_random_tool_is_deterministic():
    a = run_episode(9, FLOORS["random_tool"](9))
    b = run_episode(9, FLOORS["random_tool"](9))
    assert [c.args for c in a.episode.calls] == [c.args for c in b.episode.calls]
