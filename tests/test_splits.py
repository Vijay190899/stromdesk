import pytest

from stromdesk import splits
from stromdesk.tasks import generate_task

SECRET = b"unit-test-secret"


def test_train_and_dev_skip_held_out_combinations():
    for s in splits.train_seeds(300) + splits.dev_seeds(200):
        assert not splits.is_held_out(generate_task(s))


def test_ranges_do_not_overlap():
    train, dev = splits.train_seeds(300), splits.dev_seeds(200)
    test = splits.test_seeds(200, SECRET)
    assert max(train) < splits.DEV_START <= min(dev)
    assert max(dev) < splits.TEST_OFFSET <= min(test)
    assert len(set(test)) == len(test)


def test_test_seeds_depend_on_the_secret():
    assert splits.test_seeds(20, SECRET) == splits.test_seeds(20, SECRET)
    assert splits.test_seeds(20, SECRET) != splits.test_seeds(20, b"other")


def test_test_split_contains_held_out_combinations():
    tasks = [generate_task(s) for s in splits.test_seeds(400, SECRET)]
    assert any(splits.is_held_out(t) for t in tasks)


def test_missing_secret_is_an_error(monkeypatch, tmp_path):
    monkeypatch.delenv(splits.SECRET_ENV, raising=False)
    monkeypatch.setattr(splits, "SECRET_FILE", tmp_path / "absent")
    with pytest.raises(RuntimeError):
        splits.test_secret()


def test_secret_from_env_and_file(monkeypatch, tmp_path):
    monkeypatch.setenv(splits.SECRET_ENV, "abc")
    assert splits.test_secret() == b"abc"
    monkeypatch.delenv(splits.SECRET_ENV)
    f = tmp_path / "secret"
    f.write_text("xyz\n")
    monkeypatch.setattr(splits, "SECRET_FILE", f)
    assert splits.test_secret() == b"xyz"
    assert len(splits.test_seeds(3)) == 3


def test_fingerprint_is_stable_and_sensitive():
    a, b = generate_task(5), generate_task(6)
    assert splits.fingerprint(a) == splits.fingerprint(generate_task(5))
    assert splits.fingerprint(a) != splits.fingerprint(b)
    assert splits.split_hash([5, 6]) != splits.split_hash([6, 5])


def test_quick_dev_is_the_start_of_dev():
    assert splits.DEV_QUICK < splits.DEV_SIZE
    assert (
        splits.dev_seeds(splits.DEV_QUICK)
        == splits.dev_seeds(splits.DEV_QUICK + 10)[: splits.DEV_QUICK]
    )
