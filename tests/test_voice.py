"""The voice track without audio: voice pool, metrics, channel and runner, with fakes."""

from __future__ import annotations

import json
import sys
import textwrap
from datetime import date

import pytest

from stromdesk.env import run_episode, start
from stromdesk.evaluate import run_batch
from stromdesk.floors import oracle as oracle_policy
from stromdesk.splits import DEV_START, TEST_OFFSET
from stromdesk.tasks import generate_task
from stromdesk.voice import VoiceRequest
from stromdesk.voice.channel import VoiceChannel, cache_key
from stromdesk.voice.metrics import (
    contains,
    entity_hits,
    error_counts,
    normalise,
    rates,
    task_values,
)
from stromdesk.voice.speech import english_year, speakable
from stromdesk.voice.voices import (
    ALLOWED_LICENCES,
    POOL,
    Voice,
    check_allowed,
    split_of,
    voice_for,
    voices_for,
)

# voice pool -------------------------------------------------------------------------


def test_every_voice_in_the_pool_is_allowed():
    assert all(check_allowed(v) for v in POOL)
    with pytest.raises(ValueError):
        check_allowed(Voice("en_US-ryan-medium", "en", "CC BY-NC-SA 4.0", "x"))
    assert "CC BY-NC-SA 4.0" not in ALLOWED_LICENCES


def test_each_split_has_voices_in_both_languages_and_test_voices_are_held_out():
    for lang in ("de", "en"):
        train, test = voices_for(lang, "train"), voices_for(lang, "test")
        assert train and test
        assert not {v.id for v in train} & {v.id for v in test}
        assert voices_for(lang, "dev") == train


def test_voice_choice_is_fixed_by_task_and_language():
    assert split_of(5) == "train" and split_of(DEV_START) == "dev"
    assert split_of(TEST_OFFSET + 3) == "test"
    v = voice_for(DEV_START + 1, "de")
    assert v == voice_for(DEV_START + 1, "de") and v.language == "de"
    assert "test" in voice_for(TEST_OFFSET + 7, "en").splits
    assert len({voice_for(DEV_START + i, "en").id for i in range(60)}) > 3


# metrics ----------------------------------------------------------------------------


def test_normalise_joins_spoken_digits():
    assert normalise("Meine Kundennummer ist K 4 8 1 5 1 6 2.") == "meine kundennummer ist k4815162"
    assert normalise("K-4815162") == "k4815162"
    assert normalise("12.345 kWh") == "12345 kwh"


def test_normalise_reads_digit_words_units_and_spellings_as_whisper_writes_them():
    # Whisper sometimes writes digits read one by one as words (EXP-012).
    assert normalise("It's nine, seven, five, three, nine, eight, one.") == "it s 9753981"
    assert normalise("K null acht fünf") == "k085"
    assert normalise("23,456 kilowatt hours") == normalise("23456 kWh") == "23456 kwh"
    assert normalise("60454 Kilowattstunden") == "60454 kwh"
    assert normalise("my monthly instalment") == normalise("my monthly installment")
    # Number words that are not single digits, and words that only contain one, stay.
    assert normalise("twenty, someone, Eins") == "twenty someone 1"


def test_entities_are_found_when_digits_are_written_as_words():
    assert contains(
        "It ain't nine, seven, five, three, nine, eight, one.", "customer_id", "K-9753981"
    )
    assert contains("Kundennummer K vier acht eins fünf", "customer_id", "K-4815")
    assert not contains("nine seven five", "customer_id", "K-9753981")  # needs every digit


def test_error_rates():
    same = error_counts("Mein Zählerstand ist 12.345.", "mein zählerstand ist 12345")
    assert same["word_edits"] == 0 and same["char_edits"] == 0
    one = error_counts("ich bin am 3. Mai 1988 geboren", "ich bin am 3. Mai 1980 geboren")
    r = rates([same, one])
    assert r["wer"] == round(1 / 11, 4)
    assert r["cer"] > 0
    assert rates([]) == {"wer": None, "cer": None}


def test_entities_survive_or_not():
    assert contains("born on 3 May 1988", "birth_date", date(1988, 5, 3))
    assert contains("Kundennummer 4815162", "customer_id", "K-4815162")
    assert contains("Zähler 1MWE 2492 5279", "meter_number", "1MWE24925279")
    assert contains("60.454 kWh", "reading_kwh", 60454)
    assert not contains("1840 Euro", "installment_eur", 84)
    hits = entity_hits(
        "Ich bin am 3. Mai 1988 geboren, Kundennummer K 4 8 1 5 1 6 2.",
        "Ich bin am 3. Mai 1980 geboren, Kundennummer K4815162.",
        {"birth_date": date(1988, 5, 3), "customer_id": "K-4815162", "postcode": "04122"},
    )
    assert hits == [("birth_date", False), ("customer_id", True)]


def test_voice_metrics_of_episodes():
    from stromdesk.voice.metrics import voice_metrics

    plain = run_episode(3, oracle_policy(3))
    assert voice_metrics([plain])["turns"] == 0
    perfect = run_episode(3, oracle_policy(3), channel=lambda rs: [r.text for r in rs])
    m = voice_metrics([perfect])
    assert m["turns"] >= 2 and m["entity_accuracy"] == 1.0
    assert all(v["wer"] == 0 for v in m["by_language"].values())


def test_task_values_cover_what_the_caller_may_say():
    for seed in range(200):
        t = generate_task(seed)
        values = task_values(t)
        assert values["birth_date"] == t.knows["birth_date"]
        assert ("customer_id" in values) == (t.knows["customer_id"] is not None)
        if t.intent == "I5":
            assert values["iban"] == t.wants["iban"]


def test_identifiers_are_read_out_character_by_character():
    assert speakable("Kundennummer K-1440326.", "de") == "Kundennummer K 1 4 4 0 3 2 6."
    assert speakable("IBAN DE34 6359 9598 8096 3349 27, Inhaber", "de") == (
        "IBAN D E 3 4, 6 3 5 9, 9 5 9 8, 8 0 9 6, 3 3 4 9, 2 7, Inhaber"
    )
    assert speakable("account DE83337383015179938865 now", "en").startswith(
        "account D E 8 3, 3 3 7 3"
    )
    assert speakable("Zählernummer 1MWE24925279", "de") == "Zählernummer 1 M W E 2 4 9 2 5 2 7 9"
    assert speakable("Postleitzahl 04122", "de") == "Postleitzahl 0 4 1 2 2"
    assert speakable("my postcode is 04122", "en") == "my postcode is 0 4 1 2 2"
    assert speakable("60454 kWh am 11.04.2027, 173 Euro", "de") == (
        "60454 Kilowattstunden am 11.04.2027, 173 Euro"
    )
    assert speakable("born on 13 October 1977, read 300 kWh", "en") == (
        "born on 13 October nineteen seventy-seven, read 300 kilowatt hours"
    )
    assert (
        speakable("born on September 24, 1949.", "en")
        == "born on September 24, nineteen forty-nine."
    )
    assert [english_year(y) for y in (1900, 1905, 2000, 2003, 2010, 2027)] == [
        "nineteen hundred",
        "nineteen oh five",
        "two thousand",
        "two thousand and three",
        "twenty ten",
        "twenty twenty-seven",
    ]
    said = "Kundennummer K-1440326"
    assert normalise(speakable(said, "de")) == normalise(said)


# phone line (needs numpy and scipy) -------------------------------------------------


def test_phone_line_is_narrowband_quantised_and_seeded():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from stromdesk.voice.line import RATE, LineSettings, a_law, mu_law, phone_line

    rate = 22_050
    t = np.arange(rate) / rate
    tone = 0.5 * np.sin(2 * np.pi * 1_000 * t) + 0.3 * np.sin(2 * np.pi * 6_000 * t)
    out = phone_line(tone, rate, seed=1)
    assert len(out) == RATE and out.dtype == np.float32
    assert np.max(np.abs(out)) <= 1.0
    spectrum = np.abs(np.fft.rfft(phone_line(tone, rate, LineSettings(codec="none", snr_db=None))))
    freqs = np.fft.rfftfreq(RATE, 1 / RATE)
    assert spectrum[np.argmin(np.abs(freqs - 1_000))] > 100 * spectrum[freqs > 3_900].max()
    assert np.array_equal(out, phone_line(tone, rate, seed=1))
    assert not np.array_equal(out, phone_line(tone, rate, seed=2))
    x = np.linspace(-1, 1, 1001, dtype=np.float32)
    for codec in (mu_law, a_law):
        y = codec(x)
        assert len(np.unique(y)) <= 256 and np.max(np.abs(y - x)) < 0.05
    assert LineSettings().key() != LineSettings(snr_db=None).key()


def test_noise_level_matches_the_requested_snr():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from stromdesk.voice.line import add_noise

    x = np.sin(np.linspace(0, 200, 8_000)).astype(np.float32)
    for kind in ("white", "pink"):
        noisy = add_noise(x, 10.0, kind, seed=3)
        snr = 10 * np.log10(np.mean(x**2) / np.mean((noisy - x) ** 2))
        assert abs(snr - 10.0) < 0.1


# channel with a fake worker ---------------------------------------------------------

FAKE_WORKER = textwrap.dedent(
    """
    import json, sys
    print(json.dumps({"settings": "fake-v1"}), flush=True)
    for line in sys.stdin:
        items = json.loads(line)["items"]
        out = [{"transcript": i["text"].upper(), "audio_seconds": 1.0} for i in items]
        print(json.dumps({"results": out}), flush=True)
    """
)


@pytest.fixture
def channel(tmp_path):
    worker = tmp_path / "worker.py"
    worker.write_text(FAKE_WORKER)
    with VoiceChannel([sys.executable, str(worker)], cache=tmp_path / "cache.jsonl") as ch:
        yield ch


def _request(text, seed=0):
    return VoiceRequest(text, "en", voice_for(DEV_START, "en"), seed)


def test_channel_transcribes_in_batches_and_caches(channel, tmp_path):
    assert channel([_request("hi"), _request("bye"), _request("hi")]) == ["HI", "BYE", "HI"]
    assert channel.stats["batches"] == 1 and channel.stats["cache_hits"] == 1
    assert channel([_request("hi")]) == ["HI"]
    assert channel.stats["batches"] == 1
    lines = (tmp_path / "cache.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["transcript"] == "HI"
    assert cache_key(_request("hi"), "a") != cache_key(_request("hi", seed=1), "a")


def test_cache_is_reused_by_a_new_channel(channel, tmp_path):
    channel([_request("hello")])
    worker = tmp_path / "worker.py"
    with VoiceChannel([sys.executable, str(worker)], cache=tmp_path / "cache.jsonl") as again:
        assert again([_request("hello")]) == ["HELLO"]
        assert again.stats["batches"] == 0


def test_dead_worker_is_an_error(tmp_path):
    with pytest.raises(RuntimeError):
        VoiceChannel([sys.executable, "-c", "pass"])


# the environment and the runner on the voice track ----------------------------------


def _turns(*turns):
    """A fake agent model replaying fixed turns (Qwen3 JSON tool calls)."""

    def generate(chats):
        return [turns[min(sum(m["role"] == "assistant" for m in c), len(turns) - 1)] for c in chats]

    return generate


def _say(text):
    call = {"name": "reply_to_customer", "arguments": {"message": text}}
    return f"<tool_call>\n{json.dumps(call)}\n</tool_call>"


def _garble(requests):
    """A fake channel that mishears every digit 1 as 7."""
    _garble.calls.append(len(requests))
    assert all(isinstance(r, VoiceRequest) for r in requests)
    return [r.text.replace("1", "7") for r in requests]


def test_single_episode_hears_transcripts():
    _garble.calls = []
    env = run_episode(3, oracle_policy(3), channel=_garble)
    customer = [m for m in env.episode.messages if m.role == "customer"]
    assert all(m.heard == speakable(m.text, m.language).replace("1", "7") for m in customer)
    assert env.result.reward == 1.0  # the oracle acts on hidden facts, not on what it hears


def test_run_batch_sends_every_customer_turn_through_the_channel():
    _garble.calls = []
    agent = _turns(_say("Hello, I am an AI assistant. Your customer number?"), "Goodbye.")
    seeds = [s for s in range(40) if not generate_task(s).switch_to][:5]
    envs = run_batch(seeds, agent, voice=_garble)
    assert _garble.calls == [5, 5]  # openings, then one round of answers
    env = envs[0]
    first, second = env.episode.messages[0], env.episode.messages[2]
    assert first.heard == speakable(first.text, first.language).replace("1", "7")
    assert second.role == "customer" and second.heard == speakable(
        second.text, second.language
    ).replace("1", "7")


def test_voice_without_a_channel_fails_loudly():
    from stromdesk.evaluate import _resolve

    env, _ = start(0, voice=True)
    with pytest.raises(RuntimeError):
        env._resolve_one(env._voice_request("hello"))
    with pytest.raises(RuntimeError):
        _resolve({0: env._opening_request()}, None, None)
