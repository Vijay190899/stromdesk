"""The pool of customer voices for the voice track (VOICE.md, ADR-0012; issue #23).

Every voice records its engine, model, speaker and licence. Only licences on the allow-list
can be used: they put no conditions on the generated speech beyond attribution. Licences are
taken from each voice's MODEL_CARD in the `rhasspy/piper-voices` repository (checked
2026-12-14).

Not used, and why:

- `en_US-ryan`, `de_DE-pavoque`: CC BY-NC-SA 4.0 (non-commercial).
- `en_GB-northern_english_male`: CC BY-SA 4.0 (share-alike).
- `en_US-lessac`: Blizzard 2013 licence (research only).
- `en_US-amy`, `de_DE-eva_k`, `de_DE-ramona`, `de_DE-karlsson`: the card names no licence.
- `de_DE-mls-medium` (CC BY 4.0): allowed, but its speech is hard to understand even without
  the phone line (24-44 % WER on clean audio against 0-6 % for Thorsten; EXP-012), so it
  would measure the TTS, not the agent.

German has few usable voices: Thorsten in five moods for train and dev, Kerstin and one more
Thorsten mood for test. More German speakers are a v0.2 item.

Some voices and speakers appear only in the test split, so a model cannot do well on the
voice track by getting used to one voice.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

from stromdesk.domain import Language
from stromdesk.splits import DEV_START, TEST_OFFSET

Split = Literal["train", "dev", "test"]

ALLOWED_LICENCES = frozenset({"CC0", "public domain", "CC BY 4.0"})


@dataclass(frozen=True)
class Voice:
    model: str  # Piper model name, e.g. "de_DE-thorsten-medium"
    language: Language
    licence: str
    source: str  # where the licence is stated
    speaker: int = 0  # speaker id of a multi-speaker model
    splits: frozenset[str] = frozenset({"train", "dev"})
    engine: str = "piper"

    @property
    def id(self) -> str:
        return f"{self.engine}:{self.model}#{self.speaker}"


def _card(lang: str, locale: str, name: str, quality: str) -> str:
    return (
        "https://huggingface.co/rhasspy/piper-voices/blob/main/"
        f"{lang}/{locale}/{name}/{quality}/MODEL_CARD"
    )


_TRAIN_DEV = frozenset({"train", "dev"})
_TEST = frozenset({"test"})


def _multi(
    model: str, lang: Language, licence: str, source: str, train_dev: range, test: range
) -> list[Voice]:
    return [Voice(model, lang, licence, source, s, _TRAIN_DEV) for s in train_dev] + [
        Voice(model, lang, licence, source, s, _TEST) for s in test
    ]


_EMOTIONAL = _card("de", "de_DE", "thorsten_emotional", "medium")

POOL: tuple[Voice, ...] = (
    Voice("de_DE-thorsten-medium", "de", "CC0", _card("de", "de_DE", "thorsten", "medium")),
    # thorsten_emotional speakers: 0 amused, 1 angry, 4 neutral, 5 sleepy, 6 surprised.
    # 2 disgusted, 3 drunk and 7 whisper are not used: no caller sounds like that.
    *(Voice("de_DE-thorsten_emotional-medium", "de", "CC0", _EMOTIONAL, s) for s in (0, 1, 4, 5)),
    Voice("de_DE-thorsten_emotional-medium", "de", "CC0", _EMOTIONAL, 6, _TEST),
    Voice("de_DE-kerstin-low", "de", "CC0", _card("de", "de_DE", "kerstin", "low"), splits=_TEST),
    Voice(
        "en_US-ljspeech-medium", "en", "public domain", _card("en", "en_US", "ljspeech", "medium")
    ),
    Voice("en_US-joe-medium", "en", "CC0", _card("en", "en_US", "joe", "medium")),
    Voice("en_GB-alba-medium", "en", "CC BY 4.0", _card("en", "en_GB", "alba", "medium")),
    Voice(
        "en_GB-cori-medium",
        "en",
        "CC BY 4.0",
        _card("en", "en_GB", "cori", "medium"),
        splits=_TEST,
    ),
    *_multi(
        "en_US-libritts_r-medium",
        "en",
        "CC BY 4.0",
        _card("en", "en_US", "libritts_r", "medium"),
        range(0, 12),
        range(12, 18),
    ),
)


def check_allowed(voice: Voice) -> Voice:
    """The voice, if its licence is on the allow-list; otherwise an error."""
    if voice.licence not in ALLOWED_LICENCES:
        raise ValueError(f"{voice.model}: licence {voice.licence!r} is not allowed")
    return voice


def split_of(task_seed: int) -> Split:
    if task_seed >= TEST_OFFSET:
        return "test"
    return "dev" if task_seed >= DEV_START else "train"


def voices_for(language: Language, split: Split) -> list[Voice]:
    return [check_allowed(v) for v in POOL if v.language == language and split in v.splits]


def voice_for(task_seed: int, language: Language) -> Voice:
    """The voice of a task's caller in `language`: fixed by the task seed, from its split's pool."""
    pool = voices_for(language, split_of(task_seed))
    digest = hashlib.sha256(f"voice-{task_seed}-{language}".encode()).digest()
    return pool[int.from_bytes(digest[:8], "big") % len(pool)]
