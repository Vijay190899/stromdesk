"""The voice track: customer turns spoken, sent over a phone line and transcribed (VOICE.md).

`VoiceRequest` is what an episode yields when a customer turn has to go through the voice
channel; a runner answers it with the transcript (see `evaluate.run_batch`). The audio work
itself happens in a worker process in the voice tool environment (`scripts/voice/worker.py`,
ADR-0015, ADR-0018).
"""

from __future__ import annotations

from dataclasses import dataclass

from stromdesk.domain import Language
from stromdesk.voice.voices import Voice


@dataclass(frozen=True)
class VoiceRequest:
    text: str  # what the customer says
    language: Language
    voice: Voice
    seed: int  # seeds the line noise


__all__ = ["VoiceRequest"]
