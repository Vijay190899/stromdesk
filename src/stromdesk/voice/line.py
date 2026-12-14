"""A telephone line for synthetic speech (VOICE.md; issue #24).

Clean TTS audio is turned into roughly what a call centre receives over a classic phone line:

1. resampled to 8 kHz,
2. band-limited to 300-3400 Hz (the telephone band),
3. optionally mixed with noise at a set signal-to-noise ratio,
4. companded and quantised to 8 bits with G.711 mu-law (Europe uses A-law; both are here).

The noise is seeded, so the same audio, settings and seed give the same output. Needs numpy
and scipy (the `voice` extra).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from typing import Literal

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

RATE = 8_000
BAND = (300.0, 3_400.0)
MU = 255.0
A = 87.6


@dataclass(frozen=True)
class LineSettings:
    codec: Literal["ulaw", "alaw", "none"] = "alaw"
    snr_db: float | None = 20.0  # None: no noise
    noise: Literal["white", "pink"] = "pink"

    def key(self) -> str:
        """A short description, part of the cache key of a transcribed turn."""
        snr = "clean" if self.snr_db is None else f"{self.noise}{self.snr_db:g}dB"
        return f"8k-{BAND[0]:g}-{BAND[1]:g}-{self.codec}-{snr}"


def resample(audio: np.ndarray, rate: int, to: int) -> np.ndarray:
    if rate == to:
        return audio.astype(np.float32)
    g = gcd(rate, to)
    return resample_poly(audio, to // g, rate // g).astype(np.float32)


def band_limit(audio: np.ndarray, rate: int = RATE) -> np.ndarray:
    sos = butter(4, BAND, btype="bandpass", fs=rate, output="sos")
    return sosfiltfilt(sos, audio).astype(np.float32)


def _pink(n: int, rng: np.random.Generator) -> np.ndarray:
    """Noise with power falling as 1/f: closer to room and line noise than white noise."""
    spectrum = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1] if n > 1 else 1.0
    return np.fft.irfft(spectrum / np.sqrt(f), n)


def add_noise(audio: np.ndarray, snr_db: float, kind: str = "pink", seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = _pink(len(audio), rng) if kind == "pink" else rng.standard_normal(len(audio))
    p_signal = float(np.mean(audio**2)) or 1e-12
    p_noise = float(np.mean(noise**2)) or 1e-12
    scale = np.sqrt(p_signal / (p_noise * 10 ** (snr_db / 10)))
    return (audio + scale * noise).astype(np.float32)


def mu_law(audio: np.ndarray) -> np.ndarray:
    """G.711 mu-law: compand, quantise to 8 bits, expand."""
    x = np.clip(audio, -1.0, 1.0)
    y = np.sign(x) * np.log1p(MU * np.abs(x)) / np.log1p(MU)
    q = np.round((y + 1) / 2 * 255) / 255 * 2 - 1
    return (np.sign(q) * np.expm1(np.abs(q) * np.log1p(MU)) / MU).astype(np.float32)


def a_law(audio: np.ndarray) -> np.ndarray:
    """G.711 A-law: compand, quantise to 8 bits, expand."""
    x = np.clip(audio, -1.0, 1.0)
    ax = np.abs(x)
    small = ax < 1 / A
    y = np.where(small, A * ax, 1 + np.log(np.maximum(A * ax, 1e-12))) / (1 + np.log(A))
    y = np.sign(x) * y
    q = np.round((y + 1) / 2 * 255) / 255 * 2 - 1
    aq = np.abs(q) * (1 + np.log(A))
    out = np.where(aq < 1, aq / A, np.exp(aq - 1) / A)
    return (np.sign(q) * out).astype(np.float32)


def phone_line(
    audio: np.ndarray, rate: int, settings: LineSettings | None = None, seed: int = 0
) -> np.ndarray:
    """The audio as heard at the far end of a phone line, at 8 kHz."""
    s = settings or LineSettings()
    x = band_limit(resample(np.asarray(audio, dtype=np.float32), rate, RATE))
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0:
        x = x / peak * 0.7  # leave headroom for the noise
    if s.snr_db is not None and len(x):
        x = add_noise(x, s.snr_db, s.noise, seed)
    if s.codec == "ulaw":
        x = mu_law(x)
    elif s.codec == "alaw":
        x = a_law(x)
    return np.clip(x, -1.0, 1.0).astype(np.float32)
