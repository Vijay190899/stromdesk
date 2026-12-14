"""Stage 0 check (issue #7): Piper TTS -> telephone line -> faster-whisper round trip.

Runs in a separate voice tool environment (see ADR-0015):

    uv venv --python 3.12 ~/.venvs/voice
    VIRTUAL_ENV=~/.venvs/voice uv pip install faster-whisper==1.2.1 piper-tts==1.9.1 \
        scipy soundfile nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
    python -m piper.download_voices de_DE-thorsten-medium ... --data-dir ~/voices
    N=~/.venvs/voice/lib/python3.12/site-packages/nvidia
    LD_LIBRARY_PATH=$N/cublas/lib:$N/cudnn/lib ~/.venvs/voice/bin/python \
        scripts/stage0/check_voice.py --voices-dir ~/voices \
        --out docs/results/stage0/exp-005-voice.json

CTranslate2 4.9 is built against CUDA 12 and cuDNN 9, while the training stack uses
CUDA 13, so the voice environment carries its own CUDA 12 libraries.

Piper is GPL-3.0 licensed, so it is only ever run as a separate program
(`python -m piper`), never imported (ADR-0015).

For each sentence and voice: synthesize, keep a clean copy and a telephone copy
(8 kHz, 300-3400 Hz band, G.711 mu-law), transcribe both, and check whether the
numbers a customer said survive the trip.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from datetime import date
from math import gcd
from pathlib import Path

# Text as a caller would say it: IDs and IBAN digits are spoken one by one.
SENTENCES = {
    "de": [
        ("Mein Zählerstand ist 12.345 Kilowattstunden.", "12345"),
        ("Meine Kundennummer ist K 4 8 1 5 1 6 2.", "4815162"),
        ("Ich bin am 3. Mai 1988 geboren.", "1988"),
        ("Die letzten vier Ziffern meiner IBAN sind 7 2 0 9.", "7209"),
        ("Der Abschlag soll ab Februar 84 Euro betragen.", "84"),
        ("Die Marktlokation ist 5 1 2 3 4 5 6 7 8 9 0.", "51234567890"),
    ],
    "en": [
        ("My meter reading is 23,456 kilowatt hours.", "23456"),
        ("My customer number is K 7 3 1 9 2 8 4.", "7319284"),
        ("I was born on the 14th of July 1975.", "1975"),
        ("The last four digits of my IBAN are 3 3 0 1.", "3301"),
        ("Please set my monthly payment to 92 euros from March.", "92"),
        ("The market location ID is 5 0 9 8 7 6 5 4 3 2 1.", "50987654321"),
    ],
}
VOICES = {
    "de_DE-thorsten-medium": ("de", "CC0"),
    "de_DE-kerstin-low": ("de", "CC0"),
    "en_US-ljspeech-medium": ("en", "public domain"),
    "en_GB-alba-medium": ("en", "CC-BY-4.0"),
}


def synthesize(voice: Path, text: str, out: Path) -> float:
    start = time.perf_counter()
    subprocess.run(
        [sys.executable, "-m", "piper", "-m", str(voice), "-f", str(out)],
        input=text.encode(),
        check=True,
        capture_output=True,
    )
    return time.perf_counter() - start


def telephone(audio, rate: int):
    """8 kHz, 300-3400 Hz band, G.711 mu-law: a plain landline call."""
    import numpy as np
    from scipy.signal import butter, resample_poly, sosfilt

    g = gcd(8000, rate)
    x = resample_poly(audio, 8000 // g, rate // g)
    x = sosfilt(butter(4, [300, 3400], btype="band", fs=8000, output="sos"), x)
    x = np.clip(x / (np.abs(x).max() + 1e-9), -1, 1)
    mu = 255.0
    q = np.round(np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu) * 127) / 127
    return (np.sign(q) * np.expm1(np.abs(q) * np.log1p(mu)) / mu).astype("float32"), 8000


def to_16k(audio, rate: int):
    """Whisper's input rate. Passing an array skips faster-whisper's PyAV decoder, whose
    1.2.1 call (`metadata_errors=`) fails on current PyAV releases."""
    from scipy.signal import resample_poly

    g = gcd(16000, rate)
    return resample_poly(audio, 16000 // g, rate // g).astype("float32")


def words(text: str) -> list[str]:
    """Lower-cased words; a spoken digit run ("K 4 8 1", "12.345", "K7-319-284") is one word,
    so writing an ID with or without spaces is not counted as an error."""
    text = text.lower()
    text = re.sub(r"(?<=\d)[\s.,-]+(?=\d)", "", text)
    text = re.sub(r"\b([a-z])[\s-]+(?=\d)", r"\1", text)
    return re.sub(r"[^\w\s]", " ", text).split()


def wer(ref: str, hyp: str) -> float:
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(len(r), 1)


def gpu_used_mib() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    )
    return int(out.stdout.split()[0]) if out.returncode == 0 else -1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voices-dir", type=Path, required=True)
    parser.add_argument("--asr", default="large-v3-turbo")
    parser.add_argument("--compute-type", default="int8_float16")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    import ctranslate2
    import faster_whisper
    import soundfile as sf
    from faster_whisper import WhisperModel

    before = gpu_used_mib()
    start = time.perf_counter()
    asr = WhisperModel(args.asr, device="cuda", compute_type=args.compute_type)
    load_seconds = time.perf_counter() - start
    asr_mib = gpu_used_mib() - before

    rows, tts_time, tts_audio = [], 0.0, 0.0
    asr_time = {"clean": 0.0, "phone": 0.0}
    asr_audio = {"clean": 0.0, "phone": 0.0}
    with tempfile.TemporaryDirectory() as tmp:
        for voice, (lang, licence) in VOICES.items():
            model = args.voices_dir / f"{voice}.onnx"
            for i, (text, entity) in enumerate(SENTENCES[lang]):
                wav = Path(tmp) / f"{voice}-{i}.wav"
                tts_time += synthesize(model, text, wav)
                audio, rate = sf.read(wav, dtype="float32")
                tts_audio += len(audio) / rate
                variants = {"clean": (audio, rate), "phone": telephone(audio, rate)}
                row = {"voice": voice, "licence": licence, "lang": lang, "text": text}
                for cond, (a, r) in variants.items():
                    t = time.perf_counter()
                    segments, _ = asr.transcribe(to_16k(a, r), language=lang, beam_size=5)
                    hyp = " ".join(s.text.strip() for s in segments)
                    asr_time[cond] += time.perf_counter() - t
                    asr_audio[cond] += len(a) / r
                    digits = re.sub(r"\D", "", hyp)
                    row[cond] = {
                        "transcript": hyp,
                        "wer": round(wer(text, hyp), 3),
                        "entity_ok": entity in digits,
                    }
                rows.append(row)

    def summary(cond: str, lang: str | None = None) -> dict:
        sel = [r for r in rows if lang is None or r["lang"] == lang]
        return {
            "n": len(sel),
            "entity_accuracy": round(sum(r[cond]["entity_ok"] for r in sel) / len(sel), 3),
            "mean_wer": round(sum(r[cond]["wer"] for r in sel) / len(sel), 3),
        }

    report = {
        "check": "voice-round-trip",
        "date": date.today().isoformat(),
        "tts": "piper-tts 1.9.1 (CLI, CPU)",
        "asr": f"faster-whisper {faster_whisper.__version__} {args.asr} {args.compute_type}",
        "ctranslate2": ctranslate2.__version__,
        "asr_load_seconds": round(load_seconds, 1),
        "asr_gpu_memory_mib": asr_mib,
        "tts_rtf_incl_process_start": round(tts_time / tts_audio, 3),
        "asr_rtf": {c: round(asr_time[c] / asr_audio[c], 3) for c in asr_time},
        "summary": {
            c: {"all": summary(c), "de": summary(c, "de"), "en": summary(c, "en")}
            for c in ("clean", "phone")
        },
        "rows": rows,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
