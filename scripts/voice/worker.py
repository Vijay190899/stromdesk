"""Voice worker: customer text -> Piper TTS -> phone line -> faster-whisper (ADR-0018, #26).

Runs as a separate process in the voice tool environment (ADR-0015), started by
`stromdesk.voice.channel.VoiceChannel`. Protocol on standard input and output, one JSON
object per line:

- on start the worker writes `{"settings": ..., ...}`: everything that changes what is heard;
- then for every input line `{"items": [{"text", "language", "model", "speaker", "seed"}]}`
  it writes `{"results": [{"transcript", "audio_seconds"}]}`, in the same order.

Logs go to standard error. Piper is GPL-3.0 and is only run as a program (`python -m piper`),
one call per voice and batch, writing one WAV per input line (ADR-0015).

Setup, once (voices from rhasspy/piper-voices, see `stromdesk.voice.voices`):

    VIRTUAL_ENV=~/.venvs/voice uv pip install --no-deps -e .
    ~/.venvs/voice/bin/python -m piper.download_voices de_DE-mls-medium ... --data-dir ~/voices
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

ASR_MODEL = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
ASR_REVISION = "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"


def log(*parts) -> None:
    print(*parts, file=sys.stderr, flush=True)


def synthesize(
    voices_dir: Path, model: str, speaker: int, texts: list[str], out: Path
) -> list[Path]:
    """One WAV per text, in order."""
    out.mkdir(parents=True)
    src = out / "input.txt"
    src.write_text("\n".join(" ".join(t.split()) for t in texts) + "\n", encoding="utf-8")
    wavs = out / "wav"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "piper",
            "-m",
            str(voices_dir / f"{model}.onnx"),
            "-s",
            str(speaker),
            "-i",
            str(src),
            "-d",
            str(wavs),
        ],
        check=True,
        capture_output=True,
    )
    files = sorted(wavs.glob("*.wav"))
    if len(files) != len(texts):
        raise RuntimeError(f"piper wrote {len(files)} files for {len(texts)} lines ({model})")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voices-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--codec", choices=["alaw", "ulaw", "none"], default="alaw")
    parser.add_argument("--snr-db", type=float, default=20.0, help="negative: no noise")
    parser.add_argument("--noise", choices=["pink", "white"], default="pink")
    args = parser.parse_args()

    import soundfile as sf
    from faster_whisper import WhisperModel

    from stromdesk.voice.line import LineSettings, phone_line, resample

    line = LineSettings(args.codec, None if args.snr_db < 0 else args.snr_db, args.noise)
    compute = "int8_float16" if args.device == "cuda" else "int8"
    model = WhisperModel(ASR_MODEL, device=args.device, compute_type=compute, revision=ASR_REVISION)
    # Warm up: the first transcription allocates the ASR model's working memory. Doing it
    # before announcing readiness means a vLLM engine started afterwards sees the real
    # free memory (Whisper pads every input to 30 s, so later calls need no more).
    import numpy as np

    warm = np.random.default_rng(0).normal(0, 0.01, 16_000 * 5).astype(np.float32)
    list(model.transcribe(warm, language="de", beam_size=args.beam_size)[0])
    piper = importlib.metadata.version("piper-tts")
    settings = (
        f"piper-{piper}|{line.key()}|{ASR_MODEL}@{ASR_REVISION[:12]}|{args.device}-{compute}"
        f"|beam{args.beam_size}"
    )
    print(
        json.dumps(
            {
                "settings": settings,
                "line": line.key(),
                "asr": ASR_MODEL,
                "asr_revision": ASR_REVISION,
                "device": args.device,
                "compute_type": compute,
                "tts": f"piper-tts {piper}",
            }
        ),
        flush=True,
    )
    log("voice worker ready:", settings)

    for raw in sys.stdin:
        items = json.loads(raw)["items"]
        start = time.perf_counter()
        groups: dict[tuple[str, int], list[int]] = defaultdict(list)
        for i, it in enumerate(items):
            groups[(it["model"], int(it["speaker"]))].append(i)
        results: list[dict | None] = [None] * len(items)
        with tempfile.TemporaryDirectory() as tmp:
            for n, ((voice, speaker), idx) in enumerate(groups.items()):
                files = synthesize(
                    args.voices_dir,
                    voice,
                    speaker,
                    [items[i]["text"] for i in idx],
                    Path(tmp) / str(n),
                )
                for i, f in zip(idx, files, strict=True):
                    audio, rate = sf.read(str(f), dtype="float32")
                    heard = phone_line(audio, rate, line, seed=int(items[i]["seed"]))
                    segments, _ = model.transcribe(
                        resample(heard, 8_000, 16_000),
                        language=items[i]["language"],
                        beam_size=args.beam_size,
                        condition_on_previous_text=False,
                        vad_filter=False,
                    )
                    text = " ".join(s.text.strip() for s in segments).strip()
                    results[i] = {"transcript": text, "audio_seconds": round(len(audio) / rate, 2)}
        print(json.dumps({"results": results}, ensure_ascii=False), flush=True)
        log(f"batch of {len(items)} in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
