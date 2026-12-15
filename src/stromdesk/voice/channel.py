"""The client side of the voice channel (ADR-0018; issue #26).

`VoiceChannel` starts the voice worker (`scripts/voice/worker.py`) as a separate process in
the voice tool environment and talks to it over its standard input and output, one JSON line
per batch. The worker announces its settings first (TTS engine, phone line, ASR model); these
are part of the cache key, so a cached transcript is reused only under the same settings.

The cache is a JSON-lines file: one transcript per (text, language, voice, seed, settings).
Piper's output varies slightly between runs (EXP-005), so the cache is also what makes a
rerun of the voice track hear exactly the same thing.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from stromdesk.voice import VoiceRequest


def cache_key(request: VoiceRequest, settings: str) -> str:
    raw = json.dumps(
        [request.text, request.language, request.voice.id, request.seed, settings],
        ensure_ascii=False,
    )
    return hashlib.sha256(raw.encode()).hexdigest()


class VoiceChannel:
    """Callable: a batch of voice requests in, their transcripts out."""

    def __init__(
        self,
        command: Sequence[str],
        cache: Path | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.process = subprocess.Popen(
            list(command),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        hello = json.loads(self._read())
        self.settings: str = hello["settings"]
        self.info: dict[str, Any] = hello
        self.cache_path = cache
        self.cache: dict[str, str] = {}
        if cache is not None and cache.exists():
            for line in cache.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.cache[row["key"]] = row["transcript"]
        self.stats = {"requests": 0, "cache_hits": 0, "batches": 0, "audio_seconds": 0.0}

    def _read(self) -> str:
        assert self.process.stdout is not None
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"voice worker stopped (exit code {self.process.poll()})")
        return line

    def __call__(self, requests: Sequence[VoiceRequest]) -> list[str]:
        keys = [cache_key(r, self.settings) for r in requests]
        self.stats["requests"] += len(requests)
        todo = {}
        for k, r in zip(keys, requests, strict=True):
            if k not in self.cache:
                todo.setdefault(k, r)
        self.stats["cache_hits"] += len(requests) - len(todo)
        if todo:
            items = [
                {
                    "text": r.text,
                    "language": r.language,
                    "model": r.voice.model,
                    "speaker": r.voice.speaker,
                    "seed": r.seed,
                }
                for r in todo.values()
            ]
            assert self.process.stdin is not None
            self.process.stdin.write(json.dumps({"items": items}, ensure_ascii=False) + "\n")
            self.process.stdin.flush()
            results = json.loads(self._read())["results"]
            self.stats["batches"] += 1
            rows = []
            for k, res in zip(todo, results, strict=True):
                self.cache[k] = res["transcript"]
                self.stats["audio_seconds"] += res.get("audio_seconds", 0.0)
                rows.append(
                    json.dumps({"key": k, "transcript": res["transcript"]}, ensure_ascii=False)
                )
            if self.cache_path is not None:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with self.cache_path.open("a", encoding="utf-8") as f:
                    f.write("\n".join(rows) + "\n")
        return [self.cache[k] for k in keys]

    @classmethod
    def local(  # pragma: no cover - needs the voice environment and its models
        cls,
        worker: Path,
        cache: Path | None = None,
        python: str | None = None,
        voices_dir: str | None = None,
        device: str = "cuda",
    ) -> VoiceChannel:
        """The worker script in the voice tool environment of this machine (ADR-0015)."""
        python = python or str(Path.home() / ".venvs/voice/bin/python")
        voices_dir = voices_dir or str(Path.home() / "voices")
        nvidia = Path(python).parent.parent / "lib/python3.12/site-packages/nvidia"
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = f"{nvidia}/cublas/lib:{nvidia}/cudnn/lib"
        command = [python, str(worker), "--voices-dir", voices_dir, "--device", device]
        return cls(command, cache=cache, env=env)

    def close(self) -> None:
        if self.process.poll() is None:
            assert self.process.stdin is not None
            self.process.stdin.close()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()

    def __enter__(self) -> VoiceChannel:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
