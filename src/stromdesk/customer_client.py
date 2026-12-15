"""The customer model behind an HTTP server (issue #19).

Benchmark runs with a model customer need two models at once: the agent under test and the
caller. The caller's model runs in its own OpenAI-compatible server (`vllm serve`), which
stays up across runs, and `HTTPCustomer` sends it the batched requests of `run_batch`.
Only the standard library is used, so the module works in every environment of the project.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from stromdesk.llm_customer import CustomerRequest


class HTTPCustomer:
    """Answers `CustomerRequest`s with the model served at `url` (".../v1")."""

    def __init__(
        self,
        url: str,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 160,
        workers: int = 64,
        timeout: float = 120.0,
        attempts: int = 4,
        wait: float = 2.0,
    ) -> None:
        self.url, self.model = url.rstrip("/"), model
        self.temperature, self.max_tokens = temperature, max_tokens
        self.workers, self.timeout = workers, timeout
        self.attempts, self.wait = attempts, wait
        self.stats = {"batches": 0, "requests": 0, "retries": 0}

    def _send(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body).encode()
        headers = {"Content-Type": "application/json"}
        for attempt in range(1, self.attempts + 1):
            request = urllib.request.Request(self.url + path, data=data, headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.load(response)
            except urllib.error.HTTPError as error:
                if error.code < 500:  # a bad request stays bad
                    raise RuntimeError(f"{path}: {error.code} {error.read()[:300]!r}") from error
                failure: Exception = error
            except OSError as error:  # refused, reset, timed out
                failure = error
            if attempt < self.attempts:
                self.stats["retries"] += 1
                time.sleep(self.wait * attempt)
        raise RuntimeError(f"{path}: no answer after {self.attempts} attempts") from failure

    def check(self) -> None:
        """Fail early if the server does not serve the expected model."""
        served = [m["id"] for m in self._send("/models")["data"]]
        if self.model not in served:
            raise RuntimeError(f"the server has {served}, not {self.model}")

    def _answer(self, request: CustomerRequest) -> str:
        out = self._send(
            "/chat/completions",
            {
                "model": self.model,
                "messages": request.messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "seed": request.seed,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        return out["choices"][0]["message"]["content"] or ""

    def __call__(self, requests: Sequence[CustomerRequest]) -> list[str]:
        self.stats["batches"] += 1
        self.stats["requests"] += len(requests)
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(self._answer, requests))
