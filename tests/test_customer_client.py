"""The HTTP customer against a local fake server (no GPU)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

import pytest

from stromdesk.customer_client import HTTPCustomer
from stromdesk.evaluate import run_batch
from stromdesk.llm_customer import CustomerRequest, LLMCustomer


@pytest.fixture
def server():
    """Echoes the seed of each request; `fail` holds status codes to answer with first."""

    class Handler(BaseHTTPRequestHandler):
        fail: ClassVar[list[int]] = []
        seen: ClassVar[list[dict]] = []

        def _json(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            self._json(200, {"data": [{"id": "caller"}]})

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if Handler.fail:
                return self._json(Handler.fail.pop(), {"error": "no"})
            Handler.seen.append(body)
            text = f"seed {body['seed']} [END]"
            self._json(200, {"choices": [{"message": {"content": text}}]})

        def log_message(self, *args) -> None:
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    Handler.url = f"http://127.0.0.1:{httpd.server_port}/v1"
    yield Handler
    httpd.shutdown()
    httpd.server_close()


def requests(n: int) -> list[CustomerRequest]:
    return [CustomerRequest([{"role": "user", "content": "Hi"}], seed=i) for i in range(n)]


def test_answers_come_back_in_order(server):
    client = HTTPCustomer(server.url, "caller", workers=8)
    assert client(requests(20)) == [f"seed {i} [END]" for i in range(20)]
    assert client.stats == {"batches": 1, "requests": 20, "retries": 0}
    assert server.seen[0]["temperature"] == 0.7
    assert server.seen[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_server_errors_are_retried_and_then_reported(server):
    client = HTTPCustomer(server.url, "caller", attempts=2, wait=0)
    server.fail[:] = [503]
    assert client(requests(1)) == ["seed 0 [END]"]
    assert client.stats["retries"] == 1
    server.fail[:] = [500, 500]
    with pytest.raises(RuntimeError, match="no answer after 2 attempts"):
        client(requests(1))


def test_a_bad_request_is_not_retried(server):
    client = HTTPCustomer(server.url, "caller", wait=0)
    server.fail[:] = [400]
    with pytest.raises(RuntimeError, match="400"):
        client(requests(1))
    assert client.stats["retries"] == 0


def test_check_names_the_served_models(server):
    HTTPCustomer(server.url, "caller").check()
    with pytest.raises(RuntimeError, match="not other"):
        HTTPCustomer(server.url, "other").check()


def test_no_server_is_an_error():
    with pytest.raises(RuntimeError, match="no answer"):
        HTTPCustomer("http://127.0.0.1:9/v1", "caller", attempts=1, timeout=2).check()


def test_plays_episodes_in_run_batch(server):
    turns = iter(
        [
            "<tool_call>\n<function=reply_to_customer>\n<parameter=message>\nHello?\n"
            "</parameter>\n</function>\n</tool_call>",
            "Bye",
        ]
    )
    texts = {}

    def agent(chats):
        texts.setdefault("chats", []).append(chats)
        turn = next(turns)
        return [turn] * len(chats)

    envs = run_batch(
        [1, 2],
        agent,
        customer_factory=lambda task: LLMCustomer(task, sim_seed=1),
        customer_generate=HTTPCustomer(server.url, "caller"),
    )
    assert all(env.result is not None for env in envs)
