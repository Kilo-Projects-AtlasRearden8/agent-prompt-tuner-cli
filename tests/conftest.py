"""Fixtures for prompt-tuner tests.

Tests use a mock endpoint: no API keys, no network to real providers.
Two styles are provided:
  * fake_session - a scripted stand-in for OpenAICompatibleClient (fast, deterministic)
  * mock_endpoint - a real localhost HTTP server exercising urllib end-to-end
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from unittest.mock import MagicMock

import pytest

from prompt_tuner.client import OpenAICompatibleClient


class _FakeSession:
    """Scripted session: .post(url, payload) returns canned responses."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((url, payload))
        if not self._responses:
            return {"choices": [{"message": {"content": ""}}]}
        return self._responses.pop(0)


@pytest.fixture
def fake_session():
    return _FakeSession


@pytest.fixture
def client(fake_session):
    session = fake_session([])
    return OpenAICompatibleClient(
        base_url="http://mock/v1", model="mock-model", session=session
    )


class MockHandler(BaseHTTPRequestHandler):
    """Real HTTP server returning canned chat/completions responses."""

    responses: list[dict[str, Any]] = []
    calls: list[tuple[str, bytes]] = []
    lock = threading.Lock()

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        with MockHandler.lock:
            MockHandler.calls.append((self.path, body))
        if MockHandler.responses:
            payload = MockHandler.responses.pop(0)
        else:
            payload = {"choices": [{"message": {"content": "mock-response"}}]}
        body_bytes = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body_bytes)))
        self.end_headers()
        self.wfile.write(body_bytes)

    def log_message(self, *args):  # noqa: ARG002
        pass


@pytest.fixture
def mock_endpoint():
    """Spin up a real localhost HTTP server; returns (base_url, handler_class)."""
    MockHandler.responses = []
    MockHandler.calls = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}/v1", MockHandler
    finally:
        server.shutdown()
        server.server_close()
