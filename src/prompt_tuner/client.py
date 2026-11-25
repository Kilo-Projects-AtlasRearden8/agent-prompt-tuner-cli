"""Minimal client for OpenAI-compatible chat/completions endpoints.

Works with Ollama (http://localhost:11434/v1) and any OpenAI API-shaped
endpoint. No API keys are required by default; the endpoint is configured
entirely through --endpoint/--model on the command line.

The client uses only the Python standard library so this tool stays
dependency-free and easy to run in air-gapped or beginner environments.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass
class ChatMessage:
    role: str
    content: str


def _message_to_dict(message: Any) -> dict[str, str]:
    if isinstance(message, dict):
        return {"role": str(message.get("role", "user")), "content": str(message.get("content", ""))}
    return {"role": message.role, "content": message.content}


class OpenAICompatibleClient:
    """Thin wrapper around an OpenAI-compatible /v1/chat/completions endpoint."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "llama3.2",
        timeout: float = 60.0,
        session=None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        # Injectable session for tests: object with .post(url, payload) -> dict
        self._session = session

    def chat(
        self,
        messages,
        model=None,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> dict[str, Any]:
        model = model or self.model
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                _message_to_dict(m) for m in messages
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        url = f"{self.base_url}/chat/completions"
        if self._session is not None:
            return self._session.post(url, payload)
        return self._post(url, payload)

    def complete(self, prompt: str, model=None, **kwargs) -> dict[str, Any]:
        return self.chat([ChatMessage("user", prompt)], model=model, **kwargs)

    def text(self, prompt: str, model=None, **kwargs) -> str:
        result = self.complete(prompt, model=model, **kwargs)
        try:
            return result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(
                f"Unexpected completion response: {result!r}"
            ) from exc

    def _post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read()
        except urllib.error.URLError as exc:
            raise ConnectionError(
                f"Could not reach endpoint {url}: {exc}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Endpoint {url} did not return valid JSON: {exc}"
            ) from exc
        return json.loads(body.decode("utf-8"))
