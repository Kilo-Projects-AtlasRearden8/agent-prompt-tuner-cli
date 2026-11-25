"""Tests for OpenAICompatibleClient using the fake session and mock endpoint."""

from __future__ import annotations

from prompt_tuner.client import OpenAICompatibleClient


def test_chat_sends_messages_and_model(fake_session):
    session = fake_session(
        [{"choices": [{"message": {"content": "hello there"}}]}]
    )
    client = OpenAICompatibleClient(
        base_url="http://mock/v1", model="test-model", session=session
    )
    result = client.chat(
        [{"role": "user", "content": "say hi"}], temperature=0.2
    )
    assert result["choices"][0]["message"]["content"] == "hello there"
    url, payload = session.calls[0]
    assert url == "http://mock/v1/chat/completions"
    assert payload["model"] == "test-model"
    assert payload["messages"] == [{"role": "user", "content": "say hi"}]
    assert payload["temperature"] == 0.2
    assert payload["stream"] is False


def test_text_extracts_content(fake_session):
    session = fake_session(
        [{"choices": [{"message": {"content": "the answer is 42"}}]}]
    )
    client = OpenAICompatibleClient(
        base_url="http://mock/v1", model="test-model", session=session
    )
    assert client.text("what is the answer?") == "the answer is 42"


def test_bad_response_raises(fake_session):
    session = fake_session([{"not": "choices"}])
    client = OpenAICompatibleClient(
        base_url="http://mock/v1", model="test-model", session=session
    )
    try:
        client.text("prompt")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for malformed response")


def test_end_to_end_over_http(mock_endpoint):
    base_url, handler = mock_endpoint
    handler.responses.append(
        {"choices": [{"message": {"content": "bonjour"}}]}
    )
    client = OpenAICompatibleClient(base_url=base_url, model="mock-model")
    assert client.text("say hello in french") == "bonjour"
    assert len(handler.calls) == 1
    assert handler.calls[0][0] == "/v1/chat/completions"
