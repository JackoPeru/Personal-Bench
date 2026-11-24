"""The OpenAI-compatible SSE adapter must preserve valid length completions."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from backend.providers import openai


def _frames(*payloads: dict | str) -> bytes:
    return "".join("data: " + (x if isinstance(x, str) else json.dumps(x))
                   + "\n\n" for x in payloads).encode()


def _mock_client(monkeypatch, responder):
    original = httpx.AsyncClient
    transport = httpx.MockTransport(responder)
    monkeypatch.setattr(openai.httpx, "AsyncClient",
                        lambda **options: original(transport=transport, **options))


def _call(provider, **kwargs):
    return asyncio.run(provider.complete(**kwargs))


def test_sse_length_with_valid_json_is_returned_and_not_raised(monkeypatch):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=_frames(
                                  {"choices": [{"index": 0, "delta": {"content": '{"answer":42}'},
                                                "finish_reason": None}]},
                                  {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]},
                                  {"choices": [], "usage": {"prompt_tokens": 24, "completion_tokens": 128}},
                                  "[DONE]"))

    _mock_client(monkeypatch, handler)
    p = openai.OpenAIProvider({
        "base_url": "http://127.0.0.1:5000/v1", "provider_model": "m",
        "api_key": "never-persist-me",
    })
    result = _call(p, prompt="test", stream=True, max_tokens=8192,
                   top_p=0.81, top_k=42, min_p=0.03,
                   reasoning_effort="high", enable_thinking=True)
    assert result.finish_reason == "length"
    assert result.content == '{"answer":42}'
    assert result.usage["completion_tokens"] == 128
    assert result.metrics("test")["token_source"] == "provider"
    assert len(bodies) == 1
    body = bodies[0]
    assert body["max_tokens"] == 8192
    assert body["top_p"] == .81
    assert body["top_k"] == 42
    assert body["min_p"] == .03
    assert body["reasoning_effort"] == "high"
    assert body["enable_thinking"] is True


def test_empty_length_completion_does_not_raise(monkeypatch):
    _mock_client(monkeypatch, lambda request: httpx.Response(
        200, content=_frames(
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]},
            "[DONE]"),
    ))
    result = _call(openai.OpenAIProvider({
        "base_url": "http://127.0.0.1/v1", "provider_model": "m",
    }), stream=True)
    assert result.finish_reason == "length"
    assert result.content == ""


def test_native_toolcall_finish_with_textual_json_is_not_dropped(monkeypatch):
    text = '{"tool":"inspect_state","arguments":{}}'
    _mock_client(monkeypatch, lambda request: httpx.Response(
        200, content=_frames(
            {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
            "[DONE]"),
    ))
    comp = _call(openai.OpenAIProvider({
        "base_url": "http://127.0.0.1/v1", "provider_model": "m",
    }), stream=True, tools=[{"type":"function","function":{"name":"inspect_state","parameters":{"type":"object"}}}])
    assert comp.tool_calls == []
    assert comp.content == text
    assert comp.finish_reason == "tool_calls"


def test_provider_error_raw_and_last_event_are_bounded_and_secret_redacted(monkeypatch):
    secret = "SECRET-PRIVATE-TOKEN-12345"
    _mock_client(monkeypatch, lambda request: httpx.Response(
        200, content=_frames(
            {"choices": [{"index": 0, "delta": {"content": secret + " first"}, "finish_reason": None}]},
            "{bad " + secret,
        ),
    ))
    provider = openai.OpenAIProvider({
        "base_url": "http://127.0.0.1/v1", "provider_model": "m", "api_key": secret,
    })
    with pytest.raises(openai.ProviderError) as raised:
        _call(provider, stream=True)
    err = raised.value
    assert secret not in str(err)
    assert secret not in err.raw_content
    assert secret not in err.last_sse_event
    assert "[REDACTED]" in err.raw_content
    assert len(err.raw_content) <= 4096 and len(err.last_sse_event) <= 4096


def test_nonstream_length_keeps_final_content(monkeypatch):
    _mock_client(monkeypatch, lambda request: httpx.Response(200, json={
        "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"answer":7}'},
                     "finish_reason": "length"}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 9},
    }))
    comp = _call(openai.OpenAIProvider({
        "base_url": "http://127.0.0.1/v1", "provider_model": "m",
    }), stream=False)
    assert comp.finish_reason == "length"
    assert comp.content == '{"answer":7}'


def test_error_diagnostics_are_bounded_by_utf8_bytes_not_characters():
    error = openai.ProviderError(
        "Mock provider failed", raw_content="🔐" * 2500,
        last_sse_event="é" * 5000,
    )
    assert len(error.raw_content.encode("utf-8")) <= 4096
    assert len(error.last_sse_event.encode("utf-8")) <= 4096
