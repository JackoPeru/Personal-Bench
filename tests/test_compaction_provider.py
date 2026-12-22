"""Offline checks for ephemeral reasoning on length-limited completions."""

import json

import httpx
import pytest

from backend.providers import openai


SECRET = "private-api-key-0123456789"
PRIVATE = "private reasoning text"
_ASYNC_CLIENT = httpx.AsyncClient


def _provider(monkeypatch, response, secret=""):
    transport = httpx.MockTransport(lambda _request: response)
    monkeypatch.setattr(openai.httpx, "AsyncClient",
                        lambda **options: _ASYNC_CLIENT(transport=transport, **options))
    return openai.OpenAIProvider({"base_url": "http://127.0.0.1/v1",
                                  "provider_model": "fixture", "api_key": secret})


def _stream(*frames):
    return httpx.Response(200, content="".join(
        "data: " + (frame if isinstance(frame, str) else json.dumps(frame)) + "\n\n"
        for frame in frames).encode())


def _delta(**delta):
    return {"choices": [{"index": 0, "delta": delta}]}


def _finish(reason="length"):
    return {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}


def _response(stream, field, reasoning, finish="length", content="", usage=None):
    if stream:
        frames = [_delta(**{field: reasoning}), _delta(content=content), _finish(finish)]
        if usage is not None:
            frames.append({"choices": [], "usage": usage})
        return _stream(*frames, "[DONE]")
    data = {"choices": [{"message": {"content": content, field: reasoning},
                          "finish_reason": finish}]}
    if usage is not None:
        data["usage"] = usage
    return httpx.Response(200, json=data)


def _result_json(completion):
    return json.dumps({"content": completion.content, "tools": completion.tool_calls,
                       "metrics": completion.metrics(), "event": completion.last_sse_event})


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
async def test_reasoning_only_length_is_ephemeral_and_counted(monkeypatch, stream, field):
    provider = _provider(monkeypatch, _response(stream, field, PRIVATE))
    completion = await provider.complete(prompt="task", stream=stream)
    assert completion.finish_reason == "length"
    assert completion.content == "" and completion.tool_calls == []
    assert completion.reasoning_content == PRIVATE
    assert (completion.ttft is not None) is stream
    assert completion.metrics()["completion_tokens"] == (len(PRIVATE) + 2) // 3
    assert completion.metrics()["token_source"] == "estimated"
    assert PRIVATE not in repr(completion)
    assert PRIVATE not in _result_json(completion)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_normal_completion_discards_reasoning_without_changing_provider_counts(monkeypatch, stream):
    usage = {"prompt_tokens": 9, "completion_tokens": 101}
    provider = _provider(monkeypatch, _response(stream, "reasoning_content", PRIVATE,
                                                  "stop", '{"answer":42}', usage))
    completion = await provider.complete(prompt="task", stream=stream)
    assert completion.content == '{"answer":42}' and completion.reasoning_content == ""
    assert completion.metrics()["completion_tokens"] == 101
    assert completion.metrics()["token_source"] == "provider"
    assert PRIVATE not in _result_json(completion)


@pytest.mark.asyncio
async def test_reasoning_redaction_across_every_chunk_boundary_and_at_cutoff(monkeypatch):
    for split in range(1, len(SECRET)):
        response = _stream(_delta(reasoning_content="before " + SECRET[:split]),
                           _delta(reasoning=SECRET[split:] + " after "),
                           _delta(reasoning_content=SECRET[:8]), _finish(), "[DONE]")
        completion = await _provider(monkeypatch, response, SECRET).complete(prompt="task")
        assert completion.reasoning_content == "before [REDACTED] after [REDACTED]"
        assert SECRET not in _result_json(completion)
        assert "before" not in completion.last_sse_event


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_bounded_utf8_tail_and_full_estimate(monkeypatch, stream):
    reasoning = "start " + "🧠" * 5000 + " end"
    completion = await _provider(monkeypatch, _response(stream, "reasoning", reasoning)).complete(
        prompt="task", stream=stream)
    assert completion.reasoning_content.endswith(" end")
    assert len(completion.reasoning_content.encode()) <= openai._REASONING_TAIL_BYTES
    assert "start " not in completion.reasoning_content
    assert completion.metrics()["completion_tokens"] == (len(reasoning.encode()) + 2) // 3
    assert "🧠" not in _result_json(completion)


@pytest.mark.asyncio
async def test_provider_output_count_is_not_inflated_with_missing_prompt_count(monkeypatch):
    completion = await _provider(monkeypatch, _response(
        True, "reasoning", PRIVATE, content="answer", usage={"completion_tokens": 17}
    )).complete(prompt="task")
    assert completion.metrics()["completion_tokens"] == 17
    assert completion.metrics()["token_source"] == "estimated"


@pytest.mark.asyncio
async def test_reasoning_never_in_sse_diagnostics_or_tool_arguments(monkeypatch):
    response = _stream(_delta(reasoning_content=PRIVATE),
                       {"choices": [{"index": 0, "delta": {"tool_calls": [{
                           "index": 0, "id": "call", "function": {"name": "inspect", "arguments": "{}"}
                       }]}, "finish_reason": "tool_calls"}]}, "[DONE]")
    completion = await _provider(monkeypatch, response).complete(prompt="task")
    assert completion.reasoning_content == "" and completion.content == ""
    assert completion.tool_calls[0]["function"]["arguments"] == "{}"
    assert PRIVATE not in _result_json(completion)

    bad = _stream(_delta(reasoning=PRIVATE), "{bad-json")
    with pytest.raises(openai.ProviderError) as raised:
        await _provider(monkeypatch, bad).complete(prompt="task")
    assert PRIVATE not in str(raised.value)
    assert PRIVATE not in raised.value.raw_content
    assert PRIVATE not in raised.value.last_sse_event


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_malformed_reasoning_is_rejected_without_echo(monkeypatch, stream):
    response = _response(stream, "reasoning_content", {"private": PRIVATE})
    with pytest.raises(openai.ProviderError) as raised:
        await _provider(monkeypatch, response).complete(prompt="task", stream=stream)
    assert PRIVATE not in str(raised.value)
    assert PRIVATE not in raised.value.raw_content
    assert PRIVATE not in raised.value.last_sse_event
