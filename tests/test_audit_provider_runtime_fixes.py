"""Isolated regression coverage for provider diagnostics and agentic runtime."""

from __future__ import annotations

import asyncio
from hashlib import sha256
import json
from pathlib import Path
import time

import httpx
import pytest

from backend.core import runner_runtime
from backend.providers import openai
from benchmark import agentic


SECRET = "TOPSECRET-ABCDEFGHIJ0123456789"


def _provider(monkeypatch, handler, *, api_key=SECRET):
    original_client = httpx.AsyncClient
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(openai.httpx, "AsyncClient",
                        lambda **kwargs: original_client(transport=transport, **kwargs))
    return openai.OpenAIProvider({
        "base_url": "http://127.0.0.1:59999/v1",
        "provider_model": "fixture",
        "api_key": api_key,
    })


def _sse(*events: dict | str) -> bytes:
    return "".join("data: " + (x if isinstance(x, str) else json.dumps(x))
                   + "\n\n" for x in events).encode()


@pytest.mark.parametrize("stream", [False, True])
def test_a01_http_error_does_not_leak_secret_cut_by_500_byte_limit(monkeypatch, stream):
    # The original implementation cut the value at 500 before replacing the
    # credential, leaving "TOPSEC" in the persisted provider error.
    body = "X" * 494 + SECRET + " response"
    provider = _provider(monkeypatch, lambda _req: httpx.Response(400, text=body))

    with pytest.raises(openai.ProviderError) as raised:
        asyncio.run(provider.complete(prompt="fixture", stream=stream))

    diagnostic = str(raised.value)
    assert len(diagnostic.encode()) <= 500
    assert SECRET[:6] not in diagnostic
    assert SECRET[6:] not in diagnostic


def test_a01_sse_last_event_masks_secret_before_tail_truncation(monkeypatch):
    # Find a frame where the 4096-character tail would start in the key.
    for padding in range(3500, 5000):
        frame = json.dumps({"choices": [{"index": 0, "delta": {
            "content": "prefix" + SECRET + "Z" * padding}, "finish_reason": "stop"}]})
        cutoff = len(frame) - 4096
        secret_offset = cutoff - frame.index(SECRET)
        if 4 < secret_offset < len(SECRET) - 4:
            break
    else:
        raise AssertionError("Could not construct boundary-crossing SSE frame")

    provider = _provider(monkeypatch, lambda _req: httpx.Response(
        200, content=_sse(frame, "[DONE]")))
    completion = asyncio.run(provider.complete(prompt="fixture"))

    assert "[REDACTED]" in completion.content
    assert SECRET not in completion.content
    assert SECRET[secret_offset:] not in completion.last_sse_event
    assert SECRET[:secret_offset] not in completion.last_sse_event
    assert len(completion.last_sse_event.encode()) <= 4096


def test_a01_partial_response_before_bad_sse_is_redacted_before_bounding(monkeypatch):
    leaked = "X" * 4091 + SECRET + "tail"
    first = {"choices": [{"index": 0, "delta": {"content": leaked}}]}
    provider = _provider(monkeypatch, lambda _req: httpx.Response(
        200, content=_sse(first, "{invalid-json")))

    with pytest.raises(openai.ProviderError) as raised:
        asyncio.run(provider.complete(prompt="fixture"))

    assert SECRET[:5] not in raised.value.raw_content
    assert SECRET not in raised.value.last_sse_event
    assert len(raised.value.raw_content.encode()) <= 4096


def test_a05_reasoning_delta_sets_first_token_time_and_sane_tps():
    completion = openai.Completion(streamed=True)
    frames: dict[int, dict] = {}
    started = time.perf_counter() - 0.2
    openai.OpenAIProvider._apply_stream(completion, json.dumps({"choices": [{
        "index": 0, "delta": {"reasoning_content": "thinking first"}}]}), frames, started)
    first_time = completion.ttft
    assert first_time is not None and 0.15 < first_time < 0.5
    assert completion.content == ""  # hidden reasoning is never persisted as answer

    openai.OpenAIProvider._apply_stream(completion, json.dumps({"choices": [{
        "index": 0, "delta": {"content": "42"}, "finish_reason": "stop"}]}), frames, started)
    assert completion.ttft == first_time
    completion.duration = first_time + 2.0
    completion.usage = {"prompt_tokens": 10, "completion_tokens": 200}
    assert completion.metrics()["output_tps"] == pytest.approx(100)


def test_a05_zero_or_negative_generation_window_has_no_infinite_tps():
    completion = openai.Completion(duration=1, ttft=1,
                                  usage={"prompt_tokens": 20, "completion_tokens": 100})
    assert completion.metrics()["output_tps"] is None


@pytest.mark.parametrize("arguments", [
    ('{"item":"book"}', '{"item":"book"}'),
    ('{"item":', '{"item":"book"}'),
    ('{"item":', '"book"}'),
])
def test_a07_sse_repeated_snapshots_and_incremental_chunks_both_parse(arguments):
    completion = openai.Completion(streamed=True)
    fragments: dict[int, dict] = {}
    start = time.perf_counter()
    for idx, data in enumerate(arguments):
        frame = {"choices": [{"index": 0, "delta": {"tool_calls": [{
            "index": 0, "id": "call_1", "function": {
                "name": "inspect_state", "arguments": data,
            }}]}, "finish_reason": "tool_calls" if idx else None}]}
        openai.OpenAIProvider._apply_stream(completion, json.dumps(frame), fragments, start)
    assert json.loads(fragments[0]["function"]["arguments"]) == {"item": "book"}
    assert completion.finish_reason == "tool_calls"


def _agentic_case():
    return next(item for item in agentic.generate(100) if item["id"] == "A02")


def _manifest():
    return {"tool_protocol": "native", "temperature": 0, "seed": 100}


def _tool_call(i):
    return {"id": f"call_{i}", "type": "function", "function": {
        "name": "inspect_state", "arguments": "{}"}}


def test_a06_oversized_native_batch_stops_without_unanswered_provider_turn():
    case = _agentic_case()

    class OversizedNativeProvider:
        calls = 0

        async def complete(self, **kwargs):
            self.calls += 1
            assert self.calls == 1, "A new provider request must not follow exhausted operations"
            return openai.Completion(tool_calls=[_tool_call(i) for i in range(
                case["metadata"]["max_operations"] + 1)], finish_reason="tool_calls")

    provider = OversizedNativeProvider()
    sample = asyncio.run(runner_runtime.BenchmarkRunner(None)._agentic(
        case, provider, _manifest(), asyncio.Event(), 0,
        case["max_tokens"], case["timeout"]))
    assert provider.calls == 1
    assert sample.metrics["operations"] == case["metadata"]["max_operations"]
    assert sample.grade["status"] == "wrong"


def test_a06_subsequent_native_request_has_reply_for_each_advertised_call():
    case = _agentic_case()

    class ValidatingProvider:
        calls = 0

        async def complete(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return openai.Completion(tool_calls=[_tool_call(0), _tool_call(1)],
                                         finish_reason="tool_calls")
            messages = kwargs["messages"]
            assistant = next(m for m in messages if m.get("role") == "assistant" and m.get("tool_calls"))
            replies = [m["tool_call_id"] for m in messages if m.get("role") == "tool"]
            assert replies == [c["id"] for c in assistant["tool_calls"]]
            return openai.Completion(content='{"final":"done"}', finish_reason="stop")

    provider = ValidatingProvider()
    sample = asyncio.run(runner_runtime.BenchmarkRunner(None)._agentic(
        case, provider, _manifest(), asyncio.Event(), 0,
        case["max_tokens"], case["timeout"]))
    assert provider.calls == 2
    assert sample.metrics["operations"] == 2


def test_a02_new_manifest_records_exact_runtime_source_hashes(monkeypatch):
    monkeypatch.setattr(runner_runtime, "sandbox_image_id", lambda: None)
    model = {"id": "model", "name": "mock", "base_url": "mock://local", "tool_protocol": "native"}
    manifest = runner_runtime.build_manifest(model, test_ids=["R01"])
    core = Path(runner_runtime.__file__).parent
    assert manifest["runtime_source_sha256"] == {
        "scoring_runtime": sha256((core / "scoring_runtime.py").read_bytes()).hexdigest(),
        "runner_runtime": sha256((core / "runner_runtime.py").read_bytes()).hexdigest(),
        "provider_openai": sha256((core.parent / "providers" / "openai.py").read_bytes()).hexdigest(),
        "sandbox_runtime": sha256((core.parent.parent / "sandbox" / "runner_runtime.py").read_bytes()).hexdigest(),
    }
