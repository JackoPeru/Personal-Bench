"""Exercise the real HTTP/SSE adapter against a tiny local OpenAI-compatible server."""

from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import asyncio
import json
import threading

import pytest

from backend.providers.openai import OpenAIProvider, ProviderError, discover_models


@contextmanager
def fake_openai_server():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/v1/models":
                data = json.dumps({"data": [{"id": "fixture-model"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            size = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(size))
            calls.append(body)
            if body["model"] == "legacy" and "stream_options" in body:
                self.send_error(422, "stream_options not supported")
                return
            if body["model"] == "failure":
                self.send_error(503, "simulated outage")
                return
            if not body.get("stream", False):
                data = json.dumps({"choices": [{"message": {"content": "no-stream"}, "finish_reason": "stop"}],
                                   "usage": {"prompt_tokens": 5, "completion_tokens": 2}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            def emit(frame):
                self.wfile.write(b"data: " + json.dumps(frame).encode() + b"\n\n")
                self.wfile.flush()
            if body.get("tools"):
                emit({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "abc", "function": {"name": "move", "arguments": '{"item":'}}]}}]})
                emit({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"book"}'}}]}, "finish_reason": "tool_calls"}]})
            else:
                emit({"choices": [{"delta": {"content": "stream"}}]})
                if body["model"] == "truncated":
                    return  # Provider disconnects before finish_reason and [DONE].
                emit({"choices": [{"delta": {"content": "-ok"}, "finish_reason": "stop"}]})
            if body["model"] != "legacy":
                emit({"choices": [], "usage": {"prompt_tokens": 17, "completion_tokens": 4}})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.asyncio
async def test_actual_http_streaming_usage_and_ttft():
    with fake_openai_server() as (url, calls):
        provider = OpenAIProvider({"base_url": url, "name": "fixture", "provider_model": "fixture-model"})
        result = await provider.complete(prompt="hello", timeout=5, max_tokens=20)
        assert result.content == "stream-ok"
        assert result.streamed and result.ttft is not None and result.duration >= result.ttft
        assert result.metrics("hello")["prompt_tokens"] == 17
        assert result.metrics("hello")["token_source"] == "provider"
        assert calls[0]["stream"] is True and calls[0]["stream_options"]["include_usage"] is True
        assert await discover_models(url) == ["fixture-model"]


@pytest.mark.asyncio
async def test_legacy_streaming_without_usage_fallback():
    with fake_openai_server() as (url, calls):
        result = await OpenAIProvider({"base_url": url, "provider_model": "legacy"}).complete(prompt="hi", timeout=5)
        assert result.content == "stream-ok"
        assert len(calls) == 2
        assert "stream_options" in calls[0] and "stream_options" not in calls[1]
        assert result.metrics("hi")["token_source"] == "estimated"


@pytest.mark.asyncio
async def test_native_tool_assembly_and_nonstream():
    with fake_openai_server() as (url, _):
        provider = OpenAIProvider({"base_url": url, "provider_model": "fixture-model"})
        result = await provider.complete(prompt="manage", tools=[{"type": "function", "function": {"name": "move", "parameters": {"type": "object"}}}], timeout=5)
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["function"]["name"] == "move"
        assert json.loads(result.tool_calls[0]["function"]["arguments"]) == {"item": "book"}
        ordinary = await provider.complete(prompt="x", stream=False, timeout=5)
        assert ordinary.content == "no-stream" and ordinary.metrics("x")["token_source"] == "provider"


@pytest.mark.asyncio
async def test_provider_error_classification():
    with fake_openai_server() as (url, _):
        provider = OpenAIProvider({"base_url": url, "provider_model": "failure"})
        with pytest.raises(ProviderError) as error:
            await provider.complete(prompt="test", timeout=5)
        assert error.value.status_code == 503


@pytest.mark.asyncio
async def test_truncated_stream_is_not_scored_as_complete():
    with fake_openai_server() as (url, _):
        provider = OpenAIProvider({"base_url": url, "provider_model": "truncated"})
        with pytest.raises(ProviderError, match="incomplete"):
            await provider.complete(prompt="x", timeout=5)
