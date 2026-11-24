"""Runtime source identity must be enforced before executing a persisted run.

All fixtures use an isolated SQLite database, mock model and in-memory lease.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import threading
from unittest.mock import patch

import httpx
import pytest

from backend.core import runner_runtime
from backend.core.catalog import generate_catalog
from backend.providers import openai
from backend.storage.db import Store
from benchmark import agentic

_REAL_ASYNC_CLIENT = httpx.AsyncClient


@asynccontextmanager
async def _no_file_lease(*, cancel_event=None):
    yield


@pytest.mark.asyncio
@pytest.mark.parametrize("changed_source", ["runner_runtime", "scoring_runtime", "provider_openai", "sandbox_runtime"])
async def test_runtime_mismatch_fails_without_provider_request(
    tmp_path, monkeypatch, changed_source,
):
    monkeypatch.setattr(runner_runtime, "resource_lease", _no_file_lease)
    monkeypatch.setattr(runner_runtime, "sandbox_image_id", lambda: None)
    store = Store(tmp_path / "data" / "audit.sqlite3")
    try:
        model = store.put_model({
            "id": "synthetic-mismatch", "name": "synthetic",
            "base_url": "mock://local", "context_window": 131072,
        })
        manifest = runner_runtime.build_manifest(model, test_ids=["R01"])
        manifest["runtime_source_sha256"][changed_source] = "0" * 64
        run = store.create_run(model["id"], manifest)

        def unexpected_provider(_model):
            raise AssertionError("Provider must not be created on runtime mismatch")

        monkeypatch.setattr(runner_runtime, "make_provider", unexpected_provider)
        await runner_runtime.BenchmarkRunner(store)._execute(run["id"])

        assert store.run(run["id"])["status"] == "failed"
        assert store.results(run["id"]) == []
        assert "runtime" in (store.run(run["id"])["error"] or "").lower()
    finally:
        store.close()


def _mock_provider(monkeypatch, response, *, secret="TOPSECRET-ABCDEFGHIJ0123456789"):
    transport = httpx.MockTransport(lambda _request: response)
    monkeypatch.setattr(openai.httpx, "AsyncClient",
                        lambda **options: _REAL_ASYNC_CLIENT(transport=transport, **options))
    return openai.OpenAIProvider({
        "base_url": "http://127.0.0.1:59999/v1", "provider_model": "isolated",
        "api_key": secret,
    })


def _frames(*values):
    return "".join("data: " + (value if isinstance(value, str) else json.dumps(value))
                   + "\n\n" for value in values).encode()


def _content(content, finish=None):
    return {"choices": [{"index": 0, "delta": {"content": content},
                         "finish_reason": finish}]}


@pytest.mark.asyncio
async def test_secret_split_across_sse_frames_not_recoverable_in_diagnostics(monkeypatch):
    secret = "TOPSECRET-ABCDEFGHIJ0123456789"
    provider = _mock_provider(monkeypatch, httpx.Response(200, content=_frames(
        _content(secret[:12]), _content(secret[12:], "length"), "[DONE]")), secret=secret)
    completion = await provider.complete(prompt="fixture")
    grade = runner_runtime._completion_truncated(completion, completion.content)
    assert completion.content == "[REDACTED]"
    assert secret[12:] not in grade["last_sse_event"]
    assert secret[:12] not in grade["last_sse_event"]
    assert "length" in grade["last_sse_event"]


@pytest.mark.asyncio
async def test_json_escaped_secret_not_recoverable_from_sse_diagnostics(monkeypatch):
    secret = "TOPSECRET-ABCDEFGHIJ0123456789"
    encoded = "".join("\\u%04x" % ord(letter) for letter in secret)
    payload = json.dumps(_content(secret, "length")).replace(secret, encoded)
    provider = _mock_provider(monkeypatch, httpx.Response(200, content=_frames(
        payload, "[DONE]")), secret=secret)
    completion = await provider.complete(prompt="fixture")
    grade = runner_runtime._completion_truncated(completion, completion.content)
    assert completion.content == "[REDACTED]"
    assert "\\u0054\\u004f" not in grade["last_sse_event"]
    assert secret not in grade["last_sse_event"]
    assert "length" in grade["last_sse_event"]


@pytest.mark.asyncio
async def test_partial_secret_before_sse_parse_error_cannot_leak_raw_content(monkeypatch):
    secret = "TOPSECRET-ABCDEFGHIJ0123456789"
    provider = _mock_provider(monkeypatch, httpx.Response(200, content=_frames(
        _content(secret[:12]), "{bad-json")), secret=secret)
    with pytest.raises(openai.ProviderError) as raised:
        await provider.complete(prompt="fixture")
    assert secret[:12] not in raised.value.raw_content
    assert "[REDACTED]" in raised.value.raw_content
    assert "bad-json" not in raised.value.last_sse_event


@pytest.mark.asyncio
async def test_http_json_escaped_secret_not_recoverable_from_error(monkeypatch):
    secret = "TOPSECRET-ABCDEFGHIJ0123456789"
    encoded = "".join("\\u%04x" % ord(letter) for letter in secret)
    provider = _mock_provider(monkeypatch, httpx.Response(400, text=json.dumps({
        "error": "unauthorized " + secret}).replace(secret, encoded)), secret=secret)
    with pytest.raises(openai.ProviderError) as raised:
        await provider.complete(prompt="fixture", stream=True)
    assert secret not in str(raised.value)
    assert "\\u0054\\u004f" not in str(raised.value)
    assert secret[:12] not in str(raised.value)


@pytest.mark.asyncio
async def test_keyed_http_context_error_retains_context_classification(monkeypatch):
    provider = _mock_provider(monkeypatch, httpx.Response(400, text=(
        '{"error":"maximum context length exceeded"}')))
    with pytest.raises(openai.ProviderError) as raised:
        await provider.complete(prompt="fixture", stream=True)
    assert runner_runtime._is_context_limit_error(raised.value)


def test_tool_wrappers_in_explanatory_prose_are_not_actions():
    case = next(item for item in agentic.generate(100) if item["id"] == "A02")
    tools = agentic.tool_definitions(case)
    wrapper = '<tool_call>{"tool":"inspect_state","arguments":{}}</tool_call>'
    func = '<function=inspect_state>{}</function>'
    assert runner_runtime._decode_tool_text("Example only: " + wrapper, tools) == []
    assert runner_runtime._decode_tool_text("Do not execute " + func, tools) == []
    assert runner_runtime._decode_tool_text(wrapper + "\n" + wrapper, tools) == [
        {"name": "inspect_state", "arguments": {}},
        {"name": "inspect_state", "arguments": {}},
    ]
    assert runner_runtime._decode_tool_text(func, tools) == [
        {"name": "inspect_state", "arguments": {}},
    ]


def test_model_manifest_records_seed_transport_configuration(monkeypatch):
    monkeypatch.setattr(runner_runtime, "sandbox_image_id", lambda: None)
    model = {"id": "synthetic", "name": "synthetic", "base_url": "mock://local"}
    assert runner_runtime.build_manifest(model, test_ids=["R01"])["model"]["send_seed"] is False
    assert runner_runtime.build_manifest({**model, "send_seed": True}, test_ids=["R01"])["model"]["send_seed"] is True


@pytest.mark.asyncio
async def test_discovery_rejects_oversized_http_body(monkeypatch):
    # A server that ignores advertised limits must not consume unbounded RAM.
    huge = b'{"data":[{"id":"' + b"X" * 1_100_000 + b'"}]}'
    _mock_provider(monkeypatch, httpx.Response(200, content=huge))
    with pytest.raises(openai.ProviderError, match="(large|limit|size)"):
        await openai.discover_models("http://127.0.0.1:59999/v1")


@pytest.mark.asyncio
async def test_discovery_rejects_unbounded_name_count_and_size(monkeypatch):
    _mock_provider(monkeypatch, httpx.Response(200, json={"data": [
        {"id": f"m{i}"} for i in range(2000)]}))
    with pytest.raises(openai.ProviderError, match="(large|limit|many|count)"):
        await openai.discover_models("http://127.0.0.1:59999/v1")

    _mock_provider(monkeypatch, httpx.Response(200, json={"data": [
        {"id": "X" * 2000}]}))
    with pytest.raises(openai.ProviderError, match="(large|limit|size|length)"):
        await openai.discover_models("http://127.0.0.1:59999/v1")


@pytest.mark.asyncio
async def test_discovery_deadline_covers_slow_drip_response(monkeypatch):
    class SlowlyDripping(httpx.AsyncByteStream):
        async def __aiter__(self):
            for _ in range(10):
                await asyncio.sleep(0.025)
                yield b" "

        async def aclose(self):
            pass

    _mock_provider(monkeypatch, httpx.Response(200, stream=SlowlyDripping()))
    with pytest.raises(openai.ProviderError, match="(deadline|timeout)"):
        await openai.discover_models("http://127.0.0.1:59999/v1", timeout=0.04)


@pytest.mark.asyncio
async def test_discovery_valid_small_response_keeps_provider_ids(monkeypatch):
    _mock_provider(monkeypatch, httpx.Response(200, json={"data": [
        {"id": "Qwen"}, {"id": "model-2"}]}))
    assert await openai.discover_models("http://127.0.0.1:59999/v1") == ["Qwen", "model-2"]


@pytest.mark.asyncio
async def test_worker_discovers_external_queue_inserted_after_startup(tmp_path, monkeypatch):
    # Simulate another process committing a queued run before it can send a
    # process-local queue notification. No provider, Docker, or file lease.
    monkeypatch.setattr(runner_runtime, "resource_lease", _no_file_lease)
    db = tmp_path / "data" / "isolated.sqlite3"
    primary, external = Store(db), Store(db)
    runner = runner_runtime.BenchmarkRunner(primary)
    reached = asyncio.Event()
    completed = []

    async def execute_without_inference(run_id):
        completed.append(run_id)
        primary.set_run_status(run_id, "completed")
        reached.set()

    monkeypatch.setattr(runner, "_execute", execute_without_inference)
    try:
        await runner.start()
        model = external.put_model({
            "id": "remote-synthetic", "name": "remote-synthetic",
            "base_url": "mock://local",
        })
        run = external.create_run(model["id"], {"test_ids": ["R01"]})
        await asyncio.wait_for(reached.wait(), timeout=2)
        assert completed == [run["id"]]
        assert primary.run(run["id"])["status"] == "completed"
    finally:
        await runner.stop()
        primary.close()
        external.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("case_id", ["P01", "D01"])
async def test_pd_grading_uses_safe_runtime_sandbox_and_restores_imports(
    monkeypatch, case_id,
):
    from benchmark import programming
    from sandbox import runner as frozen_sandbox
    from sandbox import runner_runtime as safe_sandbox

    original_frozen = frozen_sandbox.run_python
    original_programming = programming.run_python
    used = []

    def safe_fake(_code, cases, timeout=3, memory_mb=128):
        assert safe_sandbox._cancel_event() is not None
        used.append(len(cases))
        return {"status": "graded", "passed": len(cases), "total": len(cases),
                "details": "CPU-only fake graded"}

    monkeypatch.setattr(safe_sandbox, "run_python", safe_fake)
    case = next(item for item in generate_catalog(100) if item["id"] == case_id)
    response = "def solve(data: str) -> str:\n    return '{}'\n"
    grade = await runner_runtime.BenchmarkRunner(None)._grade_isolated(
        case, response, asyncio.Event())

    assert used
    assert grade["score"] == 1.0
    assert programming.run_python is original_programming
    assert frozen_sandbox.run_python is original_frozen


@pytest.mark.asyncio
async def test_pd_grading_cancellation_signals_safe_runtime_and_restores_imports(
    monkeypatch,
):
    from benchmark import programming
    from sandbox import runner as frozen_sandbox
    from sandbox import runner_runtime as safe_sandbox

    original_frozen = frozen_sandbox.run_python
    original_programming = programming.run_python
    entered = threading.Event()
    departed = threading.Event()

    def cancellable_fake(_code, cases, timeout=3, memory_mb=128):
        signal = safe_sandbox._cancel_event()
        assert signal is not None
        entered.set()
        assert signal.wait(2), "CPU-only safe grader did not receive cancellation"
        departed.set()
        return {"status": "cancelled", "passed": 0, "total": len(cases),
                "details": "CPU-only cancellation"}

    monkeypatch.setattr(safe_sandbox, "run_python", cancellable_fake)
    case = next(item for item in generate_catalog(100) if item["id"] == "P01")
    stop = asyncio.Event()
    task = asyncio.create_task(runner_runtime.BenchmarkRunner(None)._grade_isolated(
        case, "def solve(data: str) -> str:\n    return '{}'\n", stop))
    assert await asyncio.to_thread(entered.wait, 2)
    stop.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 3)
    assert departed.is_set()
    assert programming.run_python is original_programming
    assert frozen_sandbox.run_python is original_frozen


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True])
async def test_matching_runtime_and_legacy_manifests_remain_executable(
    tmp_path, monkeypatch, legacy,
):
    monkeypatch.setattr(runner_runtime, "resource_lease", _no_file_lease)
    monkeypatch.setattr(runner_runtime, "sandbox_image_id", lambda: None)
    store = Store(tmp_path / "data" / "audit.sqlite3")
    try:
        model = store.put_model({
            "id": "synthetic-valid", "name": "synthetic",
            "base_url": "mock://local", "context_window": 131072,
        })
        manifest = runner_runtime.build_manifest(model, test_ids=["R01"])
        if legacy:
            del manifest["runtime_source_sha256"]
        run = store.create_run(model["id"], manifest)
        seen = []

        def tracked_provider(config):
            seen.append(config["id"])
            return runner_runtime.MockProvider(config)

        monkeypatch.setattr(runner_runtime, "make_provider", tracked_provider)
        await runner_runtime.BenchmarkRunner(store)._execute(run["id"])

        assert store.run(run["id"])["status"] == "completed"
        assert len(store.results(run["id"])) == 1
        assert seen == [model["id"]]
        assert ("runtime_source_sha256" in store.run(run["id"])["manifest"]) is not legacy
    finally:
        store.close()
