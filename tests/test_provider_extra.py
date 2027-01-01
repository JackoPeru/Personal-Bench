"""Loopback-only integration checks: true HTTP requests, SSE, runner and SQLite.

No network outside 127.0.0.1, no live model, no Docker or GPU access.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time

import pytest

from backend.core import runner as runner_module
from backend.core.catalog import DATASET_VERSION, catalog_hash, generate_catalog, reference_answer
from backend.core.resource_lock import resource_lease
from backend.core.runner import BenchmarkRunner, build_manifest
from backend.core.scoring import compare_manifests, summarize
from backend.providers.openai import OpenAIProvider, ProviderError
from backend.storage.db import Store
from benchmark.v53.agentic import reference_plan


def _model(base_url: str, name: str = "simple", **extra) -> dict:
    return {
        "name": "Friendly display label",
        "provider_model": name,
        "base_url": base_url,
        "engine": "fake-http",
        "context_window": 300000,
        "tool_protocol": "native",
        "send_seed": True,
        **extra,
    }


@contextmanager
def loopback_openai(*, seed: int = 123):
    cases = generate_catalog(seed)
    answers = {c["prompt"]: reference_answer(c) for c in cases if c["category"] != "agentic"}
    plans = {c["prompt"]: reference_plan(c) for c in cases if c["category"] == "agentic"}
    lock = threading.Lock()
    state = {
        "requests": [], "counts": {}, "active": 0, "max_active": 0,
        "started": threading.Event(), "release": threading.Event(),
    }

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _write(self, status: int, data: bytes = b"", content_type: str = "application/json"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            self.wfile.flush()

        def _frame(self, payload):
            if payload == "[DONE]":
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self.wfile.write(("data: " + json.dumps(payload) + "\n\n").encode())
            self.wfile.flush()

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self._write(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            model = body["model"]
            with lock:
                state["requests"].append(body)
                state["counts"][model] = state["counts"].get(model, 0) + 1
                count = state["counts"][model]
                state["active"] += 1
                state["max_active"] = max(state["max_active"], state["active"])
            state["started"].set()
            try:
                if model in {"retry", "native_retry"} and count == 1 or model == "unavailable":
                    self._write(503, b'{"error":"upstream unavailable"}')
                    return
                if model in {"rate_limit", "server_500"} and count == 1:
                    self._write(429 if model == "rate_limit" else 500, b'{"error":"temporary failure"}')
                    return
                if model == "echo_secret_error":
                    error = {"error": f"invalid authorization: {self.headers.get('Authorization', '')}"}
                    self._write(400, json.dumps(error).encode())
                    return
                if model == "invalid_request":
                    self._write(400, b'{"error":"bad input"}')
                    return
                if model == "context_limit":
                    self._write(400, b'{"error":{"message":"Maximum context length is 8192 tokens; prompt exceeds the context window"}}')
                    return
                if model == "timeout":
                    state["release"].wait(timeout=1.5)
                if model == "cancel":
                    state["release"].wait(timeout=3.0)
                if model == "serialized":
                    time.sleep(.09)
                if model == "native_slow":
                    time.sleep(.35)
                messages = body["messages"]
                intro = messages[0]["content"]
                if model in {"native", "native_retry", "native_slow", "json_batch", "json_step"}:
                    plan = next(plan for prompt, plan in plans.items() if intro.startswith(prompt))
                    if model in {"native", "native_retry", "native_slow"}:
                        index = sum(msg["role"] == "tool" for msg in messages)
                        action = plan[index] if index < len(plan) else None
                    elif model == "json_step":
                        index = sum(msg["role"] == "assistant" for msg in messages)
                        action = plan[index] if index < len(plan) else None
                    else:
                        action = None
                else:
                    text = answers.get(intro, '{"answer":null}')
                if not body.get("stream"):
                    data = {"choices": [{"message": {"content": text}, "finish_reason": "length" if model == "nonstream_length" else "stop"}],
                            "usage": {"prompt_tokens": 50, "completion_tokens": 20}}
                    self._write(200, json.dumps(data).encode())
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                if model == "sse_no_data":
                    self._frame("[DONE]")
                    return
                if model == "sse_null":
                    self.wfile.write(b"data: null\n\ndata: [DONE]\n\n")
                    self.wfile.flush()
                    return
                if model == "sse_bad_shapes":
                    self._frame({"choices": {}})
                    self._frame("[DONE]")
                    return
                if model == "sse_bad_json":
                    self.wfile.write(b"data: {not-json}\n\ndata: [DONE]\n\n")
                    self.wfile.flush()
                    return
                if model == "sse_length":
                    self._frame({"choices": [{"index": 0, "delta": {"content": '{"answer": 100}'}, "finish_reason": "length"}]})
                    self._frame("[DONE]")
                    return
                if model == "sse_other_choice":
                    self._frame({"choices": [
                        {"index": 1, "delta": {"content": "should-not-appear"}},
                        {"index": 0, "delta": {"content": "correct"}, "finish_reason": "stop"},
                    ]})
                    self._frame("[DONE]")
                    return
                if model == "sse_multitool":
                    self.wfile.write(b": keepalive\n\nevent: chunk\n")
                    self._frame({"choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [
                        {"index": 1, "id": "call_two", "type": "function", "function": {"name": "move", "arguments": '{"y":'}},
                        {"index": 0, "id": "call_one", "type": "function", "function": {"name": "inspect", "arguments": '{"x":'}},
                    ]}}]})
                    self._frame({"choices": [{"index": 0, "delta": {"tool_calls": [
                        {"index": 0, "id": "call_one", "function": {"name": "inspect", "arguments": "2}"}},
                        {"index": 1, "id": "call_two", "function": {"name": "move", "arguments": "3}"}},
                    ]}, "finish_reason": "tool_calls"}]})
                    self._frame("[DONE]")
                    return
                if model == "sse_bad_usage":
                    self._frame({"choices": [{"delta": {"content": "hello"}, "finish_reason": "stop"}]})
                    self._frame({"choices": [], "usage": {"prompt_tokens": True, "completion_tokens": -50}})
                    self._frame("[DONE]")
                    return
                if model == "sse_secret_echo":
                    self._frame({"choices": [{"delta": {"content": self.headers.get("Authorization", "")},
                                             "finish_reason": "stop"}]})
                    self._frame("[DONE]")
                    return
                if model == "truncated":
                    self._frame({"choices": [{"delta": {"content": "incomplete"}}]})
                    return
                if model in {"native", "native_retry", "native_slow"} and action is not None:
                    args = json.dumps(action["arguments"], separators=(",", ":"))
                    name = action["name"]
                    # Some local servers repeat the complete identifier in later deltas.
                    self._frame({"choices": [{"index": 0, "delta": {"tool_calls": [
                        {"index": 0, "id": "call_constant", "type": "function",
                         "function": {"name": name, "arguments": args[:max(1, len(args)//2)]}}]}}]})
                    self._frame({"choices": [{"index": 0, "delta": {"tool_calls": [
                        {"index": 0, "id": "call_constant", "function": {"arguments": args[max(1, len(args)//2):]}}]},
                        "finish_reason": "tool_calls"}]})
                elif model == "json_batch":
                    text = json.dumps({"calls": plan, "final": "done"})
                    midpoint = len(text) // 2
                    self._frame({"choices": [{"delta": {"content": text[:midpoint]}}]})
                    self._frame({"choices": [{"delta": {"content": text[midpoint:]}, "finish_reason": "stop"}]})
                elif model == "json_step":
                    text = json.dumps({"tool": action["name"], "arguments": action["arguments"]}) if action else '{"final":"done"}'
                    self._frame({"choices": [{"delta": {"content": text}, "finish_reason": "stop"}]})
                else:
                    mid = max(1, len(text) // 2)
                    self._frame({"choices": [{"index": 0, "delta": {"role": "assistant", "content": text[:mid]}}]})
                    self._frame({"choices": [{"index": 0, "delta": {"content": text[mid:]}, "finish_reason": "stop"}]})
                self._frame({"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 20}})
                self._frame("[DONE]")
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass  # Expected when a cancelled client closes its socket.
            finally:
                with lock:
                    state["active"] -= 1

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", state
    finally:
        state["release"].set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


async def _settled(store: Store, run_id: str, timeout: float = 3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = store.run(run_id)["status"]
        if status in {"completed", "failed", "cancelled", "paused", "interrupted"}:
            return status
        await asyncio.sleep(.015)
    raise AssertionError(f"Run {run_id} did not settle: {store.run(run_id)['status']}")


@pytest.mark.asyncio
async def test_sse_tool_delta_repeating_full_id_and_usage():
    with loopback_openai() as (url, _):
        case = next(c for c in generate_catalog(123) if c["id"] == "A01")
        provider = OpenAIProvider(_model(url, "native"))
        completion = await provider.complete(
            messages=[{"role": "user", "content": case["prompt"]}],
            tools=[{"type": "function", "function": {"name": "inspect_state", "parameters": {"type": "object"}}}],
            timeout=3,
        )
        call = completion.tool_calls[0]
        assert call["id"] == "call_constant"
        assert call["function"]["name"] == reference_plan(case)[0]["name"]
        assert json.loads(call["function"]["arguments"]) == reference_plan(case)[0]["arguments"]
        assert completion.ttft is not None and completion.duration >= completion.ttft
        assert completion.finish_reason == "tool_calls"
        assert completion.metrics()["token_source"] == "provider"


@pytest.mark.asyncio
async def test_real_streaming_runner_repeats_seed_persistence_and_manifest(tmp_path):
    with loopback_openai(seed=123) as (url, state):
        store = Store(tmp_path / "run.sqlite")
        model = store.put_model(_model(url))
        runner = BenchmarkRunner(store)
        result = await runner.execute_direct(model["id"], seed=123, suite="reasoning",
                                             test_ids=["R01", "R02"], repeats=3)
        rows = store.results(result["id"])
        assert result["status"] == "completed"
        assert [(r["test_id"], r["repetition"]) for r in rows] == [
            ("R01", 0), ("R01", 1), ("R01", 2), ("R02", 0), ("R02", 1), ("R02", 2)]
        assert all(r["status"] == "graded" and r["score"] == 1.0 for r in rows)
        assert all(r["token_source"] == "provider" and r["completion_tokens"] == 20 for r in rows)
        assert [req["seed"] for req in state["requests"]] == [123, 124, 125, 123, 124, 125]
        manifest = result["manifest"]
        assert manifest["dataset_version"] == DATASET_VERSION
        assert manifest["dataset_hash"] == catalog_hash(123)
        assert manifest["model_config_hash"] and manifest["sandbox_image_id"] == runner_module.sandbox_image_id()
        summary = summarize(manifest, rows)
        assert summary["coverage"] == 1.0 and summary["capability_score"] == 100
        assert not summary["capability_official"]  # subset, not an official 100-test result
        assert len([event for event in store.events(result["id"]) if event["kind"] == "test_result"]) == 6
        assert result["id"] == store.run(result["id"])["id"]
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol,provider_model", [
    ("native", "native"), ("native", "native_retry"),
    ("json", "json_step"), ("json", "json_batch"),
])
async def test_real_agentic_workflow_native_or_json_fallback(tmp_path, protocol, provider_model):
    with loopback_openai(seed=123) as (url, state):
        store = Store(tmp_path / "agent.sqlite")
        model = store.put_model(_model(url, provider_model, tool_protocol=protocol))
        run = await BenchmarkRunner(store).execute_direct(
            model["id"], seed=123, suite="agentic", test_ids=["A01"])
        [result] = store.results(run["id"])
        plan = reference_plan(next(c for c in generate_catalog(123) if c["id"] == "A01"))
        assert run["status"] == "completed"
        assert result["status"] == "graded" and result["score"] == 1.0, result
        assert result["metrics"]["operations"] == len(plan)
        assert len(json.loads(result["response"])) == len(plan)
        assert len(state["requests"]) >= 1
        assert bool(state["requests"][0].get("tools")) == (protocol == "native")
        if provider_model == "native_retry":
            assert state["counts"]["native_retry"] == len(plan) + 1
        if protocol == "native":
            assert any(any(msg["role"] == "tool" for msg in req["messages"]) for req in state["requests"][1:]) or len(plan) == 1
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_model,expected_status,expected_count", [
    ("retry", "graded", 2),
    ("unavailable", "provider_error", 2),
    ("invalid_request", "provider_error", 1),  # generic 400 must not blindly retry
    ("truncated", "provider_error", 1),
    ("timeout", "timeout", 1),
    ("context_limit", "unsupported", 1),
])
async def test_errors_retries_and_timeout_persisted(tmp_path, provider_model, expected_status, expected_count):
    with loopback_openai(seed=123) as (url, state):
        store = Store(tmp_path / "errors.sqlite")
        model = store.put_model(_model(url, provider_model))
        result = await BenchmarkRunner(store).execute_direct(
            model["id"], seed=123, suite="reasoning", test_ids=["R01"],
            timeout=1 if provider_model == "timeout" else 2)
        [record] = store.results(result["id"])
        assert result["status"] == "completed"
        assert record["status"] == expected_status, record
        assert (record["score"] == 1.0) if expected_status == "graded" else record["score"] is None
        assert state["counts"][provider_model] == expected_count
        store.close()


@pytest.mark.asyncio
async def test_agentic_enforces_total_deadline_over_multiple_tool_turns(tmp_path):
    with loopback_openai(seed=123) as (url, state):
        store = Store(tmp_path / "deadline.sqlite")
        model = store.put_model(_model(url, "native_slow"))
        started = time.monotonic()
        run = await BenchmarkRunner(store).execute_direct(
            model["id"], seed=123, suite="agentic", test_ids=["A01"], timeout=1)
        elapsed = time.monotonic() - started
        [record] = store.results(run["id"])
        assert run["status"] == "completed"
        assert record["status"] == "timeout" and record["score"] is None, record
        assert 1 <= state["counts"]["native_slow"] <= 3
        assert elapsed < 2.0
        store.close()


@pytest.mark.asyncio
async def test_explicit_cancel_active_http_request_cleans_up_and_releases(tmp_path):
    with loopback_openai(seed=123) as (url, state):
        store = Store(tmp_path / "active.sqlite")
        model = store.put_model(_model(url, "cancel"))
        runner = BenchmarkRunner(store)
        await runner.start()
        try:
            run = await runner.submit(model["id"], suite="reasoning", test_ids=["R01"], seed=123)
            assert await asyncio.to_thread(state["started"].wait, 2)
            runner.cancel(run["id"])
            assert await _settled(store, run["id"]) == "cancelled"
            assert store.results(run["id"]) == []
            assert not runner.resource_lock.locked()
        finally:
            state["release"].set()
            await runner.stop()
            store.close()


@pytest.mark.asyncio
async def test_cancel_while_waiting_on_cross_process_lease(tmp_path, monkeypatch):
    gate_path = tmp_path / "shared.lock"
    monkeypatch.setattr(runner_module, "resource_lease", lambda **kwargs: resource_lease(gate_path, **kwargs))
    with loopback_openai(seed=123) as (url, state):
        store = Store(tmp_path / "waiting.sqlite")
        model = store.put_model(_model(url))
        runner = BenchmarkRunner(store)
        async with resource_lease(gate_path):
            await runner.start()
            try:
                run = await runner.submit(model["id"], seed=123, suite="reasoning", test_ids=["R01"])
                await asyncio.sleep(.06)
                runner.cancel(run["id"])
                assert await _settled(store, run["id"]) == "cancelled"
                await asyncio.sleep(.16)
                assert not [e for e in store.events(run["id"]) if e["kind"] == "started"]
            finally:
                await runner.stop()
        assert not state["requests"]
        store.close()


@pytest.mark.asyncio
async def test_immediate_cancel_resume_does_not_revive_stale_executor(tmp_path, monkeypatch):
    path = tmp_path / "resume-gate.lock"
    monkeypatch.setattr(runner_module, "resource_lease", lambda **kwargs: resource_lease(path, **kwargs))
    with loopback_openai(seed=123) as (url, state):
        store = Store(tmp_path / "resume.sqlite")
        model = store.put_model(_model(url))
        runner = BenchmarkRunner(store)
        await runner.start()
        try:
            async with resource_lease(path):
                run = await runner.submit(model["id"], seed=123, suite="reasoning", test_ids=["R01"])
                for _ in range(100):
                    if run["id"] in runner._active:
                        break
                    await asyncio.sleep(.005)
                assert run["id"] in runner._active
                runner.cancel(run["id"])
                with pytest.raises(ValueError, match="still cancelling"):
                    await runner.resume(run["id"])
                for _ in range(100):
                    if run["id"] not in runner._active:
                        break
                    await asyncio.sleep(.005)
                assert run["id"] not in runner._active
            await runner.resume(run["id"])
            assert await _settled(store, run["id"]) == "completed"
            assert len(state["requests"]) == 1
            assert store.results(run["id"])[0]["score"] == 1
        finally:
            await runner.stop()
            store.close()


@pytest.mark.asyncio
async def test_lease_serializes_independent_runner_instances(tmp_path, monkeypatch):
    gate_path = tmp_path / "shared.lock"
    monkeypatch.setattr(runner_module, "resource_lease", lambda **kwargs: resource_lease(gate_path, **kwargs))
    with loopback_openai(seed=123) as (url, state):
        a, b = Store(tmp_path / "a.sqlite"), Store(tmp_path / "b.sqlite")
        model_a = a.put_model(_model(url, "serialized"))
        model_b = b.put_model(_model(url, "serialized"))
        try:
            first, second = await asyncio.gather(
                BenchmarkRunner(a).execute_direct(model_a["id"], suite="reasoning", test_ids=["R01"], seed=123),
                BenchmarkRunner(b).execute_direct(model_b["id"], suite="reasoning", test_ids=["R02"], seed=123),
            )
            assert first["status"] == second["status"] == "completed"
            assert state["max_active"] == 1, state
            assert all(row["score"] == 1 for db, run in ((a, first), (b, second)) for row in db.results(run["id"]))
        finally:
            a.close()
            b.close()


@pytest.mark.asyncio
async def test_file_lease_serializes_two_os_processes(tmp_path):
    path = tmp_path / "os-process.lock"
    source_root = Path(__file__).resolve().parents[1]
    script = (
        "import asyncio,sys\n"
        "from backend.core.resource_lock import resource_lease\n"
        "async def main():\n"
        "  async with resource_lease(sys.argv[1]):\n"
        "    print('acquired',flush=True)\n"
        "asyncio.run(main())\n"
    )
    child = None
    try:
        async with resource_lease(path):
            child = await asyncio.create_subprocess_exec(
                sys.executable, "-B", "-c", script, str(path), cwd=str(source_root),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            await asyncio.sleep(.25)
            assert child.returncode is None, "Child unexpectedly acquired the held file lease"
        stdout, stderr = await asyncio.wait_for(child.communicate(), timeout=5)
        assert child.returncode == 0, stderr.decode(errors="replace")
        assert stdout.strip() == b"acquired"
    finally:
        if child is not None and child.returncode is None:
            child.kill()
            await child.wait()


@pytest.mark.asyncio
async def test_long_context_9k_context_is_conservatively_blocked(tmp_path):
    with loopback_openai(seed=123) as (url, state):
        store = Store(tmp_path / "long.sqlite")
        model = store.put_model(_model(url, context_window=9000))
        run = await BenchmarkRunner(store).execute_direct(
            model["id"], seed=123, suite="long_context", test_ids=["L01"])
        [row] = store.results(run["id"])
        assert run["status"] == "completed"
        assert row["score"] is None and row["status"] == "unsupported", row
        assert row["metrics"]["context_preflight"] == "blocked"
        # After L01's official-tokenizer calibration the raw prompt is ~8k,
        # rather than the oversized pre-calibration archive (~13k Qwen
        # tokens). The runtime deliberately uses a 10% nominal headroom:
        # 8,000 * 1.10 + the output budget is too large for this 9k window.
        assert row["metrics"]["prompt_tokens_estimated"] >= 8800
        assert row["metrics"]["estimate_basis"] == "conservative_max_bytes_proxy_target_plus_10pct"
        assert row["metrics"]["token_source"] == "estimated"
        assert len(state["requests"]) == 0
        store.close()


@pytest.mark.asyncio
async def test_cancel_external_task_cleans_inflight_provider():
    runner = BenchmarkRunner(Store(":memory:"))
    started, finished = asyncio.Event(), asyncio.Event()

    async def hanging_request():
        try:
            started.set()
            await asyncio.sleep(60)
        finally:
            finished.set()

    task = asyncio.create_task(runner._call_with_cancel(hanging_request(), asyncio.Event()))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished.is_set()
    runner.store.close()


@pytest.mark.asyncio
async def test_runner_rejects_mutated_model_and_dataset_manifest(tmp_path):
    with loopback_openai(seed=123) as (url, state):
        store = Store(tmp_path / "mismatch.sqlite")
        model = store.put_model(_model(url))
        original = build_manifest(model, seed=123, suite="reasoning", test_ids=["R01"])
        changed_dataset = store.create_run(model["id"], {**original, "dataset_hash": "different"})
        runner = BenchmarkRunner(store)
        await runner._execute(changed_dataset["id"])
        assert store.run(changed_dataset["id"])["status"] == "failed"
        changed_model = store.create_run(model["id"], original)
        store.put_model({**model, "provider_model": "other"})
        await runner._execute(changed_model["id"])
        assert store.run(changed_model["id"])["status"] == "failed"
        assert not state["requests"]
        store.close()


def test_official_coverage_repeats_duplicates_and_comparability():
    model = _model("http://127.0.0.1:1/v1")
    manifest = build_manifest(model, seed=123, repeats=2)
    ids = manifest["test_ids"]
    records = [{"test_id": case, "repetition": rep, "score": 1.0, "status": "graded"}
               for case in ids for rep in (0, 1)]
    all_ok = summarize(manifest, records)
    assert all_ok["capability_official"] and all_ok["coverage"] == 1.0
    assert all_ok["capability_score"] == 100
    incomplete = summarize(manifest, records[1:])
    assert not incomplete["capability_official"] and incomplete["graded"] == 199
    assert incomplete["coverage"] == 0.995
    anomalous = summarize(manifest, records + [records[0]] + [{
        "test_id": "OUT_OF_SCOPE", "repetition": 0, "score": 1.0, "status": "graded"
    }, {"test_id": ids[0], "repetition": 3, "score": 1.0, "status": "graded"}])
    assert not anomalous["capability_official"]
    assert anomalous["coverage"] == 1.0 and anomalous["unexpected_records"] == 3
    assert not compare_manifests(manifest, {**manifest, "seed": 124})["comparable"]
    assert not compare_manifests(manifest, {**manifest, "dataset_hash": "changed"})["comparable"]
    assert not compare_manifests(manifest, {**manifest, "sandbox_image_id": "different"})["comparable"]
    for field, changed in [("engine", "elsewhere"), ("quantization", "Q2"),
                           ("hardware", "CPU"), ("context_window", 9000)]:
        other = {**manifest, "model": {**manifest["model"], field: changed}}
        comparison = compare_manifests(manifest, other)
        assert not comparison["comparable"]
        assert field in comparison["environment_differences"]


def test_calibration_brier_aggregate_only_graded_reliability_cases():
    manifest = {"test_ids": ["F01", "F02", "R01"], "repeats": 2}
    records = [
        {"test_id": "F01", "repetition": 0, "score": .8, "status": "graded",
         "details": {"details": "content_match=1; answerability_target=1; confidence=0.9; brier=0.01000000; weights=0.65/0.20/0.15"}},
        {"test_id": "F01", "repetition": 1, "score": .3, "status": "wrong",
         "details": {"details": "answerability_target=1; confidence=0.5; brier=0.25000000; weights=0.65/0.20/0.15"}},
        {"test_id": "F02", "repetition": 0, "score": 0, "status": "invalid", "details": {"details": "brier=0.9"}},
        {"test_id": "F02", "repetition": 1, "score": .5, "status": "graded", "details": {"details": "No confidence supplied"}},
        {"test_id": "R01", "repetition": 0, "score": 1, "status": "graded", "details": {"details": "brier=0.88"}},
        {"test_id": "R01", "repetition": 1, "score": 1, "status": "graded", "details": {}},
        {"test_id": "F01", "repetition": 2, "score": .1, "status": "graded", "details": {"details": "brier=0.99"}},
    ]
    data = summarize(manifest, records)
    assert data["calibration"]["mean_brier"] == .13
    assert data["calibration"]["calibrated_samples"] == 2
    assert data["calibration"]["reliability_attempts"] == 4
    assert data["categories"]["reliability"]["mean_brier"] == .13
    assert data["unexpected_records"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [
    "sse_no_data", "sse_null", "sse_bad_shapes", "sse_bad_json",
])
async def test_sse_truncation_missing_content_and_malformed_frames_are_protocol_errors(mode):
    with loopback_openai() as (url, _):
        provider = OpenAIProvider(_model(url, mode))
        with pytest.raises(ProviderError):
            await provider.complete(prompt="only-local-fixture", timeout=3)


@pytest.mark.asyncio
async def test_nonstream_finish_length_preserves_valid_response_for_grader():
    with loopback_openai() as (url, _):
        completion = await OpenAIProvider(_model(url, "nonstream_length")).complete(
            prompt="only-local-fixture", timeout=3, stream=False)
        assert completion.finish_reason == "length"
        assert completion.content


@pytest.mark.asyncio
async def test_sse_finish_length_preserves_parsable_json_instead_of_provider_error():
    with loopback_openai() as (url, _):
        completion = await OpenAIProvider(_model(url, "sse_length")).complete(
            prompt="only-local-fixture", timeout=3)
        assert completion.finish_reason == "length"
        assert json.loads(completion.content) == {"answer": 100}


@pytest.mark.asyncio
async def test_noisy_interleaved_multi_tool_stream_reassembles_two_complete_calls():
    with loopback_openai() as (url, _):
        provider = OpenAIProvider(_model(url, "sse_multitool"))
        completion = await provider.complete(
            prompt="local", timeout=3, tools=[{
                "type": "function", "function": {"name": "inspect", "parameters": {"type": "object"}}
            }])
        assert completion.finish_reason == "tool_calls"
        assert len(completion.tool_calls) == 2
        assert [call["id"] for call in completion.tool_calls] == ["call_one", "call_two"]
        assert [call["function"]["name"] for call in completion.tool_calls] == ["inspect", "move"]
        assert [json.loads(call["function"]["arguments"]) for call in completion.tool_calls] == [
            {"x": 2}, {"y": 3}]
        assert completion.ttft is not None


@pytest.mark.asyncio
async def test_sse_ignores_nonzero_choice_index():
    with loopback_openai() as (url, _):
        completion = await OpenAIProvider(_model(url, "sse_other_choice")).complete(
            prompt="local", timeout=3)
        assert completion.content == "correct"
        assert completion.finish_reason == "stop"


@pytest.mark.asyncio
async def test_malformed_usage_never_claims_measured_provider_tokens():
    with loopback_openai() as (url, _):
        completion = await OpenAIProvider(_model(url, "sse_bad_usage")).complete(
            prompt="local", timeout=3)
        metrics = completion.metrics("local")
        assert metrics["token_source"] == "estimated"
        assert type(metrics["prompt_tokens"]) is int and metrics["prompt_tokens"] > 0
        assert type(metrics["completion_tokens"]) is int and metrics["completion_tokens"] > 0


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name,expected_requests,expected_status", [
    ("rate_limit", 2, "graded"),
    ("server_500", 2, "graded"),
    ("invalid_request", 1, "provider_error"),
    ("sse_length", 1, "wrong"),
])
async def test_http_status_and_truncation_are_classified_and_persisted(
        tmp_path, model_name, expected_requests, expected_status):
    with loopback_openai(seed=123) as (url, state):
        store = Store(tmp_path / "http_status.sqlite")
        model = store.put_model(_model(url, model_name))
        run = await BenchmarkRunner(store).execute_direct(
            model["id"], suite="reasoning", test_ids=["R01"], seed=123)
        [item] = store.results(run["id"])
        summary = summarize(run["manifest"], [item])
        assert run["status"] == "completed"
        assert item["status"] == expected_status
        expected_score = 1.0 if expected_status == "graded" else 0.0 if expected_status == "wrong" else None
        assert item["score"] == expected_score
        assert summary["coverage"] == (1.0 if expected_status in ("graded", "wrong") else 0.0)
        assert state["counts"][model_name] == expected_requests
        store.close()


@pytest.mark.asyncio
async def test_provider_errors_and_echoed_model_text_never_expose_saved_api_key(tmp_path):
    from backend.reporting import export_report

    secret = "private-secret-token-do-not-export-54321"
    with loopback_openai(seed=123) as (url, state):
        store = Store(tmp_path / "secret.sqlite")
        for model_name in ("echo_secret_error", "sse_secret_echo"):
            model = store.put_model(_model(url, model_name, api_key=secret))
            run = await BenchmarkRunner(store).execute_direct(
                model["id"], suite="reasoning", test_ids=["R01"], seed=123)
            records = store.results(run["id"])
            events = store.events(run["id"])
            exported_json, _ = export_report(store, run["id"], "json")
            exported_html, _ = export_report(store, run["id"], "html")
            for item in (records, events, exported_json, exported_html):
                assert secret not in (item.decode(errors="replace") if isinstance(item, bytes)
                                      else json.dumps(item, default=str))
            assert state["counts"][model_name] == 1
        store.close()


@pytest.mark.asyncio
async def test_cancelled_retry_backoff_does_not_issue_second_http_request(tmp_path):
    with loopback_openai(seed=123) as (url, state):
        store = Store(tmp_path / "retry_cancel.sqlite")
        model = store.put_model(_model(url, "retry"))
        runner = BenchmarkRunner(store)
        await runner.start()
        try:
            run = await runner.submit(model["id"], suite="reasoning", test_ids=["R01"], seed=123)
            assert await asyncio.to_thread(state["started"].wait, 2)
            # Wait for the first 503 to be fully processed, so cancellation targets backoff.
            for _ in range(100):
                if state["counts"].get("retry") == 1 and store.run(run["id"])["status"] == "running":
                    break
                await asyncio.sleep(.005)
            runner.cancel(run["id"])
            assert await _settled(store, run["id"]) == "cancelled"
            assert state["counts"]["retry"] == 1
            assert store.results(run["id"]) == []
            assert not runner.resource_lock.locked()
        finally:
            await runner.stop()
            store.close()


@pytest.mark.asyncio
async def test_two_processes_with_distinct_noema_home_share_one_explicit_lease(tmp_path):
    import os

    lease_path = tmp_path / "installation-shared.lock"
    child_script = (
        "import asyncio,os,sys\n"
        "from backend.core.resource_lock import resource_lease\n"
        "async def main():\n"
        "  async with resource_lease(sys.argv[1]):\n"
        "    print(os.environ['NOEMA_HOME'], flush=True)\n"
        "asyncio.run(main())\n"
    )
    root = Path(__file__).resolve().parents[1]
    home_a, home_b = str(tmp_path / "separate-home-A"), str(tmp_path / "separate-home-B")
    child = None
    try:
        async with resource_lease(lease_path):
            child = await asyncio.create_subprocess_exec(
                sys.executable, "-B", "-c", child_script, str(lease_path),
                cwd=str(root), env={**os.environ, "NOEMA_HOME": home_b},
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            assert home_a != home_b
            await asyncio.sleep(.2)
            assert child.returncode is None
        stdout, stderr = await asyncio.wait_for(child.communicate(), timeout=5)
        assert child.returncode == 0, stderr.decode(errors="replace")
        assert stdout.decode().strip() == home_b
    finally:
        if child is not None and child.returncode is None:
            child.kill()
            await child.wait()
