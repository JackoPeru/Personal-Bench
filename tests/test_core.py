"""NOEMA core acceptance checks; all run offline with CPU only."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import threading
import time

import pytest
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.core.catalog import MODULES, catalog_hash, generate_catalog, grade_case, public_case, reference_answer
from backend.core.runner import BenchmarkRunner
from backend.core.resource_lock import resource_lease
from backend.core.scoring import compare_manifests, summarize
from backend.metrics.performance import measure
from backend.providers.openai import OpenAIProvider
from backend.reporting import export_report
from backend.storage.db import Store


def _mock_model():
    return {"name": "NOEMA synthetic", "provider_model": "fixture", "base_url": "mock://local", "engine": "mock",
            "quantization": "none", "context_window": 400000, "tool_protocol": "native"}


def test_dataset_manifest_matches_current_source():
    from backend.core.catalog import source_hashes
    saved = json.loads((Path(__file__).resolve().parents[1] / "benchmark" / "manifest.json").read_text("utf-8"))
    assert saved["dataset_version"] == "5.2-pilot2"
    assert saved["sha256"] == catalog_hash(100)
    assert saved["grader_source_sha256"] == source_hashes()


def test_archived_v11_manifest_is_preserved_and_never_comparable_to_pilot():
    root = Path(__file__).resolve().parents[1]
    old_path = root / "benchmark" / "manifests" / "noema-v1.1-seed100.json"
    old = json.loads(old_path.read_text(encoding="utf-8"))
    current = json.loads((root / "benchmark" / "manifest.json").read_text(encoding="utf-8"))
    assert old["dataset_version"] == "1.1"
    assert old["sha256"] == "c7604930fb94d2cec09558ee4bb14f0d8a822fcb38e473c4a4ffa9ac5a3594b0"
    assert current["dataset_version"] == "5.2-pilot2"
    assert old["sha256"] != current["sha256"]
    old_run = {"dataset_version": old["dataset_version"], "dataset_hash": old["sha256"]}
    new_run = {"dataset_version": current["dataset_version"], "dataset_hash": current["sha256"]}
    comparison = compare_manifests(old_run, new_run)
    assert not comparison["comparable"]
    assert "dataset_version" in comparison["differences"]
    assert "dataset_hash" in comparison["differences"]


def test_dataset_exact_counts_and_private_oracles():
    tests = generate_catalog(100)
    assert len(tests) == 100
    assert len(set(x["id"] for x in tests)) == 100
    assert [(c, sum(t["category"] == c for t in tests)) for c, _, _ in MODULES] == [(c, n) for c, _, n in MODULES]
    for t in tests:
        public = public_case(t)
        assert not any(k.startswith("_") for k in public)
        assert set(public) <= {"id", "title", "category", "difficulty", "version", "seed", "prompt", "max_tokens", "timeout", "metadata"}
        assert isinstance(public["prompt"], str) and len(public["prompt"]) > 40


def test_determinism_and_seed_variation():
    assert catalog_hash(123) == catalog_hash(123)
    assert catalog_hash(123) != catalog_hash(124)
    assert json.dumps([public_case(c) for c in generate_catalog(123)], ensure_ascii=False, sort_keys=True) == json.dumps(
        [public_case(c) for c in generate_catalog(123)], ensure_ascii=False, sort_keys=True)


def test_references_and_deliberately_wrong():
    for test in generate_catalog(100):
        if test["category"] in {"programming", "debugging"}:
            continue  # Requires secure isolated Docker runtime; covered by category unit tests and runtime tests.
        correct = grade_case(test, reference_answer(test))
        assert correct["score"] == 1.0 and correct["status"] == "graded", (test["id"], correct)
        wrong = grade_case(test, "NOT_A_VALID_ANSWER_xx")
        assert wrong["score"] != 1.0, (test["id"], wrong)


@pytest.mark.parametrize("test_id", ["R01", "A01", "L01", "F01", "I01"])
def test_untrusted_deep_json_is_model_invalid_not_benchmark_error(test_id):
    case = next(case for case in generate_catalog(100) if case["id"] == test_id)
    # An adversarial LLM must not selectively turn a hard question into an
    # unscored infrastructure failure by exhausting the JSON parser stack.
    for response in ("[" * 512 + "0" + "]" * 512,
                     "{" * 512 + '"x":0' + "}" * 512,
                     "x" * 1_048_577):
        graded = grade_case(case, response)
        assert graded["status"] == "invalid", (test_id, graded)
        assert graded["score"] == 0.0, (test_id, graded)
        assert "limit" in graded["details"].lower()


def test_response_depth_count_ignores_quoted_json_delimiters_and_internal_grader_defects(monkeypatch):
    from backend.core.catalog import _json_output_limit_violation
    from benchmark.frontier import reasoning

    assert _json_output_limit_violation('{"message":"' + "[[{" * 700 + '"}') is None
    real_bug = lambda _case, _reply: (_ for _ in ()).throw(RecursionError("internal oracle recursion"))
    monkeypatch.setattr(reasoning, "grade", real_bug)
    case = next(case for case in generate_catalog(100) if case["id"] == "R01")
    result = grade_case(case, "{}")
    assert result["status"] == "benchmark_error" and result["score"] is None


def test_scoring_partial_invalid_and_official():
    manifest = {"test_ids": [f"R{i:02d}" for i in range(1, 21)] + [f"P{i:02d}" for i in range(1, 21)] +
                [f"D{i:02d}" for i in range(1, 16)] + [f"A{i:02d}" for i in range(1, 16)] +
                [f"L{i:02d}" for i in range(1, 16)] + [f"F{i:02d}" for i in range(1, 11)] +
                [f"I{i:02d}" for i in range(1, 6)], "repeats": 1}
    results = [{"test_id": t, "repetition": 0, "status": "graded", "score": 1.0} for t in manifest["test_ids"]]
    all_good = summarize(manifest, results)
    assert all_good["capability_official"] is True and all_good["capability_score"] == 100
    assert summarize({**manifest, "synthetic": True}, results)["capability_official"] is False
    results[0]["status"], results[0]["score"] = "invalid", 0.0
    still_valid = summarize(manifest, results)
    assert still_valid["capability_official"] and still_valid["capability_score"] == 99
    results[-1]["status"], results[-1]["score"] = "unsupported", None
    partial = summarize(manifest, results)
    assert not partial["capability_official"] and partial["graded"] == 99 and partial["coverage"] == 0.99
    corrupted = [*results[:-1], {"test_id": "ZZ99", "repetition": 0, "status": "graded", "score": 1.0}]
    assert not summarize(manifest, corrupted)["capability_official"]
    assert summarize(manifest, corrupted)["unexpected_records"] == 1
    duplicate = [*results[:-1], {"test_id": "R01", "repetition": 0, "status": "graded", "score": 1.0}]
    assert not summarize(manifest, duplicate)["capability_official"]
    assert summarize(manifest, duplicate)["unexpected_records"] == 1


def test_manifest_comparability():
    a = {"dataset_version": "1.0", "dataset_hash": "a", "seed": 1, "test_ids": ["R01"], "temperature": 0,
         "timeout": 60, "max_tokens": 64, "repeats": 1, "tool_protocol": "native", "model": {"engine": "A"}}
    b = {**a, "temperature": 1, "model": {"engine": "B"}}
    assert not compare_manifests(a, b)["comparable"]
    assert "engine" in compare_manifests(a, b)["environment_differences"]


def test_sandbox_timeout_remains_non_scored_and_not_official(monkeypatch):
    from benchmark import programming

    case = generate_catalog(100)[20]  # P01, no sandbox run
    monkeypatch.setattr(programming, "grade", lambda _case, _text: {
        "score": 0.0, "status": "timeout", "details": "Sandbox execution timed out."})
    grade = grade_case(case, "def solve(data): return data")
    assert grade["status"] == "timeout" and grade["score"] is None
    summary = summarize({"test_ids": ["P01"], "repeats": 1},
                        [{"test_id": "P01", "repetition": 0, "score": grade["score"], "status": grade["status"]}])
    assert summary["graded"] == 0 and summary["coverage"] == 0
    assert summary["capability_score"] is None and not summary["capability_official"]


def test_store_idempotent_persistence(tmp_path):
    path = tmp_path / "sqlite.db"
    db = Store(path)
    model = db.put_model(_mock_model())
    run = db.create_run(model["id"], {"seed": 5, "test_ids": ["R01"], "repeats": 1})
    value = {"run_id": run["id"], "test_id": "R01", "repetition": 0, "score": 0.5, "status": "graded", "response": "ABC", "details": {"method": "oracle"}, "metrics": {}}
    db.put_result(value)
    db.put_result({**value, "score": 1.0})
    assert len(db.results(run["id"])) == 1
    assert db.results(run["id"])[0]["score"] == 0.5
    db.set_run_status(run["id"], "running")
    db.close()
    db = Store(path)
    db.mark_interrupted()
    assert db.run(run["id"])["status"] == "interrupted"
    assert db.completed_keys(run["id"]) == {("R01", 0)}
    db.close()


@pytest.mark.asyncio
async def test_mock_runner_and_report(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    model = store.put_model(_mock_model())
    runner = BenchmarkRunner(store)
    run = await runner.execute_direct(model["id"], suite="reasoning", test_ids=["R01", "R02"], seed=78, repeats=3)
    assert run["status"] == "completed"
    rows = store.results(run["id"])
    assert len(rows) == 6 and all(r["score"] == 1 for r in rows)
    summary = summarize(run["manifest"], rows)
    assert summary["coverage"] == 1 and not summary["capability_official"]
    assert run["manifest"]["synthetic"] is True
    for fmt in ["json", "csv", "html", "pdf"]:
        body, kind = export_report(store, run["id"], fmt)
        assert body and kind
        if fmt == "html":
            assert b"NOEMA-100" in body
    store.close()


@pytest.mark.asyncio
async def test_full_100_mock_run_distinguishes_unsupported_sandbox(tmp_path):
    store = Store(tmp_path / "full.sqlite")
    model = store.put_model(_mock_model())
    runner = BenchmarkRunner(store)
    run = await runner.execute_direct(model["id"], suite="full", seed=102)
    entries = store.results(run["id"])
    assert run["status"] == "completed"
    assert len(entries) == 100
    by_id = {entry["test_id"]: entry for entry in entries}
    for test in generate_catalog(102):
        entry = by_id[test["id"]]
        if entry["status"] == "unsupported":
            assert entry["score"] is None
        else:
            assert entry["score"] == 1.0, (entry["test_id"], entry["details"])
    summary = summarize(run["manifest"], entries)
    assert not summary["capability_official"]
    assert summary["coverage"] <= 1.0
    sandbox_unsupported = [e for e in entries if e["status"] == "unsupported"]
    assert len(sandbox_unsupported) in (0, 35)
    assert all(e["test_id"].startswith(("P", "D")) for e in sandbox_unsupported)
    store.close()


@pytest.mark.asyncio
async def test_three_repetitions_of_all_100_are_distinct_and_never_official_without_sandbox(tmp_path, monkeypatch):
    """CPU-only full pipeline, 300 saved attempts, no untrusted host code."""
    from backend.core.catalog import DATASET_VERSION
    from sandbox import runner as sandbox_runner

    # This fixture MUST NOT launch Docker even if a daemon is installed on
    # another user's machine. It is not a substitute for live Docker gating.
    monkeypatch.setattr(sandbox_runner.shutil, "which", lambda command: None)
    store = Store(tmp_path / "three-repeats.sqlite3")
    model = store.put_model(_mock_model())
    run = await BenchmarkRunner(store).execute_direct(
        model["id"], suite="full", seed=100, repeats=3, temperature=0,
    )
    rows = store.results(run["id"])
    assert run["status"] == "completed"
    assert len(rows) == 300
    assert len({(row["test_id"], row["repetition"]) for row in rows}) == 300
    assert all({row["repetition"] for row in rows if row["test_id"] == case["id"]} == {0, 1, 2}
               for case in generate_catalog(100))
    assert all(row["status"] == "unsupported" and row["score"] is None
               for row in rows if row["test_id"].startswith(("P", "D")))
    scored = [row for row in rows if row["status"] in ("graded", "wrong", "invalid")]
    assert len(scored) == 65 * 3
    summary = summarize(run["manifest"], rows)
    assert (summary["expected"], summary["recorded"], summary["graded"]) == (300, 300, 195)
    assert summary["coverage"] == .65 and not summary["capability_official"]
    assert run["manifest"]["dataset_version"] == DATASET_VERSION
    assert run["manifest"]["dataset_hash"] == catalog_hash(100)
    assert run["manifest"]["synthetic"] is True
    # Events are intentionally paged at 200 for SSE clients. Reconcile all
    # pages instead of mistaking the page limit for dropped test results.
    events = []
    after = 0
    while True:
        page = store.events(run["id"], after=after)
        if not page:
            break
        events.extend(page)
        assert page[-1]["sequence"] > after
        after = page[-1]["sequence"]
    assert len([event for event in events if event["kind"] == "test_result"]) == 300
    for fmt in ("json", "csv", "html", "pdf"):
        rendered, _ = export_report(store, run["id"], fmt)
        assert rendered
        assert b"api_key" not in rendered
    store.close()


def test_api_models_runs_sse_reports_and_compare(tmp_path):
    app = create_app(tmp_path / "api.sqlite")
    with TestClient(app) as client:
        assert client.get("/api/health").json()["tests"] == 100
        model = client.post("/api/models", json=_mock_model())
        assert model.status_code == 200, model.text
        model_id = model.json()["id"]
        created = client.post("/api/runs", json={"model_id": model_id, "suite": "reasoning", "test_ids": ["R01"], "seed": 8})
        assert created.status_code == 202, created.text
        run_id = created.json()["id"]
        for _ in range(200):
            data = client.get(f"/api/runs/{run_id}").json()
            if data["run"]["status"] not in ("queued", "running"):
                break
            time.sleep(0.025)
        assert data["run"]["status"] == "completed", data
        assert data["summary"]["capability_score"] == 100
        assert client.get(f"/api/reports/{run_id}?format=html").status_code == 200
        assert client.get(f"/api/reports/{run_id}?format=csv").status_code == 200
        assert client.get(f"/api/compare?run_a={run_id}&run_b={run_id}").json()["compatibility"]["comparable"]
        response = client.get(f"/api/runs/{run_id}/events")
        assert response.status_code == 200 and "event: progress" in response.text
        test = client.get("/api/tests/R01").json()
        assert test["id"] == "R01" and "_answer" not in test
        assert client.get("/api/overview").json()["runs"] >= 1


def test_openai_sse_chunks_tool_and_usage():
    from backend.providers.openai import Completion
    c = Completion(streamed=True)
    fragments = {}
    start = time.perf_counter()
    OpenAIProvider._apply_stream(c, json.dumps({"choices": [{"delta": {"content": "hello"}}]}), fragments, start)
    OpenAIProvider._apply_stream(c, json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "write", "arguments": '{"text":"hi"}'}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}), fragments, start)
    assert c.content == "hello" and c.ttft is not None
    assert fragments[0]["function"]["name"] == "write"
    assert json.loads(fragments[0]["function"]["arguments"]) == {"text": "hi"}
    assert c.metrics("x")["token_source"] == "provider"


@pytest.mark.asyncio
async def test_performance_mock_all_levels():
    data = await measure(_mock_model(), concurrencies=[1, 2, 4, 8], capture_hardware=False, output_tokens=16, prompt_size=64)
    assert [l["concurrency"] for l in data["levels"]] == [1, 2, 4, 8]
    assert all(l["requests_completed"] == l["concurrency"] for l in data["levels"])
    assert all(l["token_source"] != "provider" for l in data["levels"])
    assert data["prefill_duration"] is None
    from hashlib import sha256
    assert data["model_config_hash"] == sha256(json.dumps(_mock_model(), sort_keys=True, default=str).encode()).hexdigest()


@pytest.mark.asyncio
async def test_parent_cancellation_cleans_up_child_task(tmp_path):
    store = Store(tmp_path / "cancel.sqlite")
    runner = BenchmarkRunner(store)
    child_cleaned = asyncio.Event()
    async def slow_request():
        try:
            await asyncio.Event().wait()
        finally:
            child_cleaned.set()
    parent = asyncio.create_task(runner._call_with_cancel(slow_request(), asyncio.Event()))
    await asyncio.sleep(0.02)
    parent.cancel()
    with pytest.raises(asyncio.CancelledError):
        await parent
    assert child_cleaned.is_set()
    store.close()


@pytest.mark.asyncio
async def test_sandbox_grade_cancel_waits_for_real_worker_cleanup(tmp_path, monkeypatch):
    """A cancelled grade cannot keep a container running after the runner unlocks."""
    from backend.core import runner as runner_module
    from sandbox import runner as sandbox_module

    store = Store(tmp_path / "grade_cancel.sqlite")
    runner = BenchmarkRunner(store)
    entered = threading.Event()
    exited = threading.Event()

    def fake_grader(_case, _content):
        entered.set()
        try:
            while not sandbox_module._cancelled():
                time.sleep(0.005)
            return {"score": None, "status": "cancelled", "details": "worker stopped"}
        finally:
            exited.set()

    monkeypatch.setattr(runner_module, "grade_case", fake_grader)
    cancellation = asyncio.Event()
    active = asyncio.create_task(runner._grade_isolated({"id": "P01"}, "source", cancellation))
    for _ in range(100):
        if entered.is_set():
            break
        await asyncio.sleep(0.01)
    assert entered.is_set()
    cancellation.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(active, timeout=2)
    assert exited.is_set(), "Grade thread must stop before releasing inference resources"
    store.close()


@pytest.mark.asyncio
async def test_pause_resume_persists_only_unfinished_repetitions(tmp_path, monkeypatch):
    from backend.core.runner import Sample

    store = Store(tmp_path / "resume.sqlite")
    model_id = store.put_model(_mock_model())["id"]
    runner = BenchmarkRunner(store)
    admitted = asyncio.Event()
    proceed = asyncio.Event()
    original_evaluate = runner._evaluate
    calls = 0

    async def gated(case, model, provider, manifest, cancellation, repetition):
        nonlocal calls
        calls += 1
        if calls == 1:
            admitted.set()
            await proceed.wait()
        return await original_evaluate(case, model, provider, manifest, cancellation, repetition)

    monkeypatch.setattr(runner, "_evaluate", gated)
    await runner.start()
    run = await runner.submit(model_id, suite="reasoning", test_ids=["R01", "R02", "R03"])
    await asyncio.wait_for(admitted.wait(), 2)
    runner.pause(run["id"])
    proceed.set()
    for _ in range(100):
        if store.run(run["id"])["status"] == "paused":
            break
        await asyncio.sleep(0.02)
    assert store.run(run["id"])["status"] == "paused"
    assert len(store.results(run["id"])) == 1
    await runner.resume(run["id"])
    await asyncio.wait_for(runner.queue.join(), timeout=5)
    assert store.run(run["id"])["status"] == "completed"
    assert len(store.results(run["id"])) == 3
    assert calls == 3, "Previously scored test must not be repeated"
    await runner.stop()
    store.close()


@pytest.mark.asyncio
async def test_cancelled_attempt_not_persisted(tmp_path, monkeypatch):
    store = Store(tmp_path / "stop.sqlite")
    model_id = store.put_model(_mock_model())["id"]
    runner = BenchmarkRunner(store)
    admitted = asyncio.Event()
    proceed = asyncio.Event()
    original_evaluate = runner._evaluate

    async def gated(*args):
        admitted.set()
        await proceed.wait()
        return await original_evaluate(*args)

    monkeypatch.setattr(runner, "_evaluate", gated)
    await runner.start()
    run = await runner.submit(model_id, suite="reasoning", test_ids=["R01", "R02"])
    await asyncio.wait_for(admitted.wait(), 2)
    runner.cancel(run["id"])
    proceed.set()
    await asyncio.wait_for(runner.queue.join(), 5)
    assert store.run(run["id"])["status"] == "cancelled"
    assert not store.results(run["id"])
    await runner.stop()
    store.close()


def test_context_insufficient(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    model = store.put_model({**_mock_model(), "context_window": 128})
    runner = BenchmarkRunner(store)
    run = asyncio.run(runner.execute_direct(model["id"], suite="long_context", test_ids=["L01"], seed=10))
    rows = store.results(run["id"])
    assert len(rows) == 1 and rows[0]["status"] == "unsupported" and rows[0]["score"] is None
    assert not summarize(run["manifest"], rows)["capability_official"]
    store.close()


@pytest.mark.asyncio
async def test_resource_lease_serializes_multiple_file_handles(tmp_path):
    path = tmp_path / "inference.lock"
    acquired = asyncio.Event()

    async def competitor():
        async with resource_lease(path):
            acquired.set()

    async with resource_lease(path):
        contender = asyncio.create_task(competitor())
        await asyncio.sleep(0.15)
        assert not acquired.is_set()
    await asyncio.wait_for(contender, 2)
    assert acquired.is_set()
