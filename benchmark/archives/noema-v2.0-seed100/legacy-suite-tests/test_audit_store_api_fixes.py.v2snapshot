"""CPU-only regressions for orphan recovery, SSE, and performance request bounds.

All state is stored in pytest's isolated temporary directory. No real provider,
Docker daemon, GPU, or production database is accessed.
"""

from __future__ import annotations

import json
from hashlib import sha256
import sqlite3

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.api.app import PerformanceInput, _current_runtime_source_sha256, create_app
from backend.core import runner_runtime
from backend.core.catalog import DATASET_VERSION, MODULES, catalog_hash
from backend.core.resource_lock import resource_lease
from backend.metrics.performance import measure
from backend.storage.db import Store


def _orphan(store: Store, name: str) -> str:
    model = store.put_model({"id": name, "name": name, "base_url": "mock://local"})
    run = store.create_run(model["id"], {"test_ids": ["R01"], "repeats": 1})
    store.event(run["id"], "queued", {"run_id": run["id"]})
    store.set_run_status(run["id"], "running")
    store.event(run["id"], "started", {"run_id": run["id"]})
    return run["id"]


def test_startup_reconciliation_respects_cancel_and_publishes_exactly_one_terminal(tmp_path):
    store = Store(tmp_path / "isolated.sqlite3")
    try:
        cancelled = _orphan(store, "cancel-me")
        interrupted = _orphan(store, "interrupt-me")
        assert store.apply_control(cancelled, "cancel")["status"] == "running"
        assert store.apply_control(interrupted, "pause")["status"] == "running"

        store.mark_interrupted()
        assert store.run(cancelled)["status"] == "cancelled"
        assert store.run(interrupted)["status"] == "interrupted"
        assert store.control_request(cancelled) == "cancel"
        assert store.control_request(interrupted) == "pause"
        assert [e["kind"] for e in store.events(cancelled)] == ["queued", "started", "cancelled"]
        assert [e["kind"] for e in store.events(interrupted)] == ["queued", "started", "interrupted"]
        assert store.events(cancelled)[-1]["payload"] == {"run_id": cancelled, "completed": 0}

        # Repeated start/reconciliation must not duplicate terminal SSE events.
        store.mark_interrupted()
        assert [e["kind"] for e in store.events(cancelled)].count("cancelled") == 1
        assert [e["kind"] for e in store.events(interrupted)].count("interrupted") == 1
    finally:
        store.close()


def test_reconciliation_rolls_back_state_if_terminal_event_cannot_commit(tmp_path):
    store = Store(tmp_path / "isolated.sqlite3")
    try:
        run_id = _orphan(store, "rollback")
        store.connection.executescript("""
            CREATE TRIGGER reject_orphan_terminal BEFORE INSERT ON events
            WHEN NEW.kind IN ('interrupted','cancelled') BEGIN
                SELECT RAISE(ABORT, 'test-only terminal event failure');
            END;
        """)
        with pytest.raises(sqlite3.IntegrityError, match="test-only terminal event failure"):
            store.mark_interrupted()
        assert store.run(run_id)["status"] == "running"
        assert [e["kind"] for e in store.events(run_id)] == ["queued", "started"]
    finally:
        store.close()


def test_orphan_recovery_terminal_event_reaches_sse_client(tmp_path, monkeypatch):
    db_path = tmp_path / "data" / "isolated.sqlite3"
    private_lease = tmp_path / "private-inference.lock"
    monkeypatch.setattr(runner_runtime, "resource_lease",
                        lambda **kwargs: resource_lease(private_lease, **kwargs))
    store = Store(db_path)
    try:
        interrupted = _orphan(store, "sse-interrupted")
        cancelled = _orphan(store, "sse-cancelled")
        store.apply_control(cancelled, "cancel")
    finally:
        store.close()

    with TestClient(create_app(db_path)) as client:
        for run_id, status in ((interrupted, "interrupted"), (cancelled, "cancelled")):
            # TestClient GET completes because the stream closes after its terminal event.
            response = client.get(f"/api/runs/{run_id}/events")
            assert response.status_code == 200
            frames = [json.loads(line.removeprefix("data: "))
                      for line in response.text.splitlines() if line.startswith("data: ")]
            assert [frame["event"] for frame in frames] == ["queued", "started", status]
            assert frames[-1]["run_id"] == run_id
            assert frames[-1]["completed"] == 0
            assert client.get(f"/api/runs/{run_id}").json()["run"]["status"] == status


@pytest.mark.parametrize("levels", [
    [], [1, 1], [0], [33], [1] * 100_000, list(range(1, 10)),
])
def test_performance_input_rejects_unbounded_duplicate_or_invalid_levels(levels):
    with pytest.raises(ValidationError):
        PerformanceInput(model_id="test-model", concurrencies=levels)


@pytest.mark.asyncio
@pytest.mark.parametrize("levels", [[], [1, 1], [0], [33], [1] * 100_000, list(range(1, 10))])
async def test_direct_performance_measure_rejects_invalid_levels_before_provider(levels, monkeypatch):
    def forbidden_provider(_model):
        pytest.fail("Invalid workload reached inference provider")

    monkeypatch.setattr("backend.metrics.performance.make_provider", forbidden_provider)
    with pytest.raises(ValueError):
        await measure({"base_url": "mock://local"}, concurrencies=levels,
                      capture_hardware=False)


def test_eight_distinct_performance_levels_are_accepted():
    payload = PerformanceInput(model_id="test-model", concurrencies=list(range(1, 9)))
    assert payload.concurrencies == list(range(1, 9))


def test_overview_ranking_isolated_by_dataset_runtime_and_comparison_settings(tmp_path, monkeypatch):
    db_path = tmp_path / "data" / "ranking.sqlite3"
    private_lease = tmp_path / "ranking-private-inference.lock"
    monkeypatch.setattr(runner_runtime, "resource_lease",
                        lambda **kwargs: resource_lease(private_lease, **kwargs))
    current_runtime = _current_runtime_source_sha256()
    current_dataset = catalog_hash(100)
    test_ids = [f"{prefix}{n:02d}" for _, prefix, count in MODULES for n in range(1, count + 1)]
    assert len(test_ids) == 100
    store = Store(db_path)

    def insert_official(name: str, score: float, *, version=DATASET_VERSION,
                        dataset_hash=current_dataset, runtime=current_runtime, temperature=0.0):
        model = store.put_model({"id": name, "name": name,
                                 "base_url": "http://127.0.0.1:1/v1"})
        manifest = {
            "dataset_version": version, "dataset_hash": dataset_hash, "seed": 100,
            "test_ids": test_ids, "suite": "full", "repeats": 1, "synthetic": False,
            "model_config_hash": sha256(name.encode()).hexdigest(),
            "temperature": temperature, "max_tokens": None, "timeout": None,
            "timeout_multiplier": 1.0, "tool_protocol": "native", "sandbox_image_id": None,
            "reasoning_effort": "none", "enable_thinking": None,
            "top_p": None, "top_k": None, "min_p": None,
            "model": {"name": name, "engine": "test", "quantization": "none",
                      "hardware": "CPU fixture", "context_window": 32768},
        }
        if runtime is not None:
            manifest["runtime_source_sha256"] = runtime
        run = store.create_run(model["id"], manifest)
        for test_id in test_ids:
            store.put_result({"run_id": run["id"], "test_id": test_id,
                              "repetition": 0, "status": "graded", "score": score,
                              "response": "trusted fixture", "details": {}, "metrics": {}})
        store.set_run_status(run["id"], "completed")
        return run["id"]

    try:
        older_dataset = insert_official("older-dataset", 1.0, version="1.2",
                                         dataset_hash="1" * 64)
        older_runtime = insert_official("older-runtime", 1.0,
                                         runtime={"scoring_runtime": "2" * 64,
                                                  "runner_runtime": "3" * 64,
                                                  "provider_openai": "4" * 64,
                                                  "sandbox_runtime": "5" * 64})
        unverified = insert_official("unverified-legacy", 1.0, runtime=None)
        different_sampling = insert_official("different-sampling", 1.0,
                                              temperature=1.0)
        current_lower = insert_official("current-lower", .75)
        current_higher = insert_official("current-higher", .9)
    finally:
        store.close()

    with TestClient(create_app(db_path)) as client:
        response = client.get("/api/overview")
        assert response.status_code == 200, response.text
        overview = response.json()
        assert [item["run_id"] for item in overview["ranking"]] == [current_higher, current_lower]
        assert overview["ranking_scope"]["comparable"] is True
        assert overview["ranking_scope"]["dataset_version"] == DATASET_VERSION
        assert overview["ranking_scope"]["dataset_hash"] == current_dataset
        assert overview["ranking_scope"]["runtime_source_sha256"] == current_runtime
        cohorts = overview["ranking_cohorts"]
        assert len(cohorts) == 5
        by_run_id = {item["run_id"]: cohort
                     for cohort in cohorts for item in cohort["runs"]}
        assert set(by_run_id) == {older_dataset, older_runtime, unverified,
                                  different_sampling, current_lower, current_higher}
        assert by_run_id[current_lower] is by_run_id[current_higher]
        assert by_run_id[different_sampling] is not by_run_id[current_higher]
        assert by_run_id[older_dataset]["dataset_version"] == "1.2"
        assert by_run_id[older_runtime]["runtime_source_sha256"] != current_runtime
        assert by_run_id[unverified]["comparable"] is False
        assert by_run_id[unverified]["reason_codes"] == ["unknown_runtime"]
        assert by_run_id[unverified]["runs"][0]["capability"] == 100.0
