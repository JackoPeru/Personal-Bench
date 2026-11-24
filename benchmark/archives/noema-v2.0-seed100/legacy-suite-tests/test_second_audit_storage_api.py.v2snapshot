"""Second-audit regressions: isolated SQLite and loopback TestClient only.

No real provider, GPU, Docker, or production storage is used.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from hashlib import sha256
import importlib
import json
import sqlite3
import threading

import pytest
from fastapi.testclient import TestClient

from backend.api.app import _current_runtime_source_sha256, create_app
from backend.storage.db import Store


def _new_queued(store: Store, name: str = "test-model") -> str:
    store.put_model({"id": name, "name": name, "base_url": "mock://local"})
    run = store.create_run(name, {"test_ids": ["R01"], "repeats": 1,
                                  "model": {"name": name}})
    store.event(run["id"], "queued", {"run_id": run["id"]})
    return run["id"]


def _mock_private_lease(monkeypatch):
    @asynccontextmanager
    async def no_op_lease(*args, **kwargs):
        yield

    monkeypatch.setattr(importlib.import_module("backend.core.runner_runtime"),
                        "resource_lease", no_op_lease)
    monkeypatch.setattr(importlib.import_module("backend.api.app"),
                        "resource_lease", no_op_lease)


def test_queued_pause_publishes_terminal_sse_and_does_not_duplicate(tmp_path, monkeypatch):
    _mock_private_lease(monkeypatch)
    db = tmp_path / "data" / "isolated.sqlite3"
    store = Store(db)
    try:
        run_id = _new_queued(store)
        outcome = store.apply_control(run_id, "pause")
        assert outcome == {"changed": True, "status": "paused", "event": True}
        assert [entry["kind"] for entry in store.events(run_id)] == ["queued", "paused"]
        assert store.events(run_id)[-1]["payload"] == {"run_id": run_id}
        with pytest.raises(ValueError, match="Only queued/running"):
            store.apply_control(run_id, "pause")
        assert [entry["kind"] for entry in store.events(run_id)] == ["queued", "paused"]
    finally:
        store.close()

    with TestClient(create_app(db)) as client:
        response = client.get(f"/api/runs/{run_id}/events")
        assert response.status_code == 200
        events = [json.loads(line.removeprefix("data: "))
                  for line in response.text.splitlines() if line.startswith("data: ")]
        assert [event["event"] for event in events] == ["queued", "paused"]
        assert client.get(f"/api/runs/{run_id}").json()["run"]["status"] == "paused"


def test_queued_pause_rolls_back_if_terminal_sse_insert_fails(tmp_path):
    store = Store(tmp_path / "isolated.sqlite3")
    try:
        run_id = _new_queued(store)
        store.connection.executescript("""
            CREATE TRIGGER reject_paused_event BEFORE INSERT ON events
            WHEN NEW.kind='paused' BEGIN
              SELECT RAISE(ABORT, 'fixture cannot publish paused event');
            END;
        """)
        with pytest.raises(sqlite3.IntegrityError, match="fixture cannot publish"):
            store.apply_control(run_id, "pause")
        assert store.run(run_id)["status"] == "queued"
        assert store.control_request(run_id) is None
        assert [event["kind"] for event in store.events(run_id)] == ["queued"]
    finally:
        store.close()


def test_running_pause_is_intent_only_until_owner_finishes(tmp_path):
    store = Store(tmp_path / "isolated.sqlite3")
    try:
        run_id = _new_queued(store)
        store.set_run_status(run_id, "running")
        outcome = store.apply_control(run_id, "pause")
        assert outcome == {"changed": False, "status": "running", "event": False}
        assert store.control_request(run_id) == "pause"
        assert [event["kind"] for event in store.events(run_id)] == ["queued"]
    finally:
        store.close()


def test_queued_cancel_event_remains_cancelled(tmp_path):
    store = Store(tmp_path / "isolated.sqlite3")
    try:
        run_id = _new_queued(store)
        outcome = store.apply_control(run_id, "cancel")
        assert outcome == {"changed": True, "status": "cancelled", "event": True}
        assert [event["kind"] for event in store.events(run_id)] == ["queued", "cancelled"]
    finally:
        store.close()


def test_old_queued_job_outside_history_window_still_blocks_performance(tmp_path, monkeypatch):
    """10,000 recent completed runs must not hide one older queued run."""
    _mock_private_lease(monkeypatch)
    runner_mod = importlib.import_module("backend.core.runner_runtime")
    api_mod = importlib.import_module("backend.api.app")
    db = tmp_path / "data" / "private.sqlite3"
    store = Store(db)
    try:
        store.put_model({"id": "m", "name": "m", "base_url": "mock://local"})
        older = ("oldest-pending", "m", "{}", "queued",
                 "1970-01-01T00:00:00+00:00", "1970-01-01T00:00:00+00:00", None)
        recent = [(f"done-{i}", "m", "{}", "completed",
                   f"2026-11-22T21:00:00.{i:06d}+00:00",
                   "2026-11-22T21:00:00+00:00", None) for i in range(10_000)]
        with store.lock, store.connection:
            store.connection.executemany("INSERT INTO runs VALUES (?,?,?,?,?,?,?)",
                                         [older, *recent])
        assert len(store.runs(10000)) == 10_000
        assert all(item["id"] != "oldest-pending" for item in store.runs(10000))
        assert store.queued_run_ids() == ["oldest-pending"]
        assert store.has_pending_runs() is True
        store.close()
    except BaseException:
        store.close()
        raise

    async def hold_background_tasks(_self):
        await asyncio.Event().wait()

    async def forbid_real_measure(*args, **kwargs):
        pytest.fail("A queued run was ignored, causing a real performance measurement")

    monkeypatch.setattr(runner_mod.BenchmarkRunner, "_reconcile_orphans", hold_background_tasks)
    monkeypatch.setattr(runner_mod.BenchmarkRunner, "_work_loop", hold_background_tasks)
    monkeypatch.setattr(api_mod, "measure", forbid_real_measure)
    with TestClient(create_app(db)) as client:
        # The patched worker remains asleep: no mock or live inference runs.
        assert client.app.state.runner.queue.qsize() == 1
        response = client.post("/api/performance",
                               json={"model_id": "m", "concurrencies": [1],
                                     "capture_hardware": False})
        assert response.status_code == 409, response.text
        assert client.app.state.store.run("oldest-pending")["status"] == "queued"


def test_current_runtime_provenance_includes_provider_source():
    roots = importlib.import_module("backend.api.app").PROJECT_ROOT
    expected = {
        "scoring_runtime": roots / "backend/core/scoring_runtime.py",
        "runner_runtime": roots / "backend/core/runner_runtime.py",
        "provider_openai": roots / "backend/providers/openai.py",
        "sandbox_runtime": roots / "sandbox/runner_runtime.py",
    }
    attested = _current_runtime_source_sha256()
    assert set(attested) == set(expected)
    assert attested == {key: sha256(path.read_bytes()).hexdigest()
                        for key, path in expected.items()}


def test_late_persisted_queued_job_is_discovered_without_restart_or_duplicate(tmp_path, monkeypatch):
    """A second process may die after SQLite enqueue and before local scheduling."""
    _mock_private_lease(monkeypatch)
    runtime = importlib.import_module("backend.core.runner_runtime")
    db = tmp_path / "data" / "late-queued.sqlite3"
    initial = Store(db)
    initial.put_model({"id": "producer", "name": "producer", "base_url": "mock://local"})
    initial.close()

    seen: list[str] = []
    handled = threading.Event()

    async def fake_execute(self, run_id: str) -> None:
        # No model access or provider calls: test only scheduler ownership.
        seen.append(run_id)
        self.store.set_run_status(run_id, "completed")
        handled.set()

    monkeypatch.setattr(runtime.BenchmarkRunner, "_execute", fake_execute)

    with TestClient(create_app(db)) as client:
        assert client.app.state.runner.queue.empty()
        producer = Store(db)
        try:
            queued = producer.create_run("producer", {
                "test_ids": ["R01"], "repeats": 1,
                "model": {"name": "producer"},
            })
            run_id = queued["id"]
            producer.event(run_id, "queued", {"run_id": run_id})
        finally:
            producer.close()  # Simulate producer crash, with committed DB state.

        assert handled.wait(timeout=3), "Idle worker did not discover new durable queued row"
        assert client.app.state.store.run(run_id)["status"] == "completed"
        # The owner must not execute the same row a second time after polling.
        assert seen == [run_id]
