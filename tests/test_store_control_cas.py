"""Atomic SQLite lifecycle/controls with independent isolated connections.

All database files are temporary and live inside .validation/acceptance-recovery.
No inference, server, production database, port, GPU or Docker is accessed.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import sqlite3
import tempfile
import threading

import pytest

from backend.storage.db import Store


@contextmanager
def _stores():
    root = Path(__file__).resolve().parents[1] / ".validation" / "acceptance-recovery"
    assert root.is_dir()
    with tempfile.TemporaryDirectory(prefix="sqlite-cas-worker6-", dir=root) as folder:
        path = Path(folder) / "isolated.sqlite3"
        left = Store(path)
        right = Store(path)
        try:
            yield left, right
        finally:
            left.close()
            right.close()


def _run(store: Store) -> str:
    model = store.put_model({"name": "mock fixture", "base_url": "mock://local"})
    return store.create_run(model["id"], {
        "dataset_version": "1.2", "seed": 100,
        "test_ids": ["F01"], "repeats": 1,
        "model": {"id": model["id"], "name": model["name"]},
    })["id"]


def test_two_connections_cancel_same_queued_run_once():
    with _stores() as (a, b):
        run_id = _run(a)
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = [pool.submit(store.apply_control, run_id, "cancel") for store in (a, b)]
            replies = [item.result(timeout=5) for item in pending]
        assert sorted(reply["changed"] for reply in replies) == [False, True]
        assert a.run(run_id)["status"] == "cancelled"
        assert b.control_request(run_id) == "cancel"
        events = a.events(run_id)
        assert [event["kind"] for event in events] == ["cancelled"]


def test_cancel_dominates_concurrent_pause_of_queued_run():
    with _stores() as (a, b):
        for _ in range(12):
            run_id = _run(a)
            gate = threading.Barrier(2, timeout=5)

            def invoke(store, action):
                gate.wait(timeout=5)
                try:
                    return store.apply_control(run_id, action)
                except ValueError:
                    return {"rejected": True}

            with ThreadPoolExecutor(max_workers=2) as pool:
                pending = [
                    pool.submit(invoke, a, "cancel"),
                    pool.submit(invoke, b, "pause"),
                ]
                [call.result(timeout=5) for call in pending]
            assert a.run(run_id)["status"] == "cancelled"
            assert a.control_request(run_id) == "cancel"
            # A winning queued pause now emits its own terminal event before
            # a subsequent cancellation. The opposite scheduling order emits
            # only cancelled; both histories are valid and deterministic.
            kinds = [e["kind"] for e in a.events(run_id)]
            assert kinds in (["cancelled"], ["paused", "cancelled"])


def test_two_connections_pause_queued_run_emits_one_terminal_event():
    with _stores() as (a, b):
        run_id = _run(a)
        assert b.apply_control(run_id, "pause") == {
            "changed": True, "status": "paused", "event": True,
        }
        with pytest.raises(ValueError, match="Only queued/running"):
            a.apply_control(run_id, "pause")
        assert a.run(run_id)["status"] == "paused"
        assert [e["kind"] for e in b.events(run_id)] == ["paused"]


def test_finish_race_cancel_has_one_consistent_terminal_status_event():
    with _stores() as (a, b):
        for _ in range(12):
            run_id = _run(a)
            a.set_run_status(run_id, "running")
            gate = threading.Barrier(2, timeout=5)

            def cancel():
                gate.wait(timeout=5)
                return a.apply_control(run_id, "cancel")

            def complete():
                gate.wait(timeout=5)
                return b.finish_run(run_id, "completed", {"run_id": run_id, "summary": {}})

            with ThreadPoolExecutor(max_workers=2) as pool:
                calls = [pool.submit(cancel), pool.submit(complete)]
                [call.result(timeout=5) for call in calls]
            final = a.run(run_id)["status"]
            assert final in {"cancelled", "completed"}
            events = a.events(run_id)
            assert len(events) == 1, events
            assert events[0]["kind"] == final
            assert b.finish_run(run_id, "completed", {"run_id": run_id}) == {
                "changed": False, "status": final, "event": False,
            }


def test_resume_is_atomic_and_never_resurrects_a_completed_run():
    with _stores() as (a, b):
        run_id = _run(a)
        original_manifest = a.run(run_id)["manifest"]
        assert a.apply_control(run_id, "pause") == {
            "changed": True, "status": "paused", "event": True,
        }
        assert b.control_request(run_id) == "pause"
        changed, run = b.resume_if_stopped(run_id)
        assert changed and run["status"] == "queued"
        assert b.control_request(run_id) is None
        assert [e["kind"] for e in a.events(run_id)] == ["paused", "resumed"]
        assert a.run(run_id)["manifest"] == original_manifest
        a.set_run_status(run_id, "running")
        assert b.finish_run(run_id, "completed", {"run_id": run_id})["changed"]
        changed, run = a.resume_if_stopped(run_id)
        assert not changed and run["status"] == "completed"
        assert [e["kind"] for e in b.events(run_id)] == ["paused", "resumed", "completed"]


def test_rollback_if_terminal_event_insert_fails():
    with _stores() as (a, b):
        run_id = _run(a)
        a.set_run_status(run_id, "running")
        a.connection.execute("""
            CREATE TRIGGER deny_completed BEFORE INSERT ON events
            WHEN NEW.kind='completed' BEGIN
                SELECT RAISE(ABORT, 'test-only event failure');
            END
        """)
        a.connection.commit()
        with pytest.raises(sqlite3.IntegrityError, match="test-only event failure"):
            b.finish_run(run_id, "completed", {"run_id": run_id})
        assert a.run(run_id)["status"] == "running"
        assert a.events(run_id) == []
        assert a.connection.execute("PRAGMA foreign_key_check").fetchall() == []


def test_rollback_if_control_cancel_event_insert_fails():
    with _stores() as (a, b):
        run_id = _run(a)
        a.connection.execute("""
            CREATE TRIGGER deny_cancel BEFORE INSERT ON events
            WHEN NEW.kind='cancelled' BEGIN
                SELECT RAISE(ABORT, 'test-only cancel event failure');
            END
        """)
        a.connection.commit()
        with pytest.raises(sqlite3.IntegrityError, match="test-only cancel event failure"):
            b.apply_control(run_id, "cancel")
        assert a.run(run_id)["status"] == "queued"
        assert a.control_request(run_id) is None
        assert a.events(run_id) == []


def test_rollback_if_resumed_event_insert_fails():
    with _stores() as (a, b):
        run_id = _run(a)
        a.apply_control(run_id, "pause")
        a.connection.execute("""
            CREATE TRIGGER deny_resume BEFORE INSERT ON events
            WHEN NEW.kind='resumed' BEGIN
                SELECT RAISE(ABORT, 'test-only resumed event failure');
            END
        """)
        a.connection.commit()
        with pytest.raises(sqlite3.IntegrityError, match="test-only resumed event failure"):
            b.resume_if_stopped(run_id)
        assert a.run(run_id)["status"] == "paused"
        assert a.control_request(run_id) == "pause"
        assert [e["kind"] for e in a.events(run_id)] == ["paused"]


def test_queued_preflight_failure_and_missing_run():
    with _stores() as (a, b):
        run_id = _run(a)
        assert b.finish_run(run_id, "failed", {"error": "Frozen model changed"}) == {
            "changed": True, "status": "failed", "event": True,
        }
        assert a.run(run_id)["error"] == "Frozen model changed"
        assert [e["kind"] for e in a.events(run_id)] == ["failed"]
        assert not a.finish_run(run_id, "failed", {"error": "again"})["changed"]
        with pytest.raises(KeyError):
            b.apply_control("missing-run", "cancel")
        with pytest.raises(KeyError):
            b.resume_if_stopped("missing-run")
        with pytest.raises(KeyError):
            b.finish_run("missing-run", "completed", {})


def test_persisted_running_cancel_overrides_completed_and_clears_on_resume():
    with _stores() as (a, b):
        run_id = _run(a)
        a.set_run_status(run_id, "running")
        assert b.apply_control(run_id, "cancel") == {
            "changed": False, "status": "running", "event": False,
        }
        assert a.control_request(run_id) == "cancel"
        # Even a later pause cannot replace the persisted cancellation.
        assert a.apply_control(run_id, "pause")["status"] == "running"
        assert a.control_request(run_id) == "cancel"
        reply = b.finish_run(run_id, "completed", {"run_id": run_id, "summary": {}})
        assert reply == {"changed": True, "status": "cancelled", "event": True}
        assert a.run(run_id)["status"] == "cancelled"
        assert [e["kind"] for e in a.events(run_id)] == ["cancelled"]
        resumed, run = a.resume_if_stopped(run_id)
        assert resumed and run["status"] == "queued"
        assert b.control_request(run_id) is None
        assert [e["kind"] for e in b.events(run_id)] == ["cancelled", "resumed"]


def test_running_pause_does_not_lose_a_fully_completed_run():
    with _stores() as (a, b):
        run_id = _run(a)
        a.set_run_status(run_id, "running")
        assert b.apply_control(run_id, "pause")["status"] == "running"
        assert a.control_request(run_id) == "pause"
        assert a.finish_run(run_id, "completed", {"run_id": run_id}) == {
            "changed": True, "status": "completed", "event": True,
        }
        assert b.run(run_id)["status"] == "completed"
        assert b.control_request(run_id) is None
        assert [e["kind"] for e in b.events(run_id)] == ["completed"]
