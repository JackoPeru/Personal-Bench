"""Cross-connection run control contract, all SQLite files under .validation.

No production database, inference provider, network listener or GPU is used.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import sqlite3
import tempfile

import pytest

from backend.storage.db import Store


@contextmanager
def _isolated_db():
    root = Path(__file__).resolve().parents[1] / ".validation" / "acceptance-recovery"
    assert root.is_dir(), "Isolated acceptance directory is required"
    with tempfile.TemporaryDirectory(prefix="sqlite-control-worker6-", dir=root) as folder:
        yield Path(folder) / "control.sqlite3"


def _run(store: Store) -> dict:
    model = store.put_model({"name": "CPU-only fixture", "base_url": "mock://local"})
    return store.create_run(model["id"], {"test_ids": ["F01"], "repeats": 1})


def test_cross_connection_visibility_and_cancel_priority():
    with _isolated_db() as path:
        first, second = Store(path), Store(path)
        try:
            run_id = _run(first)["id"]
            assert first.control_request(run_id) is None
            assert second.control_request(run_id) is None
            first.request_control(run_id, "pause")
            assert second.control_request(run_id) == "pause"
            second.request_control(run_id, "cancel")
            assert first.control_request(run_id) == "cancel"
            cancel_time = second._rows(
                "SELECT requested_at FROM run_controls WHERE run_id=?", (run_id,)
            )[0]["requested_at"]
            first.request_control(run_id, "pause")
            assert second.control_request(run_id) == "cancel"
            assert first._rows(
                "SELECT requested_at FROM run_controls WHERE run_id=?", (run_id,)
            )[0]["requested_at"] == cancel_time
            first.clear_control(run_id)
            assert second.control_request(run_id) is None
            second.clear_control(run_id)
            assert first.control_request(run_id) is None
        finally:
            first.close()
            second.close()


def test_invalid_action_and_nonexistent_run_rejected_by_foreign_key():
    with _isolated_db() as path:
        store = Store(path)
        try:
            assert store.connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
            with pytest.raises(ValueError):
                store.request_control("missing-run", "restart")
            with pytest.raises(sqlite3.IntegrityError):
                store.request_control("missing-run", "cancel")
            assert store.control_request("missing-run") is None
            assert store._rows("PRAGMA foreign_key_check") == []
        finally:
            store.close()


def test_simultaneous_independent_store_requests_are_atomic():
    with _isolated_db() as path:
        first, second = Store(path), Store(path)
        try:
            run_id = _run(first)["id"]
            for _ in range(12):
                first.clear_control(run_id)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    calls = [
                        pool.submit(first.request_control, run_id, "cancel"),
                        pool.submit(second.request_control, run_id, "pause"),
                    ]
                    for call in calls:
                        call.result(timeout=5)
                assert first.control_request(run_id) == "cancel"
                assert second.control_request(run_id) == "cancel"
            assert first._rows("PRAGMA foreign_key_check") == []
        finally:
            first.close()
            second.close()


def test_additive_table_creation_preserves_old_run_manifest_and_results():
    with _isolated_db() as path:
        store = Store(path)
        run = _run(store)
        store.put_result({
            "run_id": run["id"], "test_id": "F01", "repetition": 0,
            "score": 0.4, "status": "graded", "response": "persisted",
            "details": {}, "metrics": {},
        })
        store.connection.execute("DROP TABLE run_controls")
        store.connection.commit()
        store.close()

        reopened = Store(path)
        try:
            assert reopened.run(run["id"])["manifest"] == run["manifest"]
            assert reopened.results(run["id"])[0]["response"] == "persisted"
            assert reopened.control_request(run["id"]) is None
            reopened.request_control(run["id"], "cancel")
            assert reopened.control_request(run["id"]) == "cancel"
            assert reopened._rows("PRAGMA foreign_key_check") == []
        finally:
            reopened.close()
