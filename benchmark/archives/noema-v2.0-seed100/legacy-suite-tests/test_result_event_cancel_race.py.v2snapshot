"""Cancel intent must win over a later result+SSE write.

Only disposable SQLite databases under .validation/acceptance-recovery are used.
No live inference, Docker, network listeners, GPU, or production data.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
import threading

import pytest

from backend.storage.db import ResultWriteCancelled, Store


@contextmanager
def _independent_stores():
    project = Path(__file__).resolve().parents[1]
    base = project / ".validation" / "acceptance-recovery"
    assert base.is_dir()
    with TemporaryDirectory(prefix="worker6-result-cancel-", dir=base) as folder:
        path = Path(folder) / "data" / "isolated.sqlite3"
        owner, remote = Store(path), Store(path)
        try:
            model = owner.put_model({"name": "synthetic-only", "base_url": "mock://local"})
            run = owner.create_run(model["id"], {"test_ids": ["R01"], "repeats": 2})
            owner.set_run_status(run["id"], "running")
            yield owner, remote, run["id"]
        finally:
            owner.close()
            remote.close()


def _result(run_id: str, repetition: int = 0) -> dict:
    return {
        "run_id": run_id, "test_id": "R01", "repetition": repetition,
        "score": 1.0, "status": "graded", "response": "fixture response",
        "details": {}, "metrics": {},
    }


def _progress(run_id: str, repetition: int = 0) -> dict:
    return {
        "run_id": run_id, "test_id": "R01", "repetition": repetition + 1,
        "completed": repetition + 1, "total": 2, "status": "graded", "score": 1.0,
    }


def test_remote_cancel_after_runner_precheck_rejects_late_result():
    """Simulate an already-done owner checkpoint followed by remote cancel."""
    with _independent_stores() as (owner, remote, run_id):
        assert owner.control_request(run_id) is None  # owner's stale precheck
        outcome = remote.apply_control(run_id, "cancel")
        assert outcome == {"changed": False, "status": "running", "event": False}
        assert remote.control_request(run_id) == "cancel"
        with pytest.raises(ResultWriteCancelled, match="cancel"):
            owner.record_result_and_event(_result(run_id), _progress(run_id))
        assert owner.results(run_id) == []
        assert owner.events(run_id) == []
        assert owner.run(run_id)["status"] == "running"  # owner finalizes separately


def test_cancelled_write_is_not_reported_as_duplicate_false():
    with _independent_stores() as (owner, remote, run_id):
        assert owner.record_result_and_event(_result(run_id), _progress(run_id)) is True
        assert remote.record_result_and_event(_result(run_id), _progress(run_id)) is False
        remote.request_control(run_id, "cancel")
        with pytest.raises(ResultWriteCancelled, match="cancel"):
            owner.record_result_and_event(_result(run_id, 1), _progress(run_id, 1))
        assert len(owner.results(run_id)) == 1
        assert [e["kind"] for e in owner.events(run_id)] == ["test_result"]


def test_paused_intent_does_not_implicitly_cancel_result():
    with _independent_stores() as (owner, remote, run_id):
        assert remote.apply_control(run_id, "pause")["status"] == "running"
        assert owner.record_result_and_event(_result(run_id), _progress(run_id)) is True
        assert len(remote.results(run_id)) == 1
        assert len(remote.events(run_id)) == 1


def test_rejected_cancelled_write_releases_sqlite_lock_for_later_resume():
    with _independent_stores() as (owner, remote, run_id):
        remote.request_control(run_id, "cancel")
        with pytest.raises(ResultWriteCancelled):
            owner.record_result_and_event(_result(run_id), _progress(run_id))
        # The failed writer must roll back its BEGIN IMMEDIATE: the second
        # process needs this lock to consume the cancellation on resume.
        remote.clear_control(run_id)
        assert owner.record_result_and_event(_result(run_id), _progress(run_id)) is True
        assert len(remote.results(run_id)) == 1
        assert [event["kind"] for event in remote.events(run_id)] == ["test_result"]


def test_cancel_waits_on_result_write_transaction_then_serializes():
    """The write gate must arbitrate both operations, not a stale read."""
    with _independent_stores() as (owner, remote, run_id):
        entered = threading.Event()
        release = threading.Event()
        original = owner._insert_result

        def delayed_insert(item):
            entered.set()
            assert release.wait(3), "test-only insert gate timed out"
            return original(item)

        owner._insert_result = delayed_insert
        with ThreadPoolExecutor(max_workers=2) as pool:
            writing = pool.submit(owner.record_result_and_event, _result(run_id), _progress(run_id))
            try:
                assert entered.wait(3)
                cancelling = pool.submit(remote.apply_control, run_id, "cancel")
                assert not cancelling.done(), "Cancel must wait for SQLite write lock"
            finally:
                release.set()
            assert writing.result(timeout=5) is True
            assert cancelling.result(timeout=5)["status"] == "running"
        assert len(owner.results(run_id)) == 1
        assert len(owner.events(run_id)) == 1
        assert remote.control_request(run_id) == "cancel"
        with pytest.raises(ResultWriteCancelled, match="cancel"):
            owner.record_result_and_event(_result(run_id, 1), _progress(run_id, 1))


def test_missing_run_cannot_accept_orphan_progress():
    with _independent_stores() as (owner, remote, run_id):
        with pytest.raises(Exception):
            owner.record_result_and_event(_result("nonexistent"), _progress("nonexistent"))
        assert owner.events("nonexistent") == []

