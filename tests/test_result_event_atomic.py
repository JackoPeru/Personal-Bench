"""Atomic progress durability checks on private SQLite databases only."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import sqlite3

import pytest

from backend.storage.db import Store


def _new_run(store: Store) -> str:
    model = store.put_model({"name": "trusted CPU fixture", "base_url": "mock://local"})
    return store.create_run(model["id"], {"test_ids": ["R01"], "repeats": 24})["id"]


def _result(run_id: str, repetition: int = 0, status: str | None = "graded") -> dict:
    return {
        "run_id": run_id, "test_id": "R01", "repetition": repetition,
        "status": status, "score": 1.0, "response": "trusted",
        "details": {}, "metrics": {},
    }


def _progress(run_id: str, repetition: int = 0) -> dict:
    return {"run_id": run_id, "test_id": "R01", "repetition": repetition + 1,
            "completed": repetition + 1, "total": 24, "status": "graded", "score": 1.0}


def test_one_result_is_committed_with_exactly_one_progress_event(tmp_path):
    store = Store(tmp_path / "private" / "data.sqlite3")
    try:
        run_id = _new_run(store)
        frozen = store.run(run_id)["manifest"]
        assert store.record_result_and_event(_result(run_id), _progress(run_id)) is True
        assert store.record_result_and_event(_result(run_id), _progress(run_id)) is False
        assert len(store.results(run_id)) == 1
        assert [event["kind"] for event in store.events(run_id)] == ["test_result"]
        assert store.run(run_id)["manifest"] == frozen
    finally:
        store.close()


def test_null_status_and_orphan_run_raise_instead_of_silently_dropping_result(tmp_path):
    store = Store(tmp_path / "private" / "data.sqlite3")
    try:
        run_id = _new_run(store)
        with pytest.raises(sqlite3.IntegrityError):
            store.record_result_and_event(_result(run_id, status=None), _progress(run_id))
        with pytest.raises(sqlite3.IntegrityError):
            store.put_result(_result("does-not-exist"))
        assert not store.results(run_id)
        assert store.events(run_id) == []
    finally:
        store.close()


def test_failed_event_insert_rolls_back_new_result(tmp_path):
    store = Store(tmp_path / "private" / "data.sqlite3")
    try:
        run_id = _new_run(store)
        store.connection.execute(
            "CREATE TRIGGER fail_progress BEFORE INSERT ON events "
            "WHEN NEW.kind='test_result' BEGIN SELECT RAISE(ABORT, 'event rejected'); END"
        )
        with pytest.raises(sqlite3.IntegrityError):
            store.record_result_and_event(_result(run_id), _progress(run_id))
        assert store.results(run_id) == []
        assert store.events(run_id) == []
        store.connection.execute("DROP TRIGGER fail_progress")
        assert store.record_result_and_event(_result(run_id), _progress(run_id))
    finally:
        store.close()


def test_two_independent_connections_insert_each_repetition_once(tmp_path):
    path = tmp_path / "private" / "data.sqlite3"
    first, second = Store(path), Store(path)
    try:
        run_id = _new_run(first)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for repetition in range(12):
                result = _result(run_id, repetition)
                progress = _progress(run_id, repetition)
                calls = (
                    pool.submit(first.record_result_and_event, result, progress),
                    pool.submit(second.record_result_and_event, result, progress),
                )
                assert sorted(f.result(timeout=5) for f in calls) == [False, True]
        assert len(first.results(run_id)) == 12
        assert len([e for e in first.events(run_id) if e["kind"] == "test_result"]) == 12
        assert first._rows("PRAGMA foreign_key_check") == []
    finally:
        first.close()
        second.close()
