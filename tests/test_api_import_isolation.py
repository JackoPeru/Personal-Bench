"""Subprocess regression: importing the ASGI app cannot open default SQLite.

The subprocess redirects NOEMA_HOME to a temporary folder under .validation.
No production DB, network server, Docker or GPU is used.
"""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

import pytest


def test_api_import_and_app_construction_leave_default_db_unopened() -> None:
    source_root = Path(__file__).resolve().parents[1]
    code = """
from pathlib import Path
import os
import importlib
from fastapi.testclient import TestClient

home = Path(os.environ['NOEMA_HOME'])
default_db = home / 'data' / 'noema.sqlite3'
assert not default_db.exists()
module = importlib.import_module('backend.api.app')
assert module.app is not None
assert not default_db.exists(), 'ASGI import opened default SQLite'
assert not default_db.with_name(default_db.name + '-wal').exists()
assert not default_db.with_name(default_db.name + '-shm').exists()

explicit_db = home / 'explicit.sqlite3'
standalone = module.create_app(explicit_db)
assert not explicit_db.exists(), 'ASGI factory opened SQLite before lifespan'
assert not default_db.exists(), 'Explicit TestClient created default DB'
with TestClient(standalone) as client:
    response = client.get('/api/health')
    assert response.status_code == 200
    assert response.json()['dataset_version'] == '5.2-pilot2'
    assert explicit_db.exists()
    assert client.app.state.store.path == explicit_db
    assert client.app.state.runner.store.path == explicit_db
assert not default_db.exists(), 'Explicit TestClient touched default DB'

with TestClient(module.app) as client:
    assert client.get('/api/health').status_code == 200
    assert default_db.exists(), 'Default ASGI app did not open DB at lifespan start'
"""
    isolation_root = source_root / ".validation" / "acceptance-recovery"
    assert isolation_root.is_dir()
    with tempfile.TemporaryDirectory(prefix="api-import-worker6-", dir=isolation_root) as work:
        env = {**os.environ, "NOEMA_HOME": str(Path(work) / "isolated-home")}
        result = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=source_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stdout + "\n" + result.stderr


def test_sqlite_foreign_key_constraints_and_model_history_are_compatible() -> None:
    """Enforce real foreign keys without breaking edits of referenced models."""
    from backend.storage.db import Store

    root = Path(__file__).resolve().parents[1] / ".validation" / "acceptance-recovery"
    assert root.is_dir()
    with tempfile.TemporaryDirectory(prefix="sqlite-fk-worker6-", dir=root) as work:
        db = Store(Path(work) / "fixture.sqlite3")
        try:
            assert db.connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
            model = db.put_model({"name": "original", "base_url": "mock://local"})
            run = db.create_run(model["id"], {"test_ids": ["F01"], "repeats": 1})
            updated = db.put_model({**model, "name": "updated"})
            assert updated["name"] == "updated"
            assert db.model(model["id"])["name"] == "updated"
            assert db.run(run["id"])["model_id"] == model["id"]

            with pytest.raises(sqlite3.IntegrityError):
                db.create_run("missing-model", {"test_ids": ["F01"], "repeats": 1})
            with pytest.raises(sqlite3.IntegrityError):
                db.put_result({
                    "run_id": "missing-run", "test_id": "F01", "repetition": 0,
                    "score": 1.0, "status": "graded", "response": "fixture",
                    "details": {}, "metrics": {},
                })
            assert db.connection.execute("PRAGMA foreign_key_check").fetchall() == []
            assert db.results(run["id"]) == []
        finally:
            db.close()
