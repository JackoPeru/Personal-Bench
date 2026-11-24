"""A foreign run ID must not create an orphan event row.

All SQLite files are disposable and under .validation/acceptance-recovery.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from backend.storage.db import Store


def test_orphan_event_is_rejected_and_normal_event_still_succeeds():
    base = Path(__file__).resolve().parents[1] / ".validation" / "acceptance-recovery"
    assert base.is_dir()
    with TemporaryDirectory(prefix="worker6-orphan-event-", dir=base) as root:
        store = Store(Path(root) / "data" / "test.sqlite3")
        try:
            with pytest.raises(KeyError, match="missing-run"):
                store.event("missing-run", "test_result", {"completed": 1})
            assert store.events("missing-run") == []
            model = store.put_model({"name": "CPU fixture", "base_url": "mock://local"})
            run = store.create_run(model["id"], {"test_ids": ["R01"], "repeats": 1})
            sequence = store.event(run["id"], "queued", {"run_id": run["id"]})
            assert sequence > 0
            assert [event["kind"] for event in store.events(run["id"])] == ["queued"]
            assert store.connection.execute("PRAGMA foreign_key_check").fetchall() == []
        finally:
            store.close()
