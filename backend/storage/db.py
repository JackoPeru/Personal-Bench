"""Crash-tolerant, local SQLite store. Result rows are uniquely keyed and idempotent."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
from threading import RLock
from typing import Any
from datetime import datetime, timezone
import uuid
from urllib.parse import urlsplit


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("NOEMA_HOME", str(PROJECT_ROOT)))
DB_PATH = DATA_DIR / "data" / "noema.sqlite3"


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def encode(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def decode(value: str | None) -> Any:
    return json.loads(value) if value else {}


def validate_base_url(base_url: str) -> None:
    """Reject embedded URL credentials that would leak through public models.

    Cloud and LAN provider addresses remain supported when selected by the
    user; authentication belongs in the dedicated, redacted api_key field.
    """
    if base_url == "mock://local":
        return
    if not isinstance(base_url, str) or not base_url:
        raise ValueError("Provider base_url must be a valid HTTP(S) URL")
    try:
        parsed = urlsplit(base_url)
        port = parsed.port
        valid = (
            parsed.scheme in {"http", "https"}
            and parsed.hostname is not None
            and parsed.username is None
            and parsed.password is None
            and not parsed.query
            and not parsed.fragment
            and not any(character.isspace() or character == "\\" for character in base_url)
            and (port is None or port > 0)
        )
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(
            "Provider base_url must be HTTP(S) without embedded credentials, "
            "query, fragment, whitespace or backslashes; use api_key for authentication"
        )


class ResultWriteCancelled(RuntimeError):
    """A durable cancellation intent won the race against result persistence."""


class Store:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or DB_PATH)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30)
        self.connection.row_factory = sqlite3.Row
        self.lock = RLock()
        with self.lock:
            # SQLite does not enforce REFERENCES unless each connection enables
            # foreign keys. Apply this before any implicit schema transaction.
            self.connection.execute("PRAGMA foreign_keys=ON")
            self.connection.execute("PRAGMA journal_mode=WAL")
            self.connection.execute("PRAGMA busy_timeout=30000")
            self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS models (
                id TEXT PRIMARY KEY, config TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY, model_id TEXT NOT NULL, manifest TEXT NOT NULL,
                status TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                error TEXT, FOREIGN KEY(model_id) REFERENCES models(id)
            );
            CREATE TABLE IF NOT EXISTS results (
                run_id TEXT NOT NULL, test_id TEXT NOT NULL, repetition INTEGER NOT NULL,
                score REAL, status TEXT NOT NULL, response TEXT, details TEXT NOT NULL,
                duration REAL, ttft REAL, prompt_tokens INTEGER, completion_tokens INTEGER,
                token_source TEXT, metrics TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL,
                PRIMARY KEY (run_id,test_id,repetition),
                FOREIGN KEY(run_id) REFERENCES runs(id)
            );
            CREATE TABLE IF NOT EXISTS events (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
                kind TEXT NOT NULL, payload TEXT NOT NULL, at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS event_run_idx ON events(run_id,sequence);
            CREATE TABLE IF NOT EXISTS performance (
                id TEXT PRIMARY KEY, model_id TEXT NOT NULL, config TEXT NOT NULL,
                summary TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS run_controls (
                run_id TEXT PRIMARY KEY REFERENCES runs(id),
                action TEXT NOT NULL CHECK(action IN ('cancel','pause')),
                requested_at TEXT NOT NULL
            );
            """)
            self.connection.commit()

    def close(self) -> None:
        with self.lock:
            self.connection.close()

    def _rows(self, query: str, params: tuple = ()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.connection.execute(query, params).fetchall()]

    def put_model(self, config: dict[str, Any]) -> dict:
        config = dict(config)
        config["id"] = config.get("id") or str(uuid.uuid4())
        if not config.get("name") or not config.get("base_url"):
            raise ValueError("Model name and base_url are required")
        validate_base_url(config["base_url"])
        with self.lock, self.connection:
            existed = self.connection.execute("SELECT created_at FROM models WHERE id=?", (config["id"],)).fetchone()
            created = existed["created_at"] if existed else utcnow()
            self.connection.execute("INSERT OR REPLACE INTO models VALUES (?,?,?)", (config["id"], encode(config), created))
        return config

    def models(self) -> list[dict]:
        return [decode(r["config"]) for r in self._rows("SELECT config FROM models ORDER BY created_at DESC")]

    def model(self, model_id: str) -> dict | None:
        rows = self._rows("SELECT config FROM models WHERE id=?", (model_id,))
        return decode(rows[0]["config"]) if rows else None

    def create_run(self, model_id: str, manifest: dict) -> dict:
        run_id, now = str(uuid.uuid4()), utcnow()
        with self.lock, self.connection:
            self.connection.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?)", (run_id, model_id, encode(manifest), "queued", now, now, None))
        return self.run(run_id)

    def run(self, run_id: str) -> dict | None:
        rows = self._rows("SELECT * FROM runs WHERE id=?", (run_id,))
        if not rows:
            return None
        run = rows[0]
        run["manifest"] = decode(run["manifest"])
        return run

    def runs(self, limit: int = 100) -> list[dict]:
        result = self._rows("SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,))
        for r in result:
            r["manifest"] = decode(r["manifest"])
        return result

    def queued_run_ids(self) -> list[str]:
        """Return every queued run, oldest first, without a history-page cap.

        Startup recovery needs the full durable queue. Using ``runs(10000)``
        can permanently strand an older job when the database has a longer
        history, even if only one of those historical jobs is still queued.
        """
        return [row["id"] for row in self._rows(
            "SELECT id FROM runs WHERE status='queued' ORDER BY created_at ASC,id ASC"
        )]

    def has_pending_runs(self) -> bool:
        """Check the entire durable queue, not a truncated history page."""
        with self.lock:
            return self.connection.execute(
                "SELECT EXISTS(SELECT 1 FROM runs WHERE status IN ('queued','running'))"
            ).fetchone()[0] != 0

    def set_run_status(self, run_id: str, status: str, error: str | None = None) -> None:
        with self.lock, self.connection:
            self.connection.execute("UPDATE runs SET status=?,updated_at=?,error=? WHERE id=?", (status, utcnow(), error, run_id))

    def mark_interrupted(self) -> None:
        """Reconcile orphaned executors and their durable controls atomically.

        The caller holds the cross-process inference lease, so every ``running``
        row is orphaned. A previously requested cancellation still takes
        precedence; each terminal transition publishes exactly one SSE event.
        """
        with self.lock, self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            orphans = self.connection.execute("""
                SELECT runs.id, run_controls.action,
                       (SELECT COUNT(*) FROM results WHERE run_id=runs.id) AS completed
                FROM runs LEFT JOIN run_controls ON run_controls.run_id=runs.id
                WHERE runs.status='running'
            """).fetchall()
            for orphan in orphans:
                status = "cancelled" if orphan["action"] == "cancel" else "interrupted"
                now = utcnow()
                self.connection.execute(
                    "UPDATE runs SET status=?,updated_at=? WHERE id=? AND status='running'",
                    (status, now, orphan["id"]),
                )
                self.connection.execute(
                    "INSERT INTO events (run_id,kind,payload,at) VALUES (?,?,?,?)",
                    (orphan["id"], status, encode({"run_id": orphan["id"],
                                                   "completed": orphan["completed"]}), now),
                )

    def _insert_result(self, item: dict) -> bool:
        """Insert one result without hiding violations other than duplicate keys.

        INSERT OR IGNORE hides NOT NULL and CHECK failures as well as duplicate
        primary keys. Only an already-persisted repetition may be skipped.
        The caller owns the SQLite transaction and this connection's RLock.
        """
        fields = ("run_id", "test_id", "repetition", "score", "status", "response", "details", "duration", "ttft", "prompt_tokens", "completion_tokens", "token_source", "metrics", "created_at")
        values = [encode(item.get(k, {})) if k in {"details", "metrics"} else item.get(k) for k in fields]
        values[-1] = values[-1] or utcnow()
        cursor = self.connection.execute(
            f"INSERT INTO results ({','.join(fields)}) VALUES ({','.join('?' for _ in fields)}) "
            "ON CONFLICT(run_id,test_id,repetition) DO NOTHING", values,
        )
        return cursor.rowcount == 1

    def put_result(self, item: dict) -> bool:
        with self.lock, self.connection:
            return self._insert_result(item)

    def record_result_and_event(self, item: dict, progress: dict) -> bool:
        """Atomically persist a repetition and its single progress event.

        A crash cannot leave an event for a missing result (or a result with no
        event), and a duplicate repetition never emits duplicate progress.
        Both operations roll back on any non-primary-key constraint violation.
        A cancellation committed before this transaction rejects the write
        with ResultWriteCancelled; False means ONLY a duplicate repetition.
        """
        with self.lock, self.connection:
            # Lock out concurrent cancel/pause/resume writers before reading the
            # persisted control. Checking outside this transaction would allow
            # a remote process to cancel between our read and the INSERT.
            self.connection.execute("BEGIN IMMEDIATE")
            control = self.connection.execute(
                "SELECT action FROM run_controls WHERE run_id=?", (item["run_id"],)
            ).fetchone()
            if control is not None and control["action"] == "cancel":
                raise ResultWriteCancelled(
                    f"Result write cancelled for run {item['run_id']}"
                )
            inserted = self._insert_result(item)
            if inserted:
                self.connection.execute(
                    "INSERT INTO events (run_id,kind,payload,at) VALUES (?,?,?,?)",
                    (item["run_id"], "test_result", encode(progress), utcnow()),
                )
            return inserted

    def results(self, run_id: str) -> list[dict]:
        rows = self._rows("SELECT * FROM results WHERE run_id=? ORDER BY test_id,repetition", (run_id,))
        for r in rows:
            r["details"] = decode(r["details"])
            r["metrics"] = decode(r["metrics"])
        return rows

    def completed_keys(self, run_id: str) -> set[tuple[str, int]]:
        return {(r["test_id"], r["repetition"]) for r in self._rows("SELECT test_id,repetition FROM results WHERE run_id=?", (run_id,))}

    def request_control(self, run_id: str, action: str) -> None:
        """Publish a process-independent cancellation/pause request.

        Cancellation dominates pause atomically across SQLite connections.
        Repeated, lower-priority pause requests never replace a cancellation.
        """
        if action not in {"cancel", "pause"}:
            raise ValueError("Control action must be 'cancel' or 'pause'")
        with self.lock, self.connection:
            self.connection.execute("""
                INSERT INTO run_controls (run_id, action, requested_at)
                VALUES (?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    action = CASE
                        WHEN run_controls.action = 'cancel' OR excluded.action = 'cancel'
                        THEN 'cancel' ELSE 'pause'
                    END,
                    requested_at = CASE
                        WHEN run_controls.action = 'cancel' AND excluded.action = 'pause'
                        THEN run_controls.requested_at ELSE excluded.requested_at
                    END
            """, (run_id, action, utcnow()))

    def control_request(self, run_id: str) -> str | None:
        rows = self._rows("SELECT action FROM run_controls WHERE run_id=?", (run_id,))
        return rows[0]["action"] if rows else None

    def clear_control(self, run_id: str) -> None:
        with self.lock, self.connection:
            self.connection.execute("DELETE FROM run_controls WHERE run_id=?", (run_id,))

    def apply_control(self, run_id: str, action: str) -> dict:
        """Apply cancel/pause against the current state in one write transaction.

        ``changed`` indicates a status transition, not merely a newly stored
        running-run control request. ``event`` reports a committed event row.
        This is the cross-process counterpart of the legacy request_control.
        """
        if action not in {"cancel", "pause"}:
            raise ValueError("Control action must be 'cancel' or 'pause'")
        with self.lock, self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            row = self.connection.execute(
                "SELECT status FROM runs WHERE id=?", (run_id,)
            ).fetchone()
            if row is None:
                raise KeyError(run_id)
            before = row["status"]
            if action == "pause" and before not in {"queued", "running"}:
                raise ValueError("Only queued/running jobs can be paused")
            if action == "cancel" and before not in {"queued", "running", "paused", "interrupted"}:
                return {"changed": False, "status": before, "event": False}

            self.connection.execute("""
                INSERT INTO run_controls (run_id, action, requested_at)
                VALUES (?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    action = CASE
                        WHEN run_controls.action = 'cancel' OR excluded.action = 'cancel'
                        THEN 'cancel' ELSE 'pause'
                    END,
                    requested_at = CASE
                        WHEN run_controls.action = 'cancel' AND excluded.action = 'pause'
                        THEN run_controls.requested_at ELSE excluded.requested_at
                    END
            """, (run_id, action, utcnow()))
            after = before
            event = False
            if action == "cancel" and before in {"queued", "paused", "interrupted"}:
                after = "cancelled"
                event = True
            elif action == "pause" and before == "queued":
                # A concurrent cancellation has priority over this pause.
                intent = self.connection.execute(
                    "SELECT action FROM run_controls WHERE run_id=?", (run_id,)
                ).fetchone()["action"]
                after = "cancelled" if intent == "cancel" else "paused"
                # A queued job has no executor to publish its terminal pause.
                # The status change and SSE event must share this transaction.
                event = True

            if after != before:
                self.connection.execute(
                    "UPDATE runs SET status=?,updated_at=?,error=NULL WHERE id=?",
                    (after, utcnow(), run_id),
                )
            if event:
                self.connection.execute(
                    "INSERT INTO events (run_id,kind,payload,at) VALUES (?,?,?,?)",
                    (run_id, after, encode({"run_id": run_id}), utcnow()),
                )
            return {"changed": after != before, "status": after, "event": event}

    def resume_if_stopped(self, run_id: str) -> tuple[bool, dict]:
        """Atomically consume an old control and queue an eligible stopped run."""
        with self.lock, self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            row = self.connection.execute(
                "SELECT * FROM runs WHERE id=?", (run_id,)
            ).fetchone()
            if row is None:
                raise KeyError(run_id)
            run = dict(row)
            run["manifest"] = decode(run["manifest"])
            if run["status"] not in {"interrupted", "paused", "cancelled", "failed"}:
                return False, run
            saved = self.connection.execute(
                "SELECT COUNT(*) FROM results WHERE run_id=?", (run_id,)
            ).fetchone()[0]
            self.connection.execute("DELETE FROM run_controls WHERE run_id=?", (run_id,))
            now = utcnow()
            self.connection.execute(
                "UPDATE runs SET status='queued', updated_at=?, error=NULL WHERE id=?",
                (now, run_id),
            )
            self.connection.execute(
                "INSERT INTO events (run_id,kind,payload,at) VALUES (?,?,?,?)",
                (run_id, "resumed", encode({"run_id": run_id, "already_saved": saved}), now),
            )
            run.update(status="queued", updated_at=now, error=None)
            return True, run

    def finish_run(self, run_id: str, status: str, payload: dict) -> dict:
        """Commit one terminal status and its event without stale overwrites.

        In-flight cancellation wins over an executor's intended terminal
        status. A completed run cannot be changed by a late cancel/pause.
        ``queued`` is eligible only for a failed preflight under the lease.
        """
        if status not in {"completed", "paused", "cancelled", "interrupted", "failed"}:
            raise ValueError("Invalid terminal run status")
        with self.lock, self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            row = self.connection.execute(
                "SELECT status FROM runs WHERE id=?", (run_id,)
            ).fetchone()
            if row is None:
                raise KeyError(run_id)
            before = row["status"]
            if before != "running" and not (before == "queued" and status == "failed"):
                return {"changed": False, "status": before, "event": False}

            intent = self.connection.execute(
                "SELECT action FROM run_controls WHERE run_id=?", (run_id,)
            ).fetchone()
            actual = "cancelled" if intent is not None and intent["action"] == "cancel" else status
            event_payload = payload
            if actual == "cancelled" and status != "cancelled":
                event_payload = {"run_id": run_id}
                if "completed" in payload:
                    event_payload["completed"] = payload["completed"]
            now = utcnow()
            self.connection.execute(
                "UPDATE runs SET status=?,updated_at=?,error=? WHERE id=?",
                (actual, now, payload.get("error") if actual == "failed" else None, run_id),
            )
            self.connection.execute(
                "INSERT INTO events (run_id,kind,payload,at) VALUES (?,?,?,?)",
                (run_id, actual, encode(event_payload), now),
            )
            if actual in {"completed", "failed"}:
                self.connection.execute("DELETE FROM run_controls WHERE run_id=?", (run_id,))
            return {"changed": True, "status": actual, "event": True}

    def event(self, run_id: str, kind: str, payload: dict) -> int:
        with self.lock, self.connection:
            # Existing events tables have no run_id FK. Check parent existence
            # in the INSERT itself, so no other writer can race between a
            # separate SELECT check and the event insertion.
            cursor = self.connection.execute(
                "INSERT INTO events (run_id,kind,payload,at) "
                "SELECT ?,?,?,? WHERE EXISTS(SELECT 1 FROM runs WHERE id=?)",
                (run_id, kind, encode(payload), utcnow(), run_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(run_id)
            return int(cursor.lastrowid)

    def events(self, run_id: str, after: int = 0) -> list[dict]:
        result = self._rows("SELECT * FROM events WHERE run_id=? AND sequence>? ORDER BY sequence LIMIT 200", (run_id, after))
        for e in result:
            e["payload"] = decode(e["payload"])
        return result

    def save_performance(self, model_id: str, config: dict, summary: dict) -> dict:
        entry = {"id": str(uuid.uuid4()), "model_id": model_id, "config": config, "summary": summary, "created_at": utcnow()}
        with self.lock, self.connection:
            self.connection.execute("INSERT INTO performance VALUES (?,?,?,?,?)", (entry["id"], model_id, encode(config), encode(summary), entry["created_at"]))
        return entry

    def performance(self, model_id: str | None = None) -> list[dict]:
        rows = self._rows("SELECT * FROM performance WHERE model_id=? ORDER BY created_at DESC", (model_id,)) if model_id else self._rows("SELECT * FROM performance ORDER BY created_at DESC")
        for row in rows:
            row["config"], row["summary"] = decode(row["config"]), decode(row["summary"])
        return rows
