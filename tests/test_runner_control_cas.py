"""Race regressions for linearizable run controls (private SQLite/CPU only).

These tests intentionally force interleavings which ordinary timing-based
stress tests often miss. No production DB, GPU, Docker, or remote provider.
"""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path

import pytest

from backend.core import runner as runner_module
from backend.core.resource_lock import resource_lease
from backend.core.runner import BenchmarkRunner, build_manifest
from backend.storage.db import Store


def _isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(
        runner_module, "resource_lease",
        lambda **kwargs: resource_lease(tmp_path / "private-inference.lock", **kwargs),
    )
    monkeypatch.setattr(runner_module, "sandbox_image_id", lambda: None)
    db_path = tmp_path / "data" / "isolated.sqlite3"
    a, b = Store(db_path), Store(db_path)
    model = a.put_model({
        "name": "synthetic CPU", "base_url": "mock://local",
        "context_window": 1000000,
    })
    manifest = build_manifest(model, seed=101, suite="reasoning", test_ids=["R01"])
    run_id = a.create_run(model["id"], manifest)["id"]
    return a, b, run_id


def _pause_and_gate_first_read(store: Store, run_id: str, monkeypatch):
    store.set_run_status(run_id, "paused")
    entered = threading.Event()
    release = threading.Event()
    original = store.run

    def gated_read(rid):
        row = original(rid)
        if rid == run_id and row["status"] == "paused" and not entered.is_set():
            entered.set()
            assert release.wait(timeout=8), "Private concurrency gate never released"
        return row

    monkeypatch.setattr(store, "run", gated_read)
    return entered, release


async def _wait_thread_event(event: threading.Event):
    assert await asyncio.wait_for(asyncio.to_thread(event.wait, 5), 6)


@pytest.mark.asyncio
async def test_stale_cancel_cannot_revert_completed_run(tmp_path, monkeypatch):
    a, b, run_id = _isolate(tmp_path, monkeypatch)
    entered, release = _pause_and_gate_first_read(a, run_id, monkeypatch)
    canceller, owner = BenchmarkRunner(a), BenchmarkRunner(b)
    task = None
    try:
        task = asyncio.create_task(asyncio.to_thread(canceller.cancel, run_id))
        await _wait_thread_event(entered)
        await owner.resume(run_id)
        await owner._execute(run_id)
        assert b.run(run_id)["status"] == "completed"
        assert len(b.results(run_id)) == 1
        release.set()
        try:
            await asyncio.wait_for(task, 5)
        except ValueError:
            # CAS is permitted to reject the stale request instead of a no-op.
            pass
        assert b.run(run_id)["status"] == "completed"
        assert b.control_request(run_id) is None
        kinds = [event["kind"] for event in b.events(run_id)]
        assert kinds.count("completed") == 1 and "cancelled" not in kinds
    finally:
        release.set()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        a.close()
        b.close()


@pytest.mark.asyncio
async def test_stale_resume_cannot_requeue_completed_run(tmp_path, monkeypatch):
    a, b, run_id = _isolate(tmp_path, monkeypatch)
    entered, release = _pause_and_gate_first_read(a, run_id, monkeypatch)
    stale, owner = BenchmarkRunner(a), BenchmarkRunner(b)
    task = None
    try:
        task = asyncio.create_task(
            asyncio.to_thread(lambda: asyncio.run(stale.resume(run_id))))
        await _wait_thread_event(entered)
        await owner.resume(run_id)
        await owner._execute(run_id)
        assert b.run(run_id)["status"] == "completed"
        release.set()
        try:
            await asyncio.wait_for(task, 5)
        except ValueError:
            pass
        assert b.run(run_id)["status"] == "completed"
        assert len(b.results(run_id)) == 1
        kinds = [event["kind"] for event in b.events(run_id)]
        assert kinds.count("resumed") == 1
        assert kinds.count("completed") == 1
        assert stale.queue.empty(), "A stale resume must not create an executable job"
    finally:
        release.set()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        a.close()
        b.close()


_FINALIZE_CHILD = r"""
import asyncio
import sys
import time
from pathlib import Path
from backend.core import runner as mod
from backend.core.resource_lock import resource_lease
from backend.core.runner import BenchmarkRunner
from backend.storage.db import Store

db, lease, marker, released, run_id = map(Path, sys.argv[1:6])
mod.sandbox_image_id = lambda: None
mod.resource_lease = lambda **kw: resource_lease(lease, **kw)
base_summarize = mod.summarize
def blocked_summary(*args, **kwargs):
    marker.write_text("final-sample-complete", encoding="utf-8")
    for _ in range(300):
        if released.exists():
            break
        time.sleep(.02)
    else:
        raise RuntimeError("Test-only finalization gate timed out")
    return base_summarize(*args, **kwargs)
mod.summarize = blocked_summary
store = Store(db)
async def go():
    try:
        await BenchmarkRunner(store)._execute(str(run_id))
        print(store.run(str(run_id))["status"], flush=True)
    finally:
        store.close()
asyncio.run(go())
"""


@pytest.mark.asyncio
async def test_crossprocess_cancel_before_terminal_commit_wins(tmp_path, monkeypatch):
    a, b, run_id = _isolate(tmp_path, monkeypatch)
    repo = Path(__file__).resolve().parents[1]
    marker = tmp_path / "before-finalize.flag"
    released = tmp_path / "release-finalize.flag"
    child = None
    try:
        child = await asyncio.create_subprocess_exec(
            sys.executable, "-B", "-c", _FINALIZE_CHILD,
            str(a.path), str(tmp_path / "private-inference.lock"),
            str(marker), str(released), run_id,
            cwd=str(repo), stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        # A fresh child verifies the full v5 catalog before reaching the gate.
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if marker.exists():
                break
            if child.returncode is not None:
                break
            await asyncio.sleep(.02)
        assert marker.exists(), "The real OS subprocess did not reach finalization"
        assert a.run(run_id)["status"] == "running"
        assert len(a.results(run_id)) == 1
        BenchmarkRunner(b).cancel(run_id)
        assert b.control_request(run_id) == "cancel"
        released.write_text("release")
        out, err = await asyncio.wait_for(child.communicate(), timeout=8)
        assert child.returncode == 0, err.decode(errors="replace")
        assert a.run(run_id)["status"] == "cancelled", (out, a.run(run_id))
        kinds = [item["kind"] for item in a.events(run_id)]
        assert "completed" not in kinds and kinds.count("cancelled") == 1
    finally:
        released.write_text("release")
        if child is not None and child.returncode is None:
            child.kill()
            await child.wait()
        a.close()
        b.close()


@pytest.mark.asyncio
async def test_cancel_queued_during_claim_produces_no_started_or_duplicate_terminal_event(
        tmp_path, monkeypatch):
    """The queued->running claim must be one DB CAS, not a stale check/write."""
    a, b, run_id = _isolate(tmp_path, monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    original_completed = a.completed_keys
    task = None

    def gate_before_claim(rid):
        result = original_completed(rid)
        if rid == run_id and not entered.is_set():
            entered.set()
            assert release.wait(8)
        return result

    monkeypatch.setattr(a, "completed_keys", gate_before_claim)
    try:
        task = asyncio.create_task(
            asyncio.to_thread(lambda: asyncio.run(BenchmarkRunner(a)._execute(run_id))))
        await _wait_thread_event(entered)
        assert b.run(run_id)["status"] == "queued"
        BenchmarkRunner(b).cancel(run_id)
        assert b.run(run_id)["status"] == "cancelled"
        release.set()
        await asyncio.wait_for(task, 6)
        kinds = [item["kind"] for item in b.events(run_id)]
        assert b.run(run_id)["status"] == "cancelled"
        assert kinds.count("cancelled") == 1
        assert "started" not in kinds
        assert b.results(run_id) == []
    finally:
        release.set()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        a.close()
        b.close()


@pytest.mark.asyncio
async def test_unowned_contender_prelease_exception_cannot_fail_completed_run(
        tmp_path, monkeypatch):
    """A failed contender is not authorized to change its peer's terminal state."""
    a, b, run_id = _isolate(tmp_path, monkeypatch)
    owner, contender = BenchmarkRunner(a), BenchmarkRunner(b)
    entered = asyncio.Event()
    released = asyncio.Event()

    async def broken_prelease(_run_id):
        entered.set()
        await released.wait()
        raise OSError("private OS lease temporarily unavailable")

    monkeypatch.setattr(contender, "_execute", broken_prelease)
    try:
        await contender.start()
        await asyncio.wait_for(entered.wait(), timeout=4)
        await owner._execute(run_id)
        assert a.run(run_id)["status"] == "completed"
        assert len(a.results(run_id)) == 1
        released.set()
        await asyncio.wait_for(contender.queue.join(), timeout=4)
        assert a.run(run_id)["status"] == "completed"
        assert "failed" not in [item["kind"] for item in a.events(run_id)]
    finally:
        released.set()
        await contender.stop()
        a.close()
        b.close()
