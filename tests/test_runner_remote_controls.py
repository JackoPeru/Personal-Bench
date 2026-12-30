"""Cross-process control and pre-lease race tests; CPU fake provider only.

All SQLite DBs and inference leases are private pytest tmp_path fixtures.
Never contact a real model, Docker, GPU, or production service.
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import pytest

from backend.core import runner as runner_module
from backend.core.resource_lock import resource_lease
from backend.core.runner import BenchmarkRunner, build_manifest
from backend.providers.openai import Completion
from backend.storage.db import Store


CHILD = r"""
import asyncio
import sys
import time
from pathlib import Path

from backend.core import runner as module
from backend.core.catalog import reference_answer, test_by_id
from backend.core.resource_lock import resource_lease
from backend.core.runner import BenchmarkRunner
from backend.providers.openai import Completion
from backend.storage.db import Store

db, lease, entered, release, run_id, mode = sys.argv[1:]
module.resource_lease = lambda **kwargs: resource_lease(lease, **kwargs)
module.sandbox_image_id = lambda: None
store = Store(db)

if mode == "stale-prelease":
    original_run = store.run
    observed = False
    def gate_after_queued_snapshot(run_id):
        global observed
        snapshot = original_run(run_id)
        if not observed:
            observed = True
            entered_path = Path(entered)
            entered_path.write_text("snapshot")
            for _ in range(240):
                if Path(release).exists():
                    break
                time.sleep(.025)
            else:
                raise RuntimeError("audit gate was not released")
        return snapshot
    store.run = gate_after_queued_snapshot
else:
    class FakeSlowProvider:
        async def complete(self, **kwargs):
            Path(entered).write_text("request-entered")
            for _ in range(240):
                if Path(release).exists():
                    break
                await asyncio.sleep(.025)
            else:
                raise RuntimeError("fake provider release timeout")
            text = reference_answer(test_by_id("R01", 101))
            return Completion(content=text, duration=.1, ttft=.02,
                              usage={"prompt_tokens":12, "completion_tokens":12},
                              finish_reason="stop", streamed=True)
    module.make_provider = lambda model: FakeSlowProvider()

async def run():
    try:
        await BenchmarkRunner(store)._execute(run_id)
        print("STATUS=" + store.run(run_id)["status"], flush=True)
        print("ROWS=" + str(len(store.results(run_id))), flush=True)
    finally:
        store.close()
asyncio.run(run())
"""


def _isolate(monkeypatch, lease):
    monkeypatch.setattr(runner_module, "resource_lease",
                        lambda **kwargs: resource_lease(lease, **kwargs))
    monkeypatch.setattr(runner_module, "sandbox_image_id", lambda: None)


async def _until(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(.02)
    raise AssertionError("Timed out waiting for isolated child process")


def _model():
    return {"name": "synthetic-only", "base_url": "mock://local",
            "context_window": 1000000}


async def _launch_child(tmp_path, run_id, mode="slow"):
    entered, release = tmp_path / "entered.flag", tmp_path / "release.flag"
    repo = Path(__file__).resolve().parents[1]
    child = await asyncio.create_subprocess_exec(
        sys.executable, "-B", "-c", CHILD,
        str(tmp_path / "data" / "store.sqlite3"),
        str(tmp_path / "private-inference.lock"),
        str(entered), str(release), run_id, mode,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        cwd=str(repo),
    )
    try:
        # Include the cold catalog generation in the child's startup allowance.
        await _until(lambda: entered.exists() or child.returncode is not None, timeout=30)
        assert child.returncode is None, await child.stderr.read()
        return child, release
    except BaseException:
        release.write_text("release")
        if child.returncode is None:
            child.kill()
            await child.wait()
        raise


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["cancel", "pause", "pause-then-cancel"])
async def test_other_process_controls_inflight_fake_provider(tmp_path, monkeypatch, action):
    (tmp_path / "data").mkdir()
    lease = tmp_path / "private-inference.lock"
    _isolate(monkeypatch, lease)
    db = tmp_path / "data" / "store.sqlite3"
    owner_store, remote_store = Store(db), Store(db)
    remote = BenchmarkRunner(remote_store)
    child, release = None, tmp_path / "release.flag"
    try:
        model = owner_store.put_model(_model())
        manifest = build_manifest(model, seed=101, suite="reasoning",
                                  test_ids=["R01", "R02"])
        run_id = owner_store.create_run(model["id"], manifest)["id"]
        child, release = await _launch_child(tmp_path, run_id)
        assert owner_store.run(run_id)["status"] == "running"

        if action == "cancel":
            remote.cancel(run_id)
        elif action == "pause":
            remote.pause(run_id)
            await asyncio.sleep(.12)
            release.write_text("release")
        else:
            remote.pause(run_id)
            remote.cancel(run_id)
            assert remote_store.control_request(run_id) == "cancel"

        stdout, stderr = await asyncio.wait_for(child.communicate(), timeout=6)
        assert child.returncode == 0, stderr.decode(errors="replace")
        status = owner_store.run(run_id)["status"]
        if action == "pause":
            assert status == "paused", stdout
            assert len(owner_store.results(run_id)) == 1
            assert remote_store.control_request(run_id) == "pause"
        else:
            assert status == "cancelled", stdout
            assert owner_store.results(run_id) == []
            assert remote_store.control_request(run_id) == "cancel"

        # Owner has released the lease before a new process resumes work.
        async with resource_lease(lease):
            pass
        await remote.start()
        await remote.resume(run_id)
        assert remote_store.control_request(run_id) is None
        await asyncio.wait_for(remote.queue.join(), timeout=6)
        assert remote_store.run(run_id)["status"] == "completed"
        assert len(remote_store.results(run_id)) == 2
    finally:
        release.write_text("release")
        if child is not None and child.returncode is None:
            child.kill()
            await child.wait()
        await remote.stop()
        owner_store.close()
        remote_store.close()


@pytest.mark.asyncio
async def test_stale_prelease_validation_cannot_overwrite_completed_run(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    _isolate(monkeypatch, tmp_path / "private-inference.lock")
    db = tmp_path / "data" / "store.sqlite3"
    store = Store(db)
    child, release = None, tmp_path / "release.flag"
    try:
        model = store.put_model(_model())
        manifest = build_manifest(model, seed=101, suite="reasoning", test_ids=["R01"])
        run_id = store.create_run(model["id"], manifest)["id"]
        child, release = await _launch_child(tmp_path, run_id, "stale-prelease")
        assert store.run(run_id)["status"] == "queued"
        await BenchmarkRunner(store)._execute(run_id)
        assert store.run(run_id)["status"] == "completed"
        assert len(store.results(run_id)) == 1
        store.put_model({**model, "name": "mutated after owner completed"})
        release.write_text("release")
        stdout, stderr = await asyncio.wait_for(child.communicate(), timeout=6)
        assert child.returncode == 0, stderr.decode(errors="replace")
        assert store.run(run_id)["status"] == "completed", stdout
        assert not [event for event in store.events(run_id) if event["kind"] == "failed"]
    finally:
        release.write_text("release")
        if child is not None and child.returncode is None:
            child.kill()
            await child.wait()
        store.close()


@pytest.mark.asyncio
async def test_cancelled_contender_cannot_interrupt_live_owner(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    _isolate(monkeypatch, tmp_path / "private-inference.lock")
    db = tmp_path / "data" / "store.sqlite3"
    first_store, second_store = Store(db), Store(db)
    entered, release = asyncio.Event(), asyncio.Event()

    class FakeSlowProvider:
        async def complete(self, **kwargs):
            entered.set()
            await release.wait()
            from backend.core.catalog import reference_answer, test_by_id
            return Completion(content=reference_answer(test_by_id("R01", 101)),
                              duration=.1, ttft=.02, streamed=True, finish_reason="stop")

    monkeypatch.setattr(runner_module, "make_provider", lambda config: FakeSlowProvider())
    owner = contender = None
    try:
        model = first_store.put_model(_model())
        manifest = build_manifest(model, seed=101, suite="reasoning", test_ids=["R01"])
        run_id = first_store.create_run(model["id"], manifest)["id"]
        owner = asyncio.create_task(BenchmarkRunner(first_store)._execute(run_id))
        await asyncio.wait_for(entered.wait(), 5)
        contender = asyncio.create_task(BenchmarkRunner(second_store)._execute(run_id))
        await asyncio.sleep(.08)
        contender.cancel()
        with pytest.raises(asyncio.CancelledError):
            await contender
        assert first_store.run(run_id)["status"] == "running"
        release.set()
        await asyncio.wait_for(owner, timeout=6)
        assert first_store.run(run_id)["status"] == "completed"
    finally:
        release.set()
        if owner is not None:
            await asyncio.gather(owner, return_exceptions=True)
        first_store.close()
        second_store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["cancel", "pause"])
async def test_terminal_status_is_published_only_after_local_executor_cleanup(
        tmp_path, monkeypatch, action):
    """Status polling must imply released lease, local gate, and _active slot."""
    (tmp_path / "data").mkdir()
    lease = tmp_path / "private-inference.lock"
    _isolate(monkeypatch, lease)
    db = Store(tmp_path / "data" / "store.sqlite3")
    first_request = asyncio.Event()
    release = asyncio.Event()
    requests = 0

    class GatedProvider:
        async def complete(self, **kwargs):
            nonlocal requests
            from backend.core.catalog import reference_answer, generate_catalog
            requests += 1
            if requests == 1:
                first_request.set()
                await release.wait()
            answers = {
                item["prompt"]: reference_answer(item)
                for item in generate_catalog(101)
                if item["category"] == "reasoning"
            }
            return Completion(content=answers[kwargs["prompt"]], streamed=True,
                              finish_reason="stop", duration=.002, ttft=.001)

    monkeypatch.setattr(runner_module, "make_provider", lambda model: GatedProvider())
    runner = BenchmarkRunner(db)
    try:
        model = db.put_model(_model())
        await runner.start()
        run = await runner.submit(
            model["id"], seed=101, suite="reasoning", test_ids=["R01", "R02"])
        run_id = run["id"]
        await asyncio.wait_for(first_request.wait(), timeout=4)
        if action == "pause":
            runner.pause(run_id)
            release.set()
            await _until(lambda: db.run(run_id)["status"] == "paused")
            assert len(db.results(run_id)) == 1
        else:
            runner.cancel(run_id)
            await _until(lambda: db.run(run_id)["status"] == "cancelled")
            assert db.results(run_id) == []

        assert not runner.resource_lock.locked()
        assert run_id not in runner._active
        async with resource_lease(lease):
            pass
        await runner.resume(run_id)  # no sleep/retry: terminal status is a release barrier
        await asyncio.wait_for(runner.queue.join(), timeout=6)
        assert db.run(run_id)["status"] == "completed"
        assert len(db.results(run_id)) == 2
    finally:
        release.set()
        await runner.stop()
        db.close()
