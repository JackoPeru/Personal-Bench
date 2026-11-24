"""Startup recovery cannot run between lease release and terminal publication.

These tests use a CPU-only mock, private SQLite file, and private OS file lock.
They must not access production NOEMA data, Docker, ports, or inference GPUs.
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


_NEW_PROCESS = r"""
import asyncio
import sys
from pathlib import Path
from backend.core import runner as runner_module
from backend.core.resource_lock import resource_lease
from backend.core.runner import BenchmarkRunner
from backend.storage.db import Store

db_path, lock_path, release_path, run_id = sys.argv[1:]
runner_module.resource_lease = lambda **kwargs: resource_lease(lock_path, **kwargs)
runner_module.sandbox_image_id = lambda: None

async def main():
    store = Store(db_path)
    runner = BenchmarkRunner(store)
    try:
        await runner.start()
        print("STARTED", flush=True)
        for _ in range(200):
            if Path(release_path).exists():
                break
            await asyncio.sleep(.02)
        else:
            raise RuntimeError("Private recovery test did not release child")
        await asyncio.wait_for(runner._recovery, timeout=5)
        print("RECOVERED_STATUS=" + store.run(run_id)["status"], flush=True)
    finally:
        await runner.stop()
        store.close()

asyncio.run(main())
"""


@pytest.mark.asyncio
async def test_real_second_process_cannot_interrupt_owner_while_finishing(
        tmp_path, monkeypatch,
):
    """Owner's finish_run commit must precede other startup's mark_interrupted."""
    private_db = tmp_path / "data" / "isolated.sqlite3"
    private_lease = tmp_path / "private-inference.lock"
    permit_new_process = tmp_path / "permit-recovery-to-report"
    monkeypatch.setattr(
        runner_module, "resource_lease",
        lambda **kwargs: resource_lease(private_lease, **kwargs),
    )
    monkeypatch.setattr(runner_module, "sandbox_image_id", lambda: None)
    owner_store, other_store = Store(private_db), Store(private_db)
    finish_entered = threading.Event()
    release_finish = threading.Event()
    owner_task = child = None
    try:
        model = owner_store.put_model({
            "name": "synthetic CPU-only", "base_url": "mock://local",
            "context_window": 1000000,
        })
        manifest = build_manifest(
            model, seed=101, suite="reasoning", test_ids=["R01"],
        )
        run_id = owner_store.create_run(model["id"], manifest)["id"]
        original_finish = owner_store.finish_run

        def gate_before_terminal_commit(rid, status, payload):
            if rid == run_id:
                finish_entered.set()
                assert release_finish.wait(timeout=9), "Private terminal gate timed out"
            return original_finish(rid, status, payload)

        monkeypatch.setattr(owner_store, "finish_run", gate_before_terminal_commit)
        owner_task = asyncio.create_task(asyncio.to_thread(
            lambda: asyncio.run(BenchmarkRunner(owner_store)._execute(run_id)),
        ))
        assert await asyncio.wait_for(
            asyncio.to_thread(finish_entered.wait, 5), timeout=6,
        ), "Owner did not reach finalization"
        assert other_store.run(run_id)["status"] == "running"
        assert len(other_store.results(run_id)) == 1

        child = await asyncio.create_subprocess_exec(
            sys.executable, "-B", "-c", _NEW_PROCESS,
            str(private_db), str(private_lease), str(permit_new_process), run_id,
            cwd=str(Path(__file__).resolve().parents[1]),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        assert (await asyncio.wait_for(child.stdout.readline(), 5)).strip() == b"STARTED"
        await asyncio.sleep(.15)
        # The second process's startup recovery must remain behind our lease.
        assert other_store.run(run_id)["status"] == "running"
        release_finish.set()
        await asyncio.wait_for(owner_task, timeout=6)
        permit_new_process.write_text("continue", encoding="utf-8")
        stdout, stderr = await asyncio.wait_for(child.communicate(), timeout=7)
        assert child.returncode == 0, stderr.decode(errors="replace")
        assert b"RECOVERED_STATUS=completed" in stdout, stdout
        assert other_store.run(run_id)["status"] == "completed"
        assert len(other_store.results(run_id)) == 1
        kinds = [event["kind"] for event in other_store.events(run_id)]
        assert kinds.count("test_result") == 1
        assert kinds.count("completed") == 1
        assert "interrupted" not in kinds
    finally:
        release_finish.set()
        permit_new_process.write_text("continue", encoding="utf-8")
        if child is not None and child.returncode is None:
            child.kill()
            await child.wait()
        if owner_task is not None:
            await asyncio.gather(owner_task, return_exceptions=True)
        owner_store.close()
        other_store.close()


@pytest.mark.asyncio
async def test_terminal_state_does_not_expose_local_gate_or_owner_slot(
        tmp_path, monkeypatch,
):
    """Local cleanup remains visible before committed status, including pause."""
    private_db = tmp_path / "data" / "isolated.sqlite3"
    private_lease = tmp_path / "private-inference.lock"
    monkeypatch.setattr(
        runner_module, "resource_lease",
        lambda **kwargs: resource_lease(private_lease, **kwargs),
    )
    monkeypatch.setattr(runner_module, "sandbox_image_id", lambda: None)
    store = Store(private_db)
    runner = BenchmarkRunner(store)
    try:
        model = store.put_model({
            "name": "synthetic CPU-only", "base_url": "mock://local",
            "context_window": 1000000,
        })
        run = await runner.execute_direct(
            model["id"], seed=101, suite="reasoning", test_ids=["R01"],
        )
        assert run["status"] == "completed"
        assert run["id"] not in runner._active
        assert not runner.resource_lock.locked()
        async with resource_lease(private_lease):
            assert store.run(run["id"])["status"] == "completed"
    finally:
        await runner.stop()
        store.close()


@pytest.mark.asyncio
async def test_remote_cancel_before_result_transaction_discards_attempt(
        tmp_path, monkeypatch,
):
    """Durable cancel must win over a result write delayed after a checkpoint."""
    private_db = tmp_path / "data" / "isolated.sqlite3"
    private_lease = tmp_path / "private-inference.lock"
    monkeypatch.setattr(
        runner_module, "resource_lease",
        lambda **kwargs: resource_lease(private_lease, **kwargs),
    )
    monkeypatch.setattr(runner_module, "sandbox_image_id", lambda: None)
    owner_store, remote_store = Store(private_db), Store(private_db)
    reached_write = threading.Event()
    release_write = threading.Event()
    owner_task = None
    try:
        model = owner_store.put_model({
            "name": "synthetic CPU-only", "base_url": "mock://local",
            "context_window": 1000000,
        })
        run_id = owner_store.create_run(
            model["id"],
            build_manifest(model, seed=101, suite="reasoning", test_ids=["R01"]),
        )["id"]
        original_record = owner_store.record_result_and_event

        def delayed_result_transaction(item, progress):
            reached_write.set()
            assert release_write.wait(timeout=8), "Private result gate timed out"
            return original_record(item, progress)

        monkeypatch.setattr(
            owner_store, "record_result_and_event", delayed_result_transaction,
        )
        owner_task = asyncio.create_task(asyncio.to_thread(
            lambda: asyncio.run(BenchmarkRunner(owner_store)._execute(run_id)),
        ))
        assert await asyncio.wait_for(
            asyncio.to_thread(reached_write.wait, 5), timeout=6,
        ), "Owner did not reach the result transaction"
        assert owner_store.run(run_id)["status"] == "running"
        assert remote_store.results(run_id) == []

        remote_result = BenchmarkRunner(remote_store).cancel(run_id)
        assert remote_result["status"] == "running"
        assert remote_store.control_request(run_id) == "cancel"
        release_write.set()
        await asyncio.wait_for(owner_task, timeout=7)
        assert remote_store.run(run_id)["status"] == "cancelled"
        assert remote_store.results(run_id) == []
        kinds = [e["kind"] for e in remote_store.events(run_id)]
        assert kinds.count("started") == 1
        assert kinds.count("cancelled") == 1
        assert "test_result" not in kinds
    finally:
        release_write.set()
        if owner_task is not None:
            await asyncio.gather(owner_task, return_exceptions=True)
        owner_store.close()
        remote_store.close()
