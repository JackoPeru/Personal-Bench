"""Isolated concurrent Store/runner regression tests; no live inference or Docker."""

from __future__ import annotations

import asyncio
import sys
import time

import pytest

from backend.core import runner as runner_module
from backend.core.catalog import generate_catalog, reference_answer
from backend.core.resource_lock import resource_lease
from backend.core.runner import BenchmarkRunner, build_manifest
from backend.providers.openai import Completion
from backend.storage.db import Store


def _fake_model() -> dict:
    return {"name": "synthetic CPU-only provider", "base_url": "http://127.0.0.1:1/v1",
            "provider_model": "offline", "context_window": 1000000}


def _isolate_lease(monkeypatch, tmp_path):
    path = tmp_path / "shared-inference.lock"
    monkeypatch.setattr(runner_module, "resource_lease",
                        lambda **kwargs: resource_lease(path, **kwargs))
    # Even an image-inspect-only invocation would contact Docker. These tests
    # exercise the runner with an entirely synthetic CPU provider.
    monkeypatch.setattr(runner_module, "sandbox_image_id", lambda: None)
    return path


class CountingProvider:
    def __init__(self, seed=101):
        self.answers = {case["prompt"]: reference_answer(case)
                        for case in generate_catalog(seed) if case["category"] == "reasoning"}
        self.count = 0
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.block_first = True

    async def complete(self, **kwargs) -> Completion:
        self.count += 1
        self.entered.set()
        if self.block_first and self.count == 1:
            await self.release.wait()
        text = self.answers[kwargs["prompt"]]
        return Completion(content=text, usage={"prompt_tokens": 10, "completion_tokens": 10},
                          duration=0.002, ttft=0.001, streamed=True, finish_reason="stop")


async def _eventually(predicate, *, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(.01)
    raise AssertionError("Condition did not become true before deadline")


@pytest.mark.asyncio
async def test_second_start_does_not_interrupt_live_runner(tmp_path, monkeypatch):
    _isolate_lease(monkeypatch, tmp_path)
    provider = CountingProvider()
    monkeypatch.setattr(runner_module, "make_provider", lambda _: provider)
    path = tmp_path / "shared.sqlite3"
    owner_store, newcomer_store = Store(path), Store(path)
    first, newcomer = BenchmarkRunner(owner_store), BenchmarkRunner(newcomer_store)
    try:
        run_task = asyncio.create_task(first.execute_direct(
            owner_store.put_model(_fake_model())["id"], seed=101,
            suite="reasoning", test_ids=["R01", "R02"]))
        await asyncio.wait_for(provider.entered.wait(), timeout=3)
        run_id = owner_store.runs()[0]["id"]
        assert owner_store.run(run_id)["status"] == "running"

        began = time.monotonic()
        await asyncio.wait_for(newcomer.start(), timeout=.4)
        assert time.monotonic() - began < .4, "Startup should not block behind live inference"
        await asyncio.sleep(.08)
        assert newcomer_store.run(run_id)["status"] == "running", (
            "A second startup must never mark a live leased run interrupted")
        assert not [event for event in newcomer_store.events(run_id)
                    if event["kind"] == "interrupted"]

        provider.release.set()
        finished = await asyncio.wait_for(run_task, 4)
        await _eventually(lambda: newcomer_store.run(run_id)["status"] == "completed")
        assert finished["status"] == "completed"
        assert provider.count == 2
        assert len(newcomer_store.results(run_id)) == 2
    finally:
        provider.release.set()
        await newcomer.stop()
        owner_store.close()
        newcomer_store.close()


@pytest.mark.asyncio
async def test_two_runners_same_queued_run_do_not_replay_done_snapshot(tmp_path, monkeypatch):
    _isolate_lease(monkeypatch, tmp_path)
    provider = CountingProvider()
    monkeypatch.setattr(runner_module, "make_provider", lambda _: provider)
    path = tmp_path / "shared.sqlite3"
    store_a, store_b = Store(path), Store(path)
    runner_a, runner_b = BenchmarkRunner(store_a), BenchmarkRunner(store_b)
    try:
        model_id = store_a.put_model(_fake_model())["id"]
        manifest = build_manifest(store_a.model(model_id), seed=101, suite="reasoning",
                                  test_ids=["R01", "R02"], repeats=2)
        run_id = store_a.create_run(model_id, manifest)["id"]
        first = asyncio.create_task(runner_a._execute(run_id))
        await asyncio.wait_for(provider.entered.wait(), 3)
        second = asyncio.create_task(runner_b._execute(run_id))
        await asyncio.sleep(.08)
        assert provider.count == 1

        provider.release.set()
        await asyncio.wait_for(asyncio.gather(first, second), 5)
        assert store_a.run(run_id)["status"] == "completed"
        assert provider.count == 4, "Duplicate HTTP calls are not prevented by INSERT OR IGNORE"
        assert len(store_a.results(run_id)) == 4
        assert len([event for event in store_a.events(run_id) if event["kind"] == "test_result"]) == 4
    finally:
        provider.release.set()
        store_a.close()
        store_b.close()


@pytest.mark.asyncio
async def test_orphan_interrupted_and_partial_run_resumes_only_missing_keys(tmp_path, monkeypatch):
    _isolate_lease(monkeypatch, tmp_path)
    provider = CountingProvider()
    provider.block_first = False
    monkeypatch.setattr(runner_module, "make_provider", lambda _: provider)
    path = tmp_path / "orphan.sqlite3"
    store_a, store_b = Store(path), Store(path)
    runner = BenchmarkRunner(store_b)
    try:
        model_id = store_a.put_model(_fake_model())["id"]
        manifest = build_manifest(store_a.model(model_id), seed=101, suite="reasoning",
                                  test_ids=["R01", "R02"], repeats=1)
        run_id = store_a.create_run(model_id, manifest)["id"]
        store_a.put_result({"run_id": run_id, "test_id": "R01", "repetition": 0,
                            "score": 1.0, "status": "graded", "response": "persisted",
                            "details": {}, "metrics": {}})
        store_a.set_run_status(run_id, "running")  # orphan from a crashed owner
        await runner.start()
        await _eventually(lambda: store_b.run(run_id)["status"] == "interrupted")
        assert provider.count == 0
        await runner.resume(run_id)
        await _eventually(lambda: store_b.run(run_id)["status"] == "completed")
        assert provider.count == 1
        assert {(row["test_id"], row["repetition"]) for row in store_b.results(run_id)} == {
            ("R01", 0), ("R02", 0)}
    finally:
        await runner.stop()
        store_a.close()
        store_b.close()


@pytest.mark.asyncio
async def test_cancel_queued_while_other_runner_owns_lease(tmp_path, monkeypatch):
    _isolate_lease(monkeypatch, tmp_path)
    provider = CountingProvider()
    monkeypatch.setattr(runner_module, "make_provider", lambda _: provider)
    path = tmp_path / "cancel.sqlite3"
    store_a, store_b = Store(path), Store(path)
    runner_a, runner_b = BenchmarkRunner(store_a), BenchmarkRunner(store_b)
    try:
        owner = asyncio.create_task(runner_a.execute_direct(
            store_a.put_model(_fake_model())["id"], seed=101,
            suite="reasoning", test_ids=["R01"]))
        await asyncio.wait_for(provider.entered.wait(), 3)
        model_id = store_a.models()[0]["id"]
        await runner_b.start()
        queued = await runner_b.submit(model_id, seed=101, suite="reasoning",
                                       test_ids=["R02"])
        runner_b.cancel(queued["id"])
        provider.release.set()
        await asyncio.wait_for(owner, 5)
        await asyncio.wait_for(runner_b.queue.join(), 5)
        assert store_b.run(queued["id"])["status"] == "cancelled"
        assert store_b.results(queued["id"]) == []
        assert provider.count == 1
    finally:
        provider.release.set()
        await runner_b.stop()
        store_a.close()
        store_b.close()


@pytest.mark.asyncio
async def test_separate_os_process_startup_never_interrupts_live_owner(tmp_path, monkeypatch):
    """Use a real subprocess in addition to independent SQLite connections."""
    lease_path = _isolate_lease(monkeypatch, tmp_path)
    provider = CountingProvider()
    monkeypatch.setattr(runner_module, "make_provider", lambda _: provider)
    path = tmp_path / "process-shared.sqlite3"
    store = Store(path)
    owner = BenchmarkRunner(store)
    run_task = child = None
    source_root = __file__.replace("\\", "/").rsplit("/tests/", 1)[0]
    script = (
        "import asyncio,sys\n"
        "from backend.core import runner as module\n"
        "from backend.core.resource_lock import resource_lease\n"
        "from backend.core.runner import BenchmarkRunner\n"
        "from backend.storage.db import Store\n"
        "module.resource_lease=lambda **kwargs:resource_lease(sys.argv[2],**kwargs)\n"
        "async def main():\n"
        "  store=Store(sys.argv[1]); runner=BenchmarkRunner(store)\n"
        "  try:\n"
        "    await runner.start()\n"
        "    await asyncio.sleep(.12)\n"
        "    print(store.runs()[0]['status'],flush=True)\n"
        "  finally:\n"
        "    await runner.stop(); store.close()\n"
        "asyncio.run(main())\n"
    )
    try:
        model_id = store.put_model(_fake_model())["id"]
        run_task = asyncio.create_task(owner.execute_direct(
            model_id, seed=101, suite="reasoning", test_ids=["R01"]))
        await asyncio.wait_for(provider.entered.wait(), 3)
        run_id = store.runs()[0]["id"]
        assert store.run(run_id)["status"] == "running"
        child = await asyncio.create_subprocess_exec(
            sys.executable, "-B", "-c", script, str(path), str(lease_path),
            cwd=source_root, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        stdout, stderr = await asyncio.wait_for(child.communicate(), timeout=6)
        assert child.returncode == 0, stderr.decode(errors="replace")
        assert stdout.strip() == b"running"
        assert store.run(run_id)["status"] == "running"
        provider.release.set()
        result = await asyncio.wait_for(run_task, 5)
        assert result["status"] == "completed"
        assert provider.count == 1
    finally:
        provider.release.set()
        if child is not None and child.returncode is None:
            child.kill()
            await child.wait()
        if run_task is not None:
            await asyncio.gather(run_task, return_exceptions=True)
        store.close()
