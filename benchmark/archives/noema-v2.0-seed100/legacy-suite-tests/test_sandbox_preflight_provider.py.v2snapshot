"""Regression: unavailable Docker must not consume P/D provider tokens.

These tests create only private SQLite/lease files under pytest tmp_path.
Docker discovery and subprocess invocation are stubbed; no daemon, CLI,
network provider, GPU or model-authored source is ever executed.
"""

from __future__ import annotations

import asyncio
import subprocess
import time

import pytest

from backend.core import runner as runner_module
from backend.core.catalog import generate_catalog
from backend.core.resource_lock import resource_lease
from backend.core.runner import BenchmarkRunner
from backend.providers.openai import Completion, ProviderError
from backend.storage.db import Store
from sandbox import runner as sandbox_module


class CountingProvider:
    """An in-memory provider with observable billing/retry opportunities."""

    def __init__(self, *, reply: str = "", mode: str = "success") -> None:
        self.reply = reply
        self.mode = mode
        self.calls: list[dict] = []

    async def complete(self, **kwargs) -> Completion:
        self.calls.append(dict(kwargs))
        await asyncio.sleep(0)
        if self.mode == "retry_503" and len(self.calls) == 1:
            raise ProviderError("simulated provider HTTP 503", status_code=503)
        if self.mode == "always_503":
            raise ProviderError("simulated provider HTTP 503", status_code=503)
        return Completion(
            content=self.reply,
            duration=0.125,
            ttft=0.025,
            usage={"prompt_tokens": 37, "completion_tokens": 4},
            token_source="provider",
            streamed=True,
            finish_reason="stop",
        )


@pytest.fixture
def isolated_sandbox(tmp_path, monkeypatch):
    monkeypatch.setenv("NOEMA_HOME", str(tmp_path))
    monkeypatch.setattr(
        runner_module,
        "resource_lease",
        lambda **kwargs: resource_lease(tmp_path / "inference.lock", **kwargs),
    )

    ready_calls: list[str] = []
    subprocess_calls: list[object] = []

    def not_ready(docker: str) -> bool:
        ready_calls.append(docker)
        return False

    def fake_subprocess(*args, **kwargs):
        # Never launch Docker or any other command in these tests.
        subprocess_calls.append((args, kwargs))
        return subprocess.CompletedProcess(
            args[0] if args else (), returncode=1, stdout=b"", stderr=b""
        )

    # runner_module.shutil and sandbox_module.shutil both refer to stdlib
    # shutil. An unavailable Docker executable is the safe default.
    monkeypatch.setattr(runner_module.shutil, "which", lambda name: None)
    monkeypatch.setattr(sandbox_module, "_docker_ready", not_ready)
    monkeypatch.setattr(runner_module.subprocess, "run", fake_subprocess)

    store = Store(tmp_path / "data" / "noema.sqlite3")
    try:
        yield {
            "store": store,
            "ready_calls": ready_calls,
            "subprocess_calls": subprocess_calls,
        }
    finally:
        store.close()


def _remote_model() -> dict:
    # Valid config for persistence, but make_provider is always replaced.
    # The address is never contacted.
    return {
        "name": "never-contact-paid-provider",
        "base_url": "http://127.0.0.1:9/v1",
        "provider_model": "unreachable-fixture",
        "engine": "isolated-fake",
        "context_window": 1_000_000,
    }


def _manifest() -> dict:
    return {"max_tokens": None, "timeout": None, "seed": 101, "temperature": 0.0}


@pytest.mark.asyncio
@pytest.mark.parametrize("test_id", ("P01", "D01"))
@pytest.mark.parametrize("docker_state", ("not_installed", "daemon_unavailable"))
@pytest.mark.parametrize("provider_mode", ("success", "retry_503", "always_503"))
async def test_pd_preflight_blocks_provider_before_completion_or_retry(
    isolated_sandbox, monkeypatch, test_id, docker_state, provider_mode,
):
    """RED before fix: _evaluate bills the provider, then discovers no Docker."""
    if docker_state == "daemon_unavailable":
        # A fake executable path, with a mocked unreachable daemon. No real
        # subprocess call can occur: subprocess.run is stubbed in the fixture.
        monkeypatch.setattr(
            runner_module.shutil, "which",
            lambda name: "C:\\fake\\docker.exe" if name == "docker" else None,
        )

    case = next(case for case in generate_catalog(101) if case["id"] == test_id)
    provider = CountingProvider(
        reply="def solve(data: str) -> str:\n    return '{}'\n",
        mode=provider_mode,
    )
    runner = BenchmarkRunner(isolated_sandbox["store"])
    before = time.perf_counter()
    sample = await runner._evaluate(
        case, _remote_model(), provider, _manifest(), asyncio.Event(), 0,
    )
    elapsed = time.perf_counter() - before

    assert sample.grade["status"] == "unsupported", (test_id, sample.grade)
    assert sample.grade["score"] is None
    assert sample.content == ""
    assert provider.calls == [], (
        f"{test_id}: Docker unavailable but provider was called "
        f"{len(provider.calls)} time(s); mode={provider_mode}"
    )
    assert elapsed < 0.45, "Docker preflight must precede any 503 retry backoff"
    assert sample.metrics.get("duration") is None
    assert sample.metrics.get("ttft") is None
    assert sample.metrics.get("completion_tokens") is None
    assert sample.metrics.get("token_source") != "provider"
    if docker_state == "not_installed":
        assert isolated_sandbox["subprocess_calls"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("test_ids", "repeats"),
    (
        (("P01", "D01"), 2),
        (None, 1),  # The entire 35-case P01..P20 + D01..D15 coding suite.
    ),
)
async def test_complete_pd_run_records_unscored_without_provider_latency(
    isolated_sandbox, monkeypatch, test_ids, repeats,
):
    """P/D repeats, including all 35 coding cases, cost zero provider calls."""
    provider = CountingProvider(
        reply="def solve(data: str) -> str:\n    return '{}'\n",
        mode="success",
    )
    monkeypatch.setattr(runner_module, "make_provider", lambda _model: provider)
    store = isolated_sandbox["store"]
    model = store.put_model(_remote_model())

    run = await BenchmarkRunner(store).execute_direct(
        model["id"],
        suite="coding",
        test_ids=list(test_ids) if test_ids is not None else None,
        seed=101,
        repeats=repeats,
    )
    rows = store.results(run["id"])
    selected = (
        list(test_ids) if test_ids is not None else
        [f"P{i:02d}" for i in range(1, 21)] +
        [f"D{i:02d}" for i in range(1, 16)]
    )

    assert run["status"] == "completed"
    assert len(rows) == len(selected) * repeats
    assert {(entry["test_id"], entry["repetition"]) for entry in rows} == {
        (test_id, repetition) for test_id in selected
        for repetition in range(repeats)
    }
    assert provider.calls == [], "No paid LLM requests when Docker is unavailable"
    for entry in rows:
        assert entry["status"] == "unsupported"
        assert entry["score"] is None
        assert entry["response"] == ""
        assert entry["duration"] is None
        assert entry["ttft"] is None
        assert entry["prompt_tokens"] is None
        assert entry["completion_tokens"] is None
        assert entry["token_source"] != "provider"
    assert isolated_sandbox["subprocess_calls"] == []


@pytest.mark.asyncio
async def test_non_pd_provider_retries_and_preserves_true_usage(
    isolated_sandbox,
):
    """The Docker gate must not alter ordinary non-coding retry behavior."""
    case = next(case for case in generate_catalog(101) if case["id"] == "R01")
    from benchmark.reasoning import reference

    provider = CountingProvider(reply=reference(case), mode="retry_503")
    runner = BenchmarkRunner(isolated_sandbox["store"])
    sample = await runner._evaluate(
        case, _remote_model(), provider, _manifest(), asyncio.Event(), 0,
    )

    assert len(provider.calls) == 2  # Existing 503 retry behavior is preserved.
    assert sample.grade["status"] == "graded"
    assert sample.grade["score"] == 1.0
    assert sample.metrics["prompt_tokens"] == 37
    assert sample.metrics["completion_tokens"] == 4
    assert sample.metrics["duration"] == 0.125
    assert sample.metrics["ttft"] == 0.025
    assert sample.metrics["token_source"] == "provider"
    assert isolated_sandbox["subprocess_calls"] == []
