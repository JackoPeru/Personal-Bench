"""Actual crash/restart acceptance: 300 durable results, zero duplicate keys.

All subprocesses use private NOEMA_HOME and NOEMA_INFERENCE_LOCK paths. The
provider is deterministic mock://local; no Docker, GPU or production data.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

import psutil


ROOT = Path(__file__).resolve().parents[1]
ACCEPTANCE = ROOT / ".validation" / "acceptance-recovery"


def _cmd(home: Path, *args: str, timeout: float = 120):
    environment = {**os.environ, "NOEMA_HOME": str(home),
                   "NOEMA_INFERENCE_LOCK": str(home / "private-inference.lock"),
                   "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, "-B", "-m", "backend.cli",
                           "--results-dir", str(home), "--json", *args],
                          cwd=ROOT, env=environment, capture_output=True,
                          text=True, encoding="utf-8", errors="replace",
                          timeout=timeout)


def _rows(home: Path):
    db = home / "data" / "noema.sqlite3"
    if not db.exists():
        return [], [], []
    with sqlite3.connect(db, timeout=2) as conn:
        conn.row_factory = sqlite3.Row
        try:
            runs = [dict(row) for row in conn.execute("SELECT id,status FROM runs")]
            results = [dict(row) for row in conn.execute(
                "SELECT run_id,test_id,repetition,status,score,response,details,metrics "
                "FROM results ORDER BY test_id,repetition"
            )]
            events = [dict(row) for row in conn.execute(
                "SELECT run_id,kind,payload FROM events WHERE kind='test_result'"
            )]
            return runs, results, events
        except sqlite3.OperationalError:
            return [], [], []


def _kill_tree(process: subprocess.Popen):
    try:
        root = psutil.Process(process.pid)
        children = root.children(recursive=True)
    except psutil.NoSuchProcess:
        children = []
    for child in reversed(children):
        try:
            child.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    try:
        process.kill()
    except OSError:
        pass
    process.communicate(timeout=15)
    for child in children:
        try:
            child.wait(timeout=2)
        except (psutil.NoSuchProcess, psutil.TimeoutExpired):
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass


def test_resume_after_actual_process_kill_exact_300(tmp_path):
    # The fixture root is guarded: do not place this SQLite under production.
    assert ACCEPTANCE.is_dir()
    assert tmp_path.resolve() != ROOT.resolve()
    test_home = tmp_path / "sigkill-private-home"
    test_home.mkdir()
    assert test_home.resolve().is_relative_to(tmp_path.resolve())
    model = _cmd(test_home, "models", "--add", "--id", "test-model",
                 "--name", "Crash-safe synthetic", "--base-url", "mock://local",
                 "--context-window", "262144")
    assert model.returncode == 0, model.stderr
    assert json.loads(model.stdout)["id"] == "test-model"

    child_code = """
import asyncio
from backend.providers.openai import MockProvider
original = MockProvider.complete
async def slow(self, *args, **kwargs):
    await asyncio.sleep(0.035)
    return await original(self, *args, **kwargs)
MockProvider.complete = slow
from backend.cli import main
import sys
raise SystemExit(main(sys.argv[1:]))
"""
    environment = {**os.environ, "NOEMA_HOME": str(test_home),
                   "NOEMA_INFERENCE_LOCK": str(test_home / "private-inference.lock"),
                   "PYTHONDONTWRITEBYTECODE": "1"}
    process = subprocess.Popen(
        [sys.executable, "-B", "-c", child_code,
         "--results-dir", str(test_home), "--json", "run",
         "--model", "test-model", "--repeats", "3", "--seed", "100"],
        cwd=ROOT, env=environment, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    observed = 0
    try:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            _, saved, _ = _rows(test_home)
            observed = len(saved)
            if 5 <= observed < 300:
                break
            if process.poll() is not None:
                raise AssertionError("The fixture completed before kill was possible")
            time.sleep(.05)
        assert 5 <= observed < 300, f"Could not capture a partial run: {observed}"
    finally:
        _kill_tree(process)

    runs, before, events = _rows(test_home)
    assert len(runs) == 1 and runs[0]["status"] == "running", runs
    run_id = runs[0]["id"]
    assert 5 <= len(before) < 300
    assert len(before) == len(events), "Every committed result needs its event"
    original = {(row["test_id"], row["repetition"]): row for row in before}
    finished = _cmd(test_home, "run", "--resume", run_id, timeout=120)
    assert finished.returncode == 0, finished.stderr
    response = json.loads(finished.stdout)
    assert response["run_id"] == run_id
    assert response["status"] == "completed"
    assert response["summary"]["expected"] == 300
    assert response["summary"]["recorded"] == 300
    runs_after, after, events_after = _rows(test_home)
    assert len(runs_after) == 1 and runs_after[0]["status"] == "completed"
    assert len(after) == len(events_after) == 300
    assert len({(row["test_id"], row["repetition"]) for row in after}) == 300
    persisted = {(row["test_id"], row["repetition"]): row for row in after}
    for key, earlier in original.items():
        assert persisted[key] == earlier, f"Previously saved result changed: {key}"
    counts = {row["status"]: sum(e["status"] == row["status"] for e in after)
              for row in after}
    assert counts.get("unsupported") == 105
    assert counts.get("graded") == 195
