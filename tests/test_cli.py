"""CLI commands share the real engine with the HTTP API."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def _command(tmp_path, *args, exit_code=0):
    command = [sys.executable, "-m", "backend.cli", "--results-dir", str(tmp_path), "--json", *args]
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, encoding="utf-8", timeout=90)
    assert (result.returncode in (0, 2) if exit_code is None else result.returncode == exit_code), f"stdout={result.stdout}\nstderr={result.stderr}"
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        return result.stdout.strip()


def test_cli_full_model_workflow(tmp_path):
    new_model = _command(tmp_path, "models", "--add", "--name", "CLI integration mock", "--base-url", "mock://local",
                         "--provider-model", "mock-model", "--context-window", "200000")
    model_id = new_model["id"]
    assert any(m["id"] == model_id for m in _command(tmp_path, "models"))
    assert len(_command(tmp_path, "list", "--suite", "reasoning")) == 20
    one = _command(tmp_path, "run", "--model", model_id, "--suite", "reasoning", "--test-id", "R01", "--repeats", "3")
    assert one["status"] == "completed" and one["summary"]["coverage"] == 1.0
    assert Path(one["report_json"]).is_file() and Path(one["report_html"]).is_file()
    assert Path(one["report_json"]).parent.resolve() == (tmp_path / "reports").resolve()
    two = _command(tmp_path, "run", "--model", model_id, "--suite", "reasoning", "--test-id", "R01")
    comparison = _command(tmp_path, "compare", one["run_id"], two["run_id"])
    assert comparison["compatibility"]["comparable"] is False  # different repeats
    exported = _command(tmp_path, "report", one["run_id"], "--format", "csv", "--output-dir", str(tmp_path))
    assert Path(exported).is_file()
    default_export = _command(tmp_path, "report", one["run_id"], "--format", "html")
    assert Path(default_export).parent.resolve() == (tmp_path / "reports").resolve()
    history = _command(tmp_path, "history")
    assert len(history) >= 2


def test_cli_validate_partial_when_sandbox_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", f"unix://{tmp_path / 'unavailable.sock'}")
    report = _command(tmp_path, "validate", exit_code=2)
    assert report["test_count"] == 100
    assert report["validation_status"] == "partial"
    assert len(report["reference_unsupported"]) == 35
