"""CLI/API run settings and resume are additive to saved historical manifests."""
from __future__ import annotations

import json

from fastapi.testclient import TestClient

from backend.api.app import ModelInput, RunInput, create_app
from backend.cli import main
from backend.core.runner_runtime import build_manifest
from backend.storage.db import Store


def test_optional_model_and_run_sampling_fields_validate_bounds():
    model = ModelInput(name="Thinking", base_url="mock://local", temperature=.6,
                       top_p=.84, top_k=40, min_p=.04,
                       reasoning_effort="high", enable_thinking=True,
                       tool_protocol="native")
    assert model.model_dump()["temperature"] == .6
    assert model.model_dump()["enable_thinking"] is True
    settings = RunInput(model_id="m", max_tokens=8192, timeout_multiplier=2.5,
                        reasoning_effort="high", enable_thinking=True,
                        top_p=.84, top_k=40, min_p=.04)
    assert settings.timeout_multiplier == 2.5
    assert settings.reasoning_effort == "high"


def test_api_saves_sampling_and_thinking_in_frozen_run_manifest(tmp_path):
    with TestClient(create_app(tmp_path / "data" / "noema.sqlite3")) as client:
        saved = client.post("/api/models", json={
            "id": "thinking-model", "name": "Thinking", "base_url": "mock://local",
            "temperature": .6, "top_p": .88, "top_k": 40, "min_p": .04,
            "reasoning_effort": "high", "enable_thinking": True,
            "tool_protocol": "native",
        })
        assert saved.status_code == 200, saved.text
        assert saved.json()["reasoning_effort"] == "high"
        assert saved.json()["top_p"] == .88
        result = client.post("/api/runs", json={
            "model_id": "thinking-model", "test_ids": ["R01"], "repeats": 1,
            "max_tokens": 8192, "timeout_multiplier": 2.0,
            "reasoning_effort": "medium", "top_p": .7,
        })
        assert result.status_code == 202, result.text
        manifest = result.json()["manifest"]
        assert manifest["dataset_hash"]  # Current catalog is frozen separately.
        assert manifest["max_tokens"] == 8192
        assert manifest["timeout_multiplier"] == 2.0
        assert manifest["temperature"] == .6  # Model default wins if run omits.
        assert manifest["reasoning_effort"] == "medium"
        assert manifest["enable_thinking"] is True
        assert manifest["top_p"] == .7
        assert manifest["top_k"] == 40
        assert manifest["min_p"] == .04


def test_cli_resume_running_orphan_keeps_previously_saved_repetition(tmp_path, capsys):
    root = tmp_path / "isolated"
    store = Store(root / "data" / "noema.sqlite3")
    try:
        model = store.put_model({
            "id": "mock-model", "name": "Safe mock",
            "base_url": "mock://local", "context_window": 262144,
            "tool_protocol": "native",
        })
        manifest = build_manifest(model, test_ids=["R01", "I01"],
                                  repeats=2, max_tokens=8192,
                                  timeout_multiplier=2.0)
        run = store.create_run(model["id"], manifest)
        saved = {
            "run_id": run["id"], "test_id": "R01", "repetition": 0,
            "score": .731, "status": "graded", "response": "historic-sentinel",
            "details": {"historic": True}, "metrics": {"source": "legacy"},
        }
        assert store.put_result(saved)
        store.set_run_status(run["id"], "running")
        old_row = store.results(run["id"])[0]
    finally:
        store.close()
    rc = main(["--results-dir", str(root), "--json", "run", "--resume", run["id"]])
    assert rc == 0, capsys.readouterr().err
    assert json.loads(capsys.readouterr().out)["status"] == "completed"
    check = Store(root / "data" / "noema.sqlite3")
    try:
        after = check.run(run["id"])
        rows = check.results(run["id"])
        assert after["status"] == "completed"
        assert len(rows) == 4
        assert len({(e["test_id"], e["repetition"]) for e in rows}) == 4
        historic = next(e for e in rows if (e["test_id"], e["repetition"]) == ("R01", 0))
        for key in ("status", "score", "response", "details", "metrics"):
            assert historic[key] == old_row[key], key
    finally:
        check.close()
