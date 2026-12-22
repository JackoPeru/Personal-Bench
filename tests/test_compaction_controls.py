"""Compaction controls and report exports use isolated fixtures only."""

import asyncio
import csv
import io
import json

import pytest
from fastapi.testclient import TestClient

from backend import cli, reporting
from backend.api.app import BenchmarkRunner, create_app
from backend.core import runner_runtime
from backend.storage.db import Store


def test_api_defaults_and_strict_boolean_forwarding(tmp_path, monkeypatch):
    calls = []

    async def submit(self, model_id, **settings):
        calls.append((model_id, settings["auto_compact"]))
        return {"manifest": {"auto_compact": settings["auto_compact"]}}

    monkeypatch.setattr(BenchmarkRunner, "submit", submit)
    with TestClient(create_app(tmp_path / "api.sqlite3")) as client:
        for value in ({}, {"auto_compact": False}, {"auto_compact": True}):
            response = client.post("/api/runs", json={"model_id": "m", **value})
            assert response.status_code == 202
        for value in ("false", 0, 1, None):
            assert client.post("/api/runs", json={"model_id": "m", "auto_compact": value}).status_code == 422
    assert calls == [("m", True), ("m", False), ("m", True)]


def test_cli_default_flags_and_frozen_resume(monkeypatch):
    calls = []

    class Runner:
        def __init__(self, store):
            pass

        async def execute_direct(self, model_id, **settings):
            calls.append((model_id, settings["auto_compact"]))
            return {"id": "fixture", "status": "failed"}

    class StoreStub:
        def results(self, run_id):
            return []

    monkeypatch.setattr(cli, "BenchmarkRunner", Runner)
    monkeypatch.setattr(cli, "summarize_run", lambda run, results: {})
    for flags in ([], ["--no-auto-compact"], ["--auto-compact"]):
        args = cli._parser().parse_args(["run", "--model", "m", *flags])
        asyncio.run(cli._execute(args, StoreStub()))
    assert calls == [("m", True), ("m", False), ("m", True)]
    for flag in ("--auto-compact", "--no-auto-compact"):
        args = cli._parser().parse_args(["run", "--resume", "old-run", flag])
        with pytest.raises(ValueError, match="frozen compaction setting"):
            asyncio.run(cli._execute(args, StoreStub()))


def test_manifest_defaults_and_explicit_setting(monkeypatch):
    monkeypatch.setattr(runner_runtime, "sandbox_image_id", lambda: None)
    model = {"id": "m", "name": "fixture", "base_url": "mock://local"}
    assert runner_runtime.build_manifest(model, test_ids=["R01"])["auto_compact"] is True
    assert runner_runtime.build_manifest(model, test_ids=["R01"], auto_compact=False)["auto_compact"] is False


@pytest.fixture
def saved_run(tmp_path):
    store = Store(tmp_path / "data" / "noema.sqlite3")
    try:
        model = store.put_model({"name": "fixture", "base_url": "mock://local"})
        manifest = {"model": model, "dataset_version": "test", "dataset_hash": "test",
                    "test_ids": ["R01"], "repeats": 1, "synthetic": True, "auto_compact": True}
        run = store.create_run(model["id"], manifest)
        store.put_result({"run_id": run["id"], "test_id": "R01", "repetition": 0,
                          "status": "graded", "score": 1.0, "duration": 3.0,
                          "metrics": {"compactions": 2, "compaction_prompt_tokens": 42,
                                      "compaction_completion_tokens": 7, "compaction_duration": 1.25}})
        store.set_run_status(run["id"], "completed")
        yield store, run["id"]
    finally:
        store.close()


def test_json_csv_html_include_mode_totals_and_attempt_costs(saved_run):
    store, run_id = saved_run
    body, _ = reporting.export_report(store, run_id, "json")
    data = json.loads(body)
    assert data["run"]["manifest"]["auto_compact"] is True
    assert data["summary"]["compaction"] == {"count": 2, "prompt_tokens": 42,
                                             "completion_tokens": 7, "duration": 1.25}
    body, _ = reporting.export_report(store, run_id, "csv")
    row = next(csv.DictReader(io.StringIO(body.decode("utf-8-sig"))))
    assert row["auto_compact"] == "True"
    assert row["total_compactions"] == row["compactions"] == "2"
    assert row["total_compaction_prompt_tokens"] == row["compaction_prompt_tokens"] == "42"
    assert row["total_compaction_completion_tokens"] == row["compaction_completion_tokens"] == "7"
    assert row["total_compaction_duration_seconds"] == row["compaction_duration_seconds"] == "1.25"
    body, _ = reporting.export_report(store, run_id, "html")
    page = body.decode()
    assert "Automatic context compaction" in page and "Enabled" in page
    assert "42 / 7" in page and "1.25" in page and "Compaction seconds" in page


def test_pdf_includes_compaction_details(saved_run, monkeypatch):
    pytest.importorskip("reportlab")
    from reportlab.pdfgen import canvas

    drawn = []
    original = canvas.Canvas.drawString

    def draw(self, x, y, text, *args, **kwargs):
        drawn.append(text)
        return original(self, x, y, text, *args, **kwargs)

    monkeypatch.setattr(canvas.Canvas, "drawString", draw)
    body, _ = reporting.export_report(*saved_run, "pdf")
    assert body.startswith(b"%PDF")
    assert any("Automatic context compaction: Enabled" in line for line in drawn)
    assert any("tokens in / out: 42 / 7" in line for line in drawn)
    assert any("Compactions=2" in line for line in drawn)


def test_cli_history_includes_mode_and_compaction_totals(saved_run, capsys):
    store, run_id = saved_run
    assert cli.main(["--results-dir", str(store.path.parent.parent), "--json", "history"]) == 0
    run = next(run for run in json.loads(capsys.readouterr().out) if run["id"] == run_id)
    assert run["manifest"]["auto_compact"] is True
    assert run["summary"]["compaction"] == {"count": 2, "prompt_tokens": 42,
                                          "completion_tokens": 7, "duration": 1.25}


def test_legacy_report_defaults_to_disabled_without_rewriting_manifest(saved_run):
    store, run_id = saved_run
    original = store.run(run_id)
    manifest = dict(original["manifest"])
    del manifest["auto_compact"]
    legacy = store.create_run(original["model_id"], manifest)
    body, _ = reporting.export_report(store, legacy["id"], "csv")
    row = next(csv.DictReader(io.StringIO(body.decode("utf-8-sig"))))
    assert row["auto_compact"] == "False" and row["total_compactions"] == "0"
    body, _ = reporting.export_report(store, legacy["id"], "json")
    assert "auto_compact" not in json.loads(body)["run"]["manifest"]


def test_human_seconds_are_rounded_without_losing_raw_values():
    assert reporting._seconds(0.123456789) == "0.123"
    assert reporting._seconds(1.25) == "1.25"
    assert reporting._seconds(float("nan")) == "Not recorded"
