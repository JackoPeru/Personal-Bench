"""Official reports require a completed run, even when all rows are present.

The 100 graded rows are deliberately fabricated to reproduce a presentation
bug. They are NOT a real model benchmark or evidence of model performance.
All database writes stay in pytest's isolated tmp_path / private NOEMA_HOME.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.core.catalog import MODULES
from backend.core.scoring import summarize
from backend.reporting import export_report, report_data


@pytest.fixture
def fabricated_full_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "private-noema-home"
    monkeypatch.setenv("NOEMA_HOME", str(home))
    # Construct the fabricated run *after* TestClient's worker startup so it
    # cannot be dequeued or sent to any provider. No inference is performed.
    with TestClient(create_app(db_path=home / "data" / "api.sqlite3")) as client:
        store = client.app.state.store
        model = store.put_model({
            "name": "Presentation regression fixture — NOT an LLM result",
            "base_url": "mock://local",
            "provider_model": "never-invoked",
            "engine": "test",
        })
        ids = [
            f"{prefix}{number:02d}"
            for _, prefix, count in MODULES
            for number in range(1, count + 1)
        ]
        assert len(ids) == len(set(ids)) == 100
        # Marking the manifest non-synthetic is intentional: it models a
        # corrupted/impossible queued run with all 100 scored repetitions.
        # It must still NOT receive official=true.
        manifest = {
            "dataset_version": "1.2",
            "dataset_hash": "crafted-official-guard-regression-only",
            "seed": 100,
            "test_ids": ids,
            "repeats": 1,
            "synthetic": False,
            "model": model,
        }
        run = store.create_run(model["id"], manifest)
        for test_id in ids:
            assert store.put_result({
                "run_id": run["id"], "test_id": test_id, "repetition": 0,
                "status": "graded", "score": 1.0, "response": "fixture, not inference",
                "details": {"synthetic_test_fixture": True}, "metrics": {},
            })
        assert store.run(run["id"])["status"] == "queued"
        assert len(store.results(run["id"])) == 100
        # Expose the pre-fix weakness in pure scoring; the presentation layer
        # must enforce run status without changing scoring.py.
        raw = summarize(manifest, store.results(run["id"]))
        assert raw["capability_score"] == 100.0
        assert raw["coverage_pct"] == 100.0
        assert raw["capability_official"] is True
        yield client, store, run["id"], home


@pytest.mark.parametrize(
    "status", ["queued", "running", "paused", "interrupted", "cancelled", "failed"]
)
def test_report_data_disallows_official_until_completed(fabricated_full_run, status: str):
    _, store, run_id, _ = fabricated_full_run
    store.set_run_status(run_id, status)
    report = report_data(store, run_id)
    summary = report["summary"]

    assert report["run"]["status"] == status
    assert report["run"]["manifest"]["synthetic"] is False
    assert (summary["graded"], summary["expected"]) == (100, 100)
    assert summary["capability_score"] == 100.0
    assert summary["coverage_pct"] == 100.0
    assert summary["capability_official"] is False


def test_queued_full_score_is_not_official_in_every_read_api(fabricated_full_run):
    client, _, run_id, _ = fabricated_full_run

    listing = client.get("/api/runs")
    assert listing.status_code == 200
    row = next(r for r in listing.json() if r["id"] == run_id)
    assert row["status"] == "queued"
    assert row["summary"]["capability_official"] is False
    assert row["summary"]["capability_score"] == 100.0

    detail = client.get(f"/api/runs/{run_id}")
    assert detail.status_code == 200
    assert detail.json()["summary"]["capability_official"] is False
    assert len(detail.json()["results"]) == 100

    comparison = client.get("/api/compare", params={"run_a": run_id, "run_b": run_id})
    assert comparison.status_code == 200
    assert comparison.json()["a"]["summary"]["capability_official"] is False
    assert comparison.json()["b"]["summary"]["capability_official"] is False

    overview = client.get("/api/overview")
    assert overview.status_code == 200
    latest = next(r for r in overview.json()["latest"] if r["id"] == run_id)
    assert latest["status"] == "queued"
    assert latest["summary"]["capability_official"] is False
    assert all(entry["run_id"] != run_id for entry in overview.json()["ranking"])


@pytest.mark.parametrize("fmt", ["json", "csv", "html", "pdf"])
def test_queued_full_score_report_exports_are_provisional(
    fabricated_full_run, monkeypatch: pytest.MonkeyPatch, fmt: str
):
    client, _, run_id, _ = fabricated_full_run
    if fmt == "pdf":
        pytest.importorskip("reportlab")
        from reportlab.pdfgen import canvas

        original_canvas = canvas.Canvas

        def readable_canvas(*args, **kwargs):
            kwargs.update(pageCompression=0, invariant=1)
            return original_canvas(*args, **kwargs)

        monkeypatch.setattr(canvas, "Canvas", readable_canvas)

    response = client.get(f"/api/reports/{run_id}", params={"format": fmt})
    assert response.status_code == 200, response.text[:200] if fmt != "pdf" else ""
    assert f"NOEMA-{run_id}.{fmt}" in response.headers["content-disposition"]

    if fmt == "json":
        payload = response.json()
        assert payload["run"]["status"] == "queued"
        assert payload["summary"]["capability_official"] is False
        assert payload["summary"]["capability_score"] == 100.0
        assert payload["summary"]["coverage_pct"] == 100.0
    elif fmt == "csv":
        records = list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))
        assert len(records) == 100
        assert {row["run_status"] for row in records} == {"queued"}
        assert {row["capability_official"] for row in records} == {"False"}
        assert {row["coverage_pct"] for row in records} == {"100.0"}
    elif fmt == "html":
        assert b"NOT OFFICIAL" in response.content
        assert b"Provisional graded-only score" in response.content
        assert b"Official false" in response.content
        assert b"Coverage 100.0%" in response.content
    else:
        assert response.content.startswith(b"%PDF")
        assert b"NOT OFFICIAL" in response.content
        assert b"Provisional graded-only score" in response.content
        assert b"Coverage: 100.0%" in response.content
        assert b"Official: false" in response.content


def test_completed_full_score_can_be_official_without_changing_scoring(fabricated_full_run):
    client, store, run_id, _ = fabricated_full_run
    store.set_run_status(run_id, "completed")
    summary = report_data(store, run_id)["summary"]
    assert summary["capability_score"] == 100.0
    assert summary["coverage_pct"] == 100.0
    assert summary["capability_official"] is True
    assert client.get(f"/api/runs/{run_id}").json()["summary"]["capability_official"] is True
    assert client.get(f"/api/reports/{run_id}", params={"format": "json"}).json()["summary"]["capability_official"] is True
    assert b"Official capability score" in export_report(store, run_id, "html")[0]
    assert b"NOT OFFICIAL" not in export_report(store, run_id, "html")[0]
    overview = client.get("/api/overview").json()
    # This fabricated historical 1.2 manifest has neither the current dataset
    # hash nor a verifiable execution-runtime fingerprint. Its saved official
    # score remains readable, but it cannot enter the current 2.0 ranking.
    assert not any(row["run_id"] == run_id for row in overview["ranking"])
    unverified = [cohort for cohort in overview["ranking_cohorts"]
                  if any(row["run_id"] == run_id for row in cohort["runs"])]
    assert len(unverified) == 1
    assert unverified[0]["comparable"] is False
    assert unverified[0]["reason_codes"] == ["unknown_runtime"]


def test_completed_partial_and_synthetic_still_not_official(fabricated_full_run):
    _, store, run_id, _ = fabricated_full_run
    store.set_run_status(run_id, "completed")

    # A completed run with missing graded coverage is still not official.
    original = store.run(run_id)
    partial = store.create_run(
        original["model_id"], {**original["manifest"], "test_ids": original["manifest"]["test_ids"]}
    )
    for entry in store.results(run_id)[:99]:
        assert store.put_result({**entry, "run_id": partial["id"], "created_at": None})
    store.set_run_status(partial["id"], "completed")
    partial_summary = report_data(store, partial["id"])["summary"]
    assert partial_summary["graded"] == 99
    assert partial_summary["coverage_pct"] == 99.0
    assert partial_summary["capability_official"] is False

    synthetic_manifest = {**original["manifest"], "synthetic": True}
    synthetic = store.create_run(original["model_id"], synthetic_manifest)
    for entry in store.results(run_id):
        assert store.put_result({**entry, "run_id": synthetic["id"], "created_at": None})
    store.set_run_status(synthetic["id"], "completed")
    synthetic_summary = report_data(store, synthetic["id"])["summary"]
    assert synthetic_summary["graded"] == 100
    assert synthetic_summary["coverage_pct"] == 100.0
    assert synthetic_summary["capability_official"] is False
