"""Security and REST contracts for the private localhost application.

All writes go to pytest's temporary directory. No actual inference service,
Docker daemon or accelerator is contacted by these tests.
"""

from __future__ import annotations

import json
import csv
import io
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest

from backend.api.app import create_app
from backend.core.catalog import catalog_hash
from backend.storage.db import Store


def _model():
    return {
        "id": "noema-internal-test-model", "name": "Fixture only",
        "base_url": "mock://local", "provider_model": "synthetic",
        "api_key": "NOEMA_SECRET_DO_NOT_EXPOSE_EXAMPLE", "context_window": 262144,
        "tool_protocol": "json", "engine": "mock",
    }


def test_model_credentials_never_leave_read_api_and_key_not_inherited_on_host_change(tmp_path):
    db = tmp_path / "test.sqlite3"
    with TestClient(create_app(db)) as client:
        registered = client.post("/api/models", json=_model())
        assert registered.status_code == 200, registered.text
        assert "api_key" not in registered.json()
        assert registered.json()["has_api_key"] is True
        response = client.get("/api/models")
        assert response.status_code == 200
        assert "NOEMA_SECRET_DO_NOT_EXPOSE_EXAMPLE" not in response.text
        assert all("api_key" not in entry for entry in response.json())
        update = client.post("/api/models", json={"id": _model()["id"], "name": "New host", "base_url": "http://127.0.0.1:9999/v1"})
        assert update.status_code == 200
        assert update.json()["has_api_key"] is False
        assert client.app.state.store.model(_model()["id"]).get("api_key") is None


def test_test_explorer_public_allowlist_and_no_hidden_oracle_fields(tmp_path):
    with TestClient(create_app(tmp_path / "catalog.sqlite3")) as client:
        response = client.get("/api/tests?seed=256&include_prompt=true")
        assert response.status_code == 200
        cases = response.json()
        assert len(cases) == 100
        assert len({case["id"] for case in cases}) == 100
        allowed = {"id", "title", "category", "difficulty", "version", "seed", "prompt", "max_tokens", "timeout", "metadata"}
        assert all(set(case) <= allowed for case in cases)
        assert all(not key.startswith("_") for case in cases for key in case)
        assert all(case["seed"] == 256 for case in cases)
        private_keys = ("_oracle", "_answer", "_reference", "_tests", "_hidden")
        assert all(not any(key in case for key in private_keys) for case in cases)
        digest = client.get("/api/dataset?seed=256").json()
        assert digest["sha256"] == catalog_hash(256)
        assert digest["version"] == "5.2-pilot2"


def test_live_api_provisional_synthetic_report_and_errors(tmp_path):
    with TestClient(create_app(tmp_path / "run.sqlite3")) as client:
        model = client.post("/api/models", json=_model()).json()
        invalid = client.post("/api/runs", json={"model_id": model["id"], "suite": "reasoning", "test_ids": ["I01"]})
        assert invalid.status_code == 422
        accepted = client.post("/api/runs", json={"model_id": model["id"], "suite": "reasoning", "test_ids": ["R01"], "repeats": 3, "temperature": 0, "seed": 8})
        assert accepted.status_code == 202
        run_id = accepted.json()["id"]
        # The existing simple mock evaluates one short case without GPU.
        import time
        for _ in range(100):
            data = client.get(f"/api/runs/{run_id}").json()
            if data["run"]["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.05)
        assert data["run"]["status"] == "completed", data
        assert len(data["results"]) == 3
        assert data["summary"]["coverage"] == 1
        assert data["summary"]["capability_official"] is False
        assert data["run"]["manifest"]["synthetic"] is True
        assert data["run"]["manifest"]["dataset_hash"] == catalog_hash(8)
        assert "api_key" not in json.dumps(data["run"]["manifest"])
        for fmt, mime in [("json", "application/json"), ("csv", "text/csv"), ("html", "text/html"), ("pdf", "application/pdf")]:
            response = client.get(f"/api/reports/{run_id}?format={fmt}")
            assert response.status_code == 200, response.text[:100] if response.status_code != 200 else ""
            assert mime in response.headers["content-type"]
            assert b"NOEMA_SECRET_DO_NOT_EXPOSE_EXAMPLE" not in response.content
        after = client.get(f"/api/runs/{run_id}/events")
        assert after.status_code == 200 and "event: progress" in after.text
        comparison = client.get("/api/compare", params={"run_a": run_id, "run_b": run_id}).json()
        assert comparison["compatibility"]["comparable"] is True
        assert client.get("/api/runs/unknown-id").status_code == 404
        assert client.post("/api/runs/unknown-id/cancel").status_code == 404
        assert client.get("/api/reports/unknown-id").status_code == 404


def test_invalid_cli_remote_binding_cannot_start_server(tmp_path):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-m", "backend.cli", "--results-dir", str(tmp_path),
                             "serve", "--host", "0.0.0.0", "--port", "8899"],
                            cwd=root, capture_output=True, text=True, timeout=10)
    assert result.returncode != 0
    assert "restricted to loopback" in result.stderr


def test_reports_include_reproducibility_metadata_and_escape_model_output(tmp_path):
    from backend.reporting import export_report

    store = Store(tmp_path / "reports.sqlite3")
    raw = {**_model(), "name": '=HYPERLINK("https://malicious.example", "bad")<script>alert(1)</script>'}
    saved = store.put_model(raw)
    config_hash = sha256(json.dumps(saved, sort_keys=True, default=str).encode()).hexdigest()
    manifest = {"model": {k: saved.get(k) for k in ("id", "name", "engine", "provider_model", "quantization", "context_window", "hardware")},
                "dataset_version": "1.1", "dataset_hash": "fixture-sha256", "model_config_hash": config_hash, "seed": 123,
                "test_ids": ["R01"], "repeats": 2, "temperature": 0.3, "max_tokens": 100,
                "timeout": 30, "tool_protocol": "json", "synthetic": True}
    run = store.create_run(saved["id"], manifest)
    store.put_result({"run_id": run["id"], "test_id": "R01", "repetition": 0,
                      "status": "graded", "score": 0.5, "response": '=HYPERLINK("https://malicious.example", "BAD")',
                      "details": {"failure": "wrong output"}, "duration": 0.02,
                      "metrics": {"token_source": "estimated"}})
    store.save_performance(saved["id"], {"concurrencies": [1]}, {"model_config_hash": config_hash, "levels": [{"concurrency": 1, "aggregate_output_tps": 7.5}]})
    data, kind = export_report(store, run["id"], "json")
    full = json.loads(data)
    assert full["summary"]["coverage"] == 0.5
    assert full["summary"]["capability_official"] is False
    assert full["performance_latest"]["summary"]["levels"][0]["aggregate_output_tps"] == 7.5
    assert "api_key" not in data.decode("utf-8")
    # A result measured after changing quantization/engine must never be
    # attached silently to the original model's capability run.
    store.save_performance(saved["id"], {"concurrencies": [1]}, {"model_config_hash": "other-config", "levels": [{"concurrency": 1, "aggregate_output_tps": 999999}]})
    newer_report, _ = export_report(store, run["id"], "json")
    assert json.loads(newer_report)["performance_latest"]["summary"]["levels"][0]["aggregate_output_tps"] == 7.5

    content, kind = export_report(store, run["id"], "csv")
    rows = list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"))))
    assert len(rows) == 1
    row = rows[0]
    assert row["dataset_hash"] == "fixture-sha256" and row["seed"] == "123"
    assert row["repeats"] == "2" and row["coverage_pct"] == "50.0"
    assert row["model_name"].startswith("'=")
    assert row["response"].startswith("'=")
    assert "api_key" not in content.decode("utf-8-sig")

    content, _ = export_report(store, run["id"], "html")
    assert b"&lt;script&gt;alert(1)&lt;/script&gt;" in content
    assert b"<script>alert(1)</script>" not in content
    assert b"Performance (separate suite)" in content
    assert b"fixture-sha256" in content
    assert "api_key" not in content.decode("utf-8")

    pdf, pdf_type = export_report(store, run["id"], "pdf")
    assert pdf.startswith(b"%PDF-") and pdf_type == "application/pdf"
    store.close()
