"""Regression checks for scored formatting failures, runtime provenance, and CLI reporting.

All persisted fixtures are fabricated inside pytest's private tmp_path. They
never contact a model, run Docker, or use the production NOEMA database.
"""
from __future__ import annotations

import csv
import io
import json

import pytest

from backend.cli import main
from backend.core.catalog import MODULES
from backend.core.scoring_runtime import compare_manifests, summarize
from backend.reporting import export_report, report_data
from backend.storage.db import Store


def _runtime_hashes() -> dict[str, str]:
    return {
        "scoring_runtime": "a" * 64,
        "runner_runtime": "b" * 64,
        "provider_openai": "c" * 64,
        "sandbox_runtime": "d" * 64,
    }


def _manifest(*, legacy: bool = False) -> dict:
    manifest = {
        "dataset_version": "2.0",
        "dataset_hash": "private-fabricated-dataset-hash",
        "model_config_hash": "private-fabricated-model-hash",
        "seed": 100,
        "test_ids": ["R01", "R02"],
        "repeats": 1,
        "temperature": 0,
        "tool_protocol": "native",
        "synthetic": False,
        "model": {
            "id": "audit-model",
            "name": "Audit fixture only",
            "engine": "fixture",
            "quantization": "fixture",
            "hardware": "fixture",
            "context_window": 65536,
        },
    }
    if not legacy:
        manifest["runtime_source_sha256"] = _runtime_hashes()
    return manifest


def _result(test_id: str, status: str, score: float | None, repetition: int = 0) -> dict:
    return {
        "test_id": test_id,
        "repetition": repetition,
        "status": status,
        "score": score,
    }


def test_scored_invalid_is_a_zero_in_supported_only_and_evaluated_coverage():
    manifest = _manifest()
    rows = [_result("R01", "graded", 1.0), _result("R02", "invalid", 0.0)]
    scored = summarize(manifest, rows)

    assert scored["capability_score"] == 50.0
    assert scored["capability_score_supported"] == 50.0
    assert scored["evaluated"] == scored["supported"] == scored["graded"] == 2
    assert scored["supported_coverage"] == 1.0
    assert scored["category_breakdown"]["reasoning"]["evaluated"] == 2
    assert scored["category_breakdown"]["reasoning"]["format"] == 1
    assert scored["coverage_reason"] == {"format": 1, "graded": 1}


def test_scored_invalid_preserves_equal_test_weight_and_legacy_capability():
    manifest = {**_manifest(), "repeats": 2}
    rows = [
        _result("R01", "graded", 1.0, 0),
        _result("R01", "invalid", 0.0, 1),
        _result("R02", "graded", 1.0, 0),
        _result("R02", "unsupported", None, 1),
    ]
    scored = summarize(manifest, rows)
    # R01 contributes 0.5 and R02 contributes 1.0. An unsupported
    # repetition does not turn R02's grade into zero or double its weight.
    assert scored["capability_score"] == 75.0
    assert scored["capability_score_supported"] == 75.0
    assert scored["graded"] == scored["evaluated"] == 3
    assert scored["supported"] == 3
    assert scored["category_breakdown"]["reasoning"]["evaluated"] == 3


def test_comparison_rejects_missing_mismatched_or_invalid_runtime_provenance():
    manifest = _manifest()
    old_manifest = _manifest(legacy=True)
    assert compare_manifests(manifest, dict(manifest))["comparable"] is True

    for left, right in (
        (old_manifest, old_manifest),  # Unknown code cannot be certified retroactively.
        (old_manifest, manifest),
        (manifest, {**manifest, "runtime_source_sha256": {"scoring_runtime": "a" * 64}}),
    ):
        result = compare_manifests(left, right)
        assert result["comparable"] is False
        assert "unknown_runtime" in result["reason_codes"]
        assert "unknown_runtime" in result["note"]

    changed = {**manifest, "runtime_source_sha256": {**_runtime_hashes(), "runner_runtime": "c" * 64}}
    assert compare_manifests(manifest, changed)["comparable"] is False
    assert "runtime_source_sha256" in compare_manifests(manifest, changed)["differences"]
    for changed_field, value in (("dataset_hash", "other"),
                                 ("top_p", 0.8), ("seed", 101)):
        altered = {**manifest, changed_field: value}
        comparison = compare_manifests(manifest, altered)
        assert comparison["comparable"] is False
        assert changed_field in comparison["differences"]

    # Model identity and provider credentials differ for every cross-model
    # ranking; only evaluation conditions and runtime hashes are strict.
    other_model = {**manifest["model"], "id": "another-llm", "provider_model": "another-model",
                   "base_url": "http://127.0.0.1:12345/v1"}
    other = {**manifest, "model": other_model, "model_config_hash": "other-model-config"}
    assert compare_manifests(manifest, other)["comparable"] is True


def test_legacy_official_grade_retained_but_not_ranking_eligible():
    all_ids = [f"{prefix}{i:02d}" for _, prefix, count in MODULES
               for i in range(1, count + 1)]
    rows = [_result(test_id, "graded", 1.0) for test_id in all_ids]
    old_manifest = {**_manifest(legacy=True), "test_ids": all_ids}
    attested_manifest = {**_manifest(), "test_ids": all_ids}

    old_summary = summarize(old_manifest, rows)
    new_summary = summarize(attested_manifest, rows)
    assert old_summary["capability_score"] == new_summary["capability_score"] == 100.0
    assert old_summary["capability_official"] is True  # Historical metric unchanged.
    assert old_summary["ranking_comparable"] is False
    assert new_summary["capability_official"] is True
    assert new_summary["ranking_comparable"] is True


@pytest.mark.parametrize("status", ["queued", "running", "failed", "completed"])
def test_cli_compare_agrees_with_report_official_state(tmp_path, capsys, status: str):
    root = tmp_path / "noema-private"
    store = Store(root / "data" / "noema.sqlite3")
    try:
        model = store.put_model({
            "id": "audit-model",
            "name": "Fabricated scorer fixture",
            "base_url": "mock://local",
        })
        all_ids = [f"{prefix}{i:02d}" for _, prefix, count in MODULES
                   for i in range(1, count + 1)]
        manifest = {**_manifest(), "test_ids": all_ids, "model": model}
        run = store.create_run(model["id"], manifest)
        for test_id in all_ids:
            assert store.put_result({
                "run_id": run["id"],
                **_result(test_id, "graded", 1.0),
                "response": "fabricated, no inference",
                "details": {},
                "metrics": {},
            })
        store.set_run_status(run["id"], status)
        expected_summary = report_data(store, run["id"])["summary"]
    finally:
        store.close()

    exit_code = main(["--results-dir", str(root), "--json", "compare", run["id"], run["id"]])
    captured = capsys.readouterr()
    assert exit_code == 0, captured.err
    result = json.loads(captured.out)
    for side in ("a", "b"):
        assert result[side]["capability_score"] == 100.0
        assert result[side]["capability_official"] is (status == "completed")
        assert result[side]["ranking_comparable"] is (status == "completed")
        assert result[side]["capability_official"] == expected_summary["capability_official"]
        assert result[side]["ranking_comparable"] == expected_summary["ranking_comparable"]
        if status != "completed":
            assert "run_not_completed" in result[side]["capability_official_reasons"]


@pytest.mark.parametrize("legacy", [False, True])
def test_report_exports_record_or_disclose_unknown_runtime_provenance(tmp_path, legacy: bool):
    store = Store(tmp_path / "data" / "noema.sqlite3")
    try:
        model = store.put_model({
            "id": "audit-model",
            "name": "Fixture only",
            "base_url": "mock://local",
        })
        manifest = {**_manifest(legacy=legacy), "model": model}
        run = store.create_run(model["id"], manifest)
        assert store.put_result({
            "run_id": run["id"],
            **_result("R01", "graded", 1.0),
            "response": "fixture",
            "details": {},
            "metrics": {},
        })
        recorded = "unknown" if legacy else "recorded"
        data = report_data(store, run["id"])
        assert data["runtime_provenance"]["status"] == recorded
        assert data["runtime_provenance"]["source_sha256"] == (
            None if legacy else _runtime_hashes()
        )
        raw_json, _ = export_report(store, run["id"], "json")
        assert json.loads(raw_json)["runtime_provenance"]["status"] == recorded

        raw_csv, _ = export_report(store, run["id"], "csv")
        row = next(csv.DictReader(io.StringIO(raw_csv.decode("utf-8-sig"))))
        assert row["runtime_provenance_status"] == recorded
        assert json.loads(row["runtime_source_sha256_json"]) == (
            None if legacy else _runtime_hashes()
        )

        html_bytes, _ = export_report(store, run["id"], "html")
        html = html_bytes.decode("utf-8")
        assert "Runtime provenance" in html and recorded in html
        assert "Runtime source SHA-256" in html
        assert ("&quot;runner_runtime&quot;" in html) is (not legacy)

        pytest.importorskip("reportlab")
        pdf_bytes, mime = export_report(store, run["id"], "pdf")
        assert pdf_bytes.startswith(b"%PDF") and mime == "application/pdf"
    finally:
        store.close()
