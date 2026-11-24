"""Independent audit regressions: execution provenance and malformed grades.

Every persisted fixture is isolated in pytest's tmp_path. No model requests,
Docker execution, or production database access are performed.
"""

from __future__ import annotations

import json
import math

import pytest

from backend.core.catalog import MODULES
from backend.core.scoring_runtime import (
    compare_manifests,
    runtime_provenance_attested,
    summarize,
)
from backend.reporting import export_report, report_data
from backend.storage.db import Store


def _fingerprints():
    return {
        "scoring_runtime": "a" * 64,
        "runner_runtime": "b" * 64,
        "provider_openai": "c" * 64,
        "sandbox_runtime": "d" * 64,
    }


def _manifest():
    return {
        "dataset_version": "2.0",
        "dataset_hash": "isolated-fabricated-dataset",
        "seed": 100,
        "test_ids": ["R01", "R02"],
        "repeats": 1,
        "temperature": 0,
        "tool_protocol": "native",
        "synthetic": False,
        "runtime_source_sha256": _fingerprints(),
        "model": {
            "id": "fixture-model",
            "name": "CPU fixture",
            "engine": "fixture-engine",
            "quantization": "fixture-precision",
            "hardware": "fixture-hardware",
            "context_window": 16384,
            "send_seed": False,
        },
    }


def _all_ids():
    return [f"{prefix}{index:02d}" for _, prefix, count in MODULES
            for index in range(1, count + 1)]


def test_four_component_provenance_is_required_and_older_snapshots_stay_unattested():
    new = _manifest()
    assert runtime_provenance_attested(new)
    assert compare_manifests(new, dict(new))["comparable"] is True
    for missing in ("sandbox_runtime", "provider_openai", "scoring_runtime", "runner_runtime"):
        legacy_hashes = {k: v for k, v in _fingerprints().items() if k != missing}
        old = {**new, "runtime_source_sha256": legacy_hashes}
        assert runtime_provenance_attested(old) is False
        for other in (new, old):
            compared = compare_manifests(old, other)
            assert compared["comparable"] is False
            assert "unknown_runtime" in compared["reason_codes"]

    for malformed in (
        {**_fingerprints(), "provider_openai": "not-a-sha256"},
        {**_fingerprints(), "extra_untracked_component": "e" * 64},
    ):
        assert not runtime_provenance_attested({**new, "runtime_source_sha256": malformed})

    changed_provider = {**new, "runtime_source_sha256": {**_fingerprints(), "provider_openai": "e" * 64}}
    changed_sandbox = {**new, "runtime_source_sha256": {**_fingerprints(), "sandbox_runtime": "e" * 64}}
    assert not compare_manifests(new, changed_provider)["comparable"]
    assert not compare_manifests(new, changed_sandbox)["comparable"]


def test_send_seed_is_a_strict_control_but_different_model_identity_is_allowed():
    base = _manifest()
    seeded = {**base, "model": {**base["model"], "id": "another-model", "send_seed": True}}
    result = compare_manifests(base, seeded)
    assert result["comparable"] is False
    assert result["differences"]["send_seed"] == {"a": False, "b": True}

    legacy_unseeded = {**base, "model": {k: v for k, v in base["model"].items()
                                            if k != "send_seed"}}
    changed_identity = {
        **legacy_unseeded,
        "model": {**legacy_unseeded["model"], "id": "different",
                  "name": "Different model", "provider_model": "other-provider-model",
                  "base_url": "https://model.example.invalid/v1"},
        "model_config_hash": "another-secret-sensitive-model-config-hash",
    }
    # Omitting send_seed in older model snapshots means default False. The
    # provider/model identity is the independent variable, not a confounder.
    assert compare_manifests(base, legacy_unseeded)["comparable"] is True
    assert compare_manifests(base, changed_identity)["comparable"] is True


@pytest.mark.parametrize("bad_score,legacy_expected", [
    (2.0, 101.0),
    (-0.25, 98.75),
    (float("inf"), 100.0),
    ("invalid-grade-text", 100.0),
])
def test_corrupt_persisted_score_is_never_official_and_keeps_valid_supported_metric(
    tmp_path, bad_score, legacy_expected,
):
    store = Store(tmp_path / "data" / "second-audit-private.sqlite3")
    try:
        model = store.put_model({
            "id": "fixture-model",
            "name": "CPU-only fixture",
            "base_url": "http://127.0.0.1:19999/v1",
        })
        manifest = {**_manifest(), "test_ids": _all_ids(), "model": model}
        run = store.create_run(model["id"], manifest)
        for index, test_id in enumerate(_all_ids()):
            assert store.put_result({
                "run_id": run["id"],
                "test_id": test_id,
                "repetition": 0,
                "score": bad_score if index == 0 else 1.0,
                "status": "graded",
                "response": "<script>alert('not executable')</script>" if index == 0 else "fixture",
                "details": {},
                "metrics": {},
            })
        store.set_run_status(run["id"], "completed")
        summary = report_data(store, run["id"])["summary"]
        assert summary["capability_score"] == legacy_expected
        assert summary["capability_official"] is False
        assert summary["ranking_comparable"] is False
        assert summary["capability_score_supported"] == 100.0
        assert summary["evaluated"] == 99
        assert summary["supported"] == 100
        assert summary["coverage_reason"]["invalid_grade_score"] == 1
        assert summary["category_breakdown"]["reasoning"]["invalid_grade_score"] == 1
        assert "invalid_grade_score" in summary["capability_official_reasons"]

        json_body, _ = export_report(store, run["id"], "json")
        strict_data = json.loads(json_body, parse_constant=lambda token: (_ for _ in ()).throw(
            AssertionError(f"Non-standard JSON constant: {token}")))
        assert strict_data["summary"]["capability_official"] is False

        html_body, _ = export_report(store, run["id"], "html")
        html = html_body.decode("utf-8")
        assert "&lt;script&gt;" not in html or "not executable" not in html
        assert "<script>alert('not executable')</script>" not in html
        assert "invalid_grade_score" in html

        csv_body, _ = export_report(store, run["id"], "csv")
        assert b"invalid_grade_score" in csv_body
        pytest.importorskip("reportlab")
        pdf_body, _ = export_report(store, run["id"], "pdf")
        assert pdf_body.startswith(b"%PDF")
    finally:
        store.close()


def test_nonfinite_and_invalid_type_are_rejected_as_official_without_crashing_summary():
    manifest = _manifest()
    for value in (float("nan"), float("inf"), -math.inf, "not-a-grade"):
        summary = summarize(manifest, [
            {"test_id": "R01", "repetition": 0, "status": "graded", "score": value},
            {"test_id": "R02", "repetition": 0, "status": "graded", "score": 0.5},
        ])
        assert summary["capability_official"] is False
        assert summary["ranking_comparable"] is False
        assert summary["capability_score_supported"] == 50.0
        assert summary["evaluated"] == 1
        assert "invalid_grade_score" in summary["coverage_reason"]

