"""Additive, backward-compatible supported coverage and report diagnostics."""
from __future__ import annotations

import json

from backend.core.scoring import summarize as historic_summary
from backend.core.scoring_runtime import compare_manifests, summarize
from backend.reporting import export_report, report_data
from backend.storage.db import Store


def _old_manifest():
    return {"dataset_version": "1.2", "dataset_hash": "historical-hash",
            "seed": 100, "test_ids": ["R01", "P01", "D01", "L01", "F01"],
            "repeats": 2, "temperature": 0, "max_tokens": None,
            "timeout": None, "tool_protocol": "native", "synthetic": False,
            "model": {"id": "fixture", "name": "Historic model", "engine": "local",
                      "quantization": "EXL3", "hardware": "fixture",
                      "provider_model": "old-model", "context_window": 65536}}


def _record(test_id, repetition, status, score=None, details=None):
    return {"test_id": test_id, "repetition": repetition, "status": status,
            "score": score, "response": "", "details": details or {},
            "metrics": {"duration": .01}}


def _old_rows():
    return [
        _record("R01", 0, "graded", 1),
        _record("R01", 1, "wrong", 0),
        _record("P01", 0, "unsupported", None, {"details": "Docker daemon unavailable"}),
        _record("P01", 1, "unsupported", None, {"details": "Docker daemon unavailable"}),
        _record("D01", 0, "timeout", None),
        _record("L01", 0, "unsupported", None,
                {"details": "Estimated input plus tokens exceeds context window"}),
        _record("F01", 0, "invalid", 0, {"details": "Bad JSON format"}),
    ]


def test_supported_score_does_not_modify_historical_capability_calculation():
    old, new = historic_summary(_old_manifest(), _old_rows()), summarize(_old_manifest(), _old_rows())
    for key in ("capability_score", "capability_official", "coverage",
                "coverage_pct", "graded", "recorded", "expected"):
        assert new[key] == old[key], key
    # Scored format failures are evaluated zeroes, so F01's invalid=0
    # now participates in the supported-only mean (R01=0.5, F01=0).
    assert new["capability_score_supported"] == 25.0
    assert new["evaluated"] == 3
    assert new["supported"] == 7
    assert new["supported_coverage"] == round(3 / 7, 6)
    assert new["ranking_comparable"] is False
    assert set(new["capability_official_reasons"]) >= {
        "incomplete_coverage", "docker_or_provider_unsupported", "context", "timeout"
    }
    assert new["coverage_reason"]["graded"] == 1
    assert new["coverage_reason"]["wrong"] == 1
    assert new["coverage_reason"]["unsupported"] == 2
    assert new["coverage_reason"]["context"] == 1
    assert new["coverage_reason"]["timeout"] == 1
    assert new["coverage_reason"]["format"] == 1
    assert new["coverage_reason"]["missing"] == 3
    assert new["category_breakdown"]["programming"]["unsupported"] == 2
    assert new["category_breakdown"]["long_context"]["context"] == 1
    assert new["category_breakdown"]["reliability"]["format"] == 1


def test_historic_missing_reasoning_fields_compare_as_legacy_defaults():
    old = _old_manifest()
    updated = dict(old, timeout_multiplier=1.0, reasoning_effort="none")
    # Legacy runs remain readable, but no runtime source hashes were saved:
    # equality of their dataset fingerprints cannot attest execution code.
    comparison = compare_manifests(old, updated)
    assert comparison["comparable"] is False
    assert "unknown_runtime" in comparison["reason_codes"]
    for extra in (
        {"reasoning_effort": "high"},
        {"enable_thinking": True},
        {"top_p": 0.8},
        {"top_k": 40},
        {"min_p": 0.05},
        {"timeout_multiplier": 2.0},
        {"tool_protocol": "json"},
    ):
        other = {**old, **extra}
        assert compare_manifests(old, other)["comparable"] is False, extra
        assert any(k in compare_manifests(old, other)["differences"]
                   for k in extra), extra


def test_old_run_remains_readable_and_scores_unchanged_in_all_reports(tmp_path):
    store = Store(tmp_path / "data" / "legacy.sqlite3")
    try:
        model = store.put_model({"id": "fixture", "name": "Historic model",
                                 "base_url": "mock://local"})
        run = store.create_run(model["id"], _old_manifest())
        for item in _old_rows():
            store.put_result({"run_id": run["id"], **item})
        scores_before = [r["score"] for r in store.results(run["id"])]
        data = report_data(store, run["id"])
        assert data["summary"]["capability_score"] == historic_summary(
            _old_manifest(), store.results(run["id"]))["capability_score"]
        assert data["summary"]["capability_score_supported"] == 25.0
        for format_name in ("json", "html", "csv", "pdf"):
            payload, _ = export_report(store, run["id"], format_name)
            assert payload, format_name
            if format_name == "json":
                report = json.loads(payload)
                assert report["summary"]["coverage_reason"]["unsupported"] == 2
                assert report["summary"]["category_breakdown"]["long_context"]["context"] == 1
            elif format_name == "html":
                html = payload.decode("utf-8")
                assert "Supported-only score" in html
                assert "Coverage and non-evaluation reasons by category" in html
                assert "Eligible for dataset/runtime-matched ranking: no" in html
                assert "Reasoning effort" in html
                for key in ("truncated", "timeout", "unsupported", "context", "format"):
                    assert key in html
            elif format_name == "csv":
                assert b"capability_score_supported" in payload
                assert b"coverage_reason_json" in payload
            else:
                assert payload.startswith(b"%PDF")
        assert [r["score"] for r in store.results(run["id"])] == scores_before
    finally:
        store.close()
