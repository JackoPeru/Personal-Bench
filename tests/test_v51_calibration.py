from copy import deepcopy

import pytest

from backend.core.catalog import MODULES
from scripts.calibrate import measure_pair


def _report(version, hash_char, score):
    ids = [f"{prefix}{i:02d}" for _, prefix, count in MODULES for i in range(1, count+1)]
    manifest = {"dataset_version": version, "dataset_hash": hash_char*64,
                "test_ids": ids, "repeats": 2, "seed": 100, "synthetic": False,
                "model": {"base_url": "http://127.0.0.1:5000/v1", "provider_model": "local"}}
    return {"software": "NOEMA-100", "run": {"status": "completed", "manifest": manifest},
            "results": [{"test_id": i, "repetition": rep, "score": score, "status": "graded"}
                        for i in ids for rep in range(2)]}


def test_paired_calibration_uses_raw_rows_and_reports_all_categories():
    pair = measure_pair(_report("4.0", "a", .93), _report("5.1", "b", .42))
    assert pair["within_40_to_45"] is True
    assert pair["capability"] == {"baseline": 93, "candidate": 42, "delta_points": -51}
    assert len(pair["categories"]) == 7


def test_comparison_rejects_mismatched_budget_and_incomplete_synthetic_records():
    baseline = _report("4.0", "a", .93)
    candidate = _report("5.1", "b", .42)
    modified = deepcopy(candidate)
    modified["results"].pop()
    with pytest.raises(ValueError, match="complete scored"):
        measure_pair(baseline, modified)
    modified = deepcopy(candidate)
    modified["run"]["manifest"]["synthetic"] = True
    with pytest.raises(ValueError, match="real provider"):
        measure_pair(baseline, modified)
    candidate["run"]["manifest"]["max_tokens"] = 1200
    with pytest.raises(ValueError, match="max_tokens"):
        measure_pair(baseline, candidate)


def test_other_baselines_are_informative_without_mislabeling_target():
    result = measure_pair(_report("5.0", "a", .93), _report("5.1", "b", .42))
    assert result["v4_target_applies"] is False
    assert result["within_40_to_45"] is None
