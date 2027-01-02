import pytest

from scripts.diagnose_run import diagnose


def _report():
    return {"software": "NOEMA-100",
            "run": {"manifest": {"test_ids": ["R01", "P01"], "repeats": 2,
                                 "model": {"base_url": "https://private.example", "provider_model": "local"}}},
            "results": [{"test_id": "R01", "repetition": 0, "status": "graded", "score": 1},
                        {"test_id": "R01", "repetition": 1, "status": "wrong", "score": 0},
                        {"test_id": "P01", "repetition": 0, "status": "truncated", "score": None,
                         "metrics": {"finish_reason": "length", "completion_tokens": 4000}}]}


def test_partial_results_bound_the_unobserved_full_score():
    result = diagnose(_report())
    assert result["summary"]["capability_score"] == 50
    assert result["summary"]["coverage_pct"] == 50
    assert result["summary"]["complete_score_bounds"] == [25, 75]
    assert result["categories"]["programming"]["capability_score"] is None
    assert result["summary"]["statuses"] == {"graded": 1, "missing": 1, "truncated": 1, "wrong": 1}
    assert "base_url" not in result["model"]
    assert result["attempts_below_full_credit"][0]["finish_reason"] == "length"


def test_duplicate_and_invalid_score_are_rejected():
    report = _report()
    report["results"].append(report["results"][0])
    with pytest.raises(ValueError, match="duplicate"):
        diagnose(report)
    report = _report()
    report["results"][0]["score"] = float("nan")
    with pytest.raises(ValueError, match="Invalid score"):
        diagnose(report)


@pytest.mark.parametrize(("baseline_version", "candidate_version"), [
    ("5.1", "5.2-pilot"),
    ("5.2", "5.3"),
    ("5.3", "5.4"),
    ("5.4", "5.5"),
])
def test_pilot_does_not_count_truncated_attempts_as_model_errors(baseline_version, candidate_version):
    from copy import deepcopy
    from scripts.diagnose_run import compare_pilot

    baseline, candidate = _report(), _report()
    for report, version in ((baseline, baseline_version), (candidate, candidate_version)):
        report["run"]["manifest"].update(dataset_version=version, seed=100, synthetic=False)
    candidate["run"]["manifest"]["suite"] = "frontier"
    candidate["results"][0]["score"] = .5
    candidate["results"][1].update(score=None, status="truncated")
    result = compare_pilot(baseline, candidate)
    assert result["matched_attempts"] == 1
    assert result["matched_coverage_pct"] == 25
    assert result["matched_baseline"] == 100
    assert result["matched_candidate"] == 50
    mismatch = deepcopy(candidate)
    mismatch["run"]["manifest"]["seed"] = 42
    with pytest.raises(ValueError, match="seed"):
        compare_pilot(baseline, mismatch)
