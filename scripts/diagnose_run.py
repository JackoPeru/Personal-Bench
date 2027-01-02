"""Read a NOEMA JSON export and distinguish benchmark difficulty from interruptions."""

from collections import Counter
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from backend.core.catalog import MODULES

_CATEGORIES = {f"{prefix}{n:02d}": category for category, prefix, count in MODULES
               for n in range(1, count + 1)}
_MEASURED = {"graded", "wrong", "invalid"}
_SETTINGS = ("temperature", "max_tokens", "timeout", "timeout_multiplier", "auto_compact",
             "reasoning_effort", "enable_thinking", "tool_protocol", "top_p", "top_k", "min_p")


def diagnose(report):
    if not isinstance(report, dict) or report.get("software") != "NOEMA-100":
        raise ValueError("Expected a NOEMA-100 JSON export")
    run = report["run"]
    manifest = run["manifest"]
    ids, repeats = manifest["test_ids"], manifest["repeats"]
    if (not isinstance(ids, list) or not ids or not all(isinstance(item, str) for item in ids)
            or len(ids) != len(set(ids)) or not set(ids) <= _CATEGORIES.keys()
            or type(repeats) is not int or not 1 <= repeats <= 50):
        raise ValueError("Invalid manifest test selection")
    raw = report["results"]
    if not isinstance(raw, list):
        raise ValueError("Results must be an array")

    scheduled = {(test, i) for test in ids for i in range(repeats)}
    attempts = {}
    for entry in raw:
        test, repeat, status, score = (entry[key] for key in ("test_id", "repetition", "status", "score"))
        key = test, repeat
        if type(repeat) is not int or key not in scheduled or key in attempts:
            raise ValueError("Unexpected or duplicate attempt")
        if not isinstance(status, str) or not status:
            raise ValueError("Missing attempt status")
        if status in _MEASURED:
            if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Invalid score on a scored attempt")
        elif score is not None:
            raise ValueError("An ungraded attempt has a score")
        attempts[key] = entry

    def aggregate(selection):
        values_by_case = []
        counts = Counter()
        for test in selection:
            grades = []
            for repeat in range(repeats):
                row = attempts.get((test, repeat))
                if row is None:
                    counts["missing"] += 1
                else:
                    counts[row["status"]] += 1
                    if row["score"] is not None:
                        grades.append(row["score"])
            values_by_case.append(grades)
        scores = [mean(values) for values in values_by_case if values]
        seen = sum(map(len, values_by_case))
        expected = len(selection) * repeats
        total = sum(sum(values) for values in values_by_case)
        missing = expected - seen
        return {"scored_attempts": seen, "expected_attempts": expected,
                "coverage_pct": round(100 * seen / expected, 4),
                "capability_score": round(100 * mean(scores), 4) if scores else None,
                "complete_score_bounds": [round(100 * total / expected, 4),
                                          round(100 * (total + missing) / expected, 4)],
                "statuses": dict(sorted(counts.items()))}

    summary = aggregate(ids)
    categories = {}
    for category, _, _ in MODULES:
        selected = [test for test in ids if _CATEGORIES[test] == category]
        if selected:
            categories[category] = aggregate(selected)
    by_attempt = []
    for test, repeat in sorted(scheduled):
        row = attempts.get((test, repeat), {})
        if row.get("score") == 1:
            continue
        metrics = row.get("metrics")
        metrics = metrics if isinstance(metrics, dict) else {}
        by_attempt.append({"test_id": test, "repetition": repeat,
                           "status": row.get("status", "missing"), "score": row.get("score"),
                           "finish_reason": metrics.get("finish_reason"),
                           "completion_tokens": metrics.get("completion_tokens", row.get("completion_tokens")),
                           "compactions": metrics.get("compactions"),
                           "compaction_completion_tokens": metrics.get("compaction_completion_tokens")})
    model = manifest.get("model") or {}
    return {"run_id": run.get("id"), "run_status": run.get("status"),
            "dataset_version": manifest.get("dataset_version"), "dataset_hash": manifest.get("dataset_hash"),
            "seed": manifest.get("seed"), "repeats": repeats, "synthetic": manifest.get("synthetic"),
            "runtime_source_sha256": manifest.get("runtime_source_sha256"),
            "model": {key: model.get(key) for key in ("provider_model", "engine", "quantization", "context_window")},
            "settings": {key: manifest.get(key) for key in _SETTINGS},
            "summary": summary, "categories": categories, "attempts_below_full_credit": by_attempt}


def compare_pilot(baseline, candidate):
    """Compare only matched scored attempts, keeping coverage explicit."""
    from scripts.calibrate import _MODEL, _SETTINGS as run_settings, _setting

    old, new = diagnose(baseline), diagnose(candidate)
    valid_baselines = {
        "5.2-pilot": {"5.1"}, "5.2-pilot2": {"5.1"}, "5.2": {"5.1"}, "5.3": {"5.1", "5.2"},
        "5.4": {"5.1", "5.2", "5.3"},
        "5.5": {"5.1", "5.2", "5.3", "5.4"},
    }
    if old["dataset_version"] not in valid_baselines.get(new["dataset_version"], set()):
        raise ValueError("Expected an earlier baseline paired with a frontier run from v5.2 to v5.5")
    if old["synthetic"] is not False or new["synthetic"] is not False:
        raise ValueError("Pilot comparison requires real runs")
    before, after = [report["run"]["manifest"] for report in (baseline, candidate)]
    if not before["model"].get("provider_model") or not after["model"].get("provider_model"):
        raise ValueError("Missing model identity")
    differences = [field for field in run_settings if _setting(before, field) != _setting(after, field)]
    differences += [f"model.{field}" for field in _MODEL
                    if before["model"].get(field) != after["model"].get(field)]
    if differences:
        raise ValueError("Run settings differ: " + ", ".join(differences))
    if after.get("suite") != "frontier":
        raise ValueError("Expected a candidate run with --suite frontier")
    ids = set(after["test_ids"])
    if not ids <= set(before["test_ids"]):
        raise ValueError("The baseline does not cover the candidate selection")
    known_old = {(row["test_id"], row["repetition"]): row["score"] for row in baseline["results"]
                 if row["test_id"] in ids and row["score"] is not None}
    known_new = {(row["test_id"], row["repetition"]): row["score"] for row in candidate["results"]
                 if row["score"] is not None}
    matched = known_old.keys() & known_new.keys()
    expected = len(ids) * after["repeats"]
    by_id = {}
    for test in sorted(ids):
        keys = sorted(key for key in matched if key[0] == test)
        if keys:
            a = mean(known_old[key] for key in keys)
            b = mean(known_new[key] for key in keys)
            by_id[test] = {"baseline": round(100 * a, 4), "candidate": round(100 * b, 4),
                           "delta_points": round(100 * (b-a), 4), "matched": len(keys)}
    old_hashes, new_hashes = (report.get("runtime_source_sha256") or {} for report in (old, new))
    fingerprint_keys = set(old_hashes) | set(new_hashes)
    runtime_differences = sorted(key for key in fingerprint_keys if old_hashes.get(key) != new_hashes.get(key))
    runtime_matched = all(old_hashes.get(key) and old_hashes[key] == new_hashes.get(key)
                          for key in ("provider_openai", "scoring_runtime", "sandbox_runtime"))
    return {"matched_attempts": len(matched), "expected_attempts": expected,
            "runtime_source_differences": runtime_differences,
            "provider_scoring_sandbox_match": runtime_matched,
            "matched_coverage_pct": round(100 * len(matched) / expected, 4),
            "baseline_missing_or_unscored": expected - len(known_old),
            "candidate_missing_or_unscored": expected - len(known_new),
            "matched_baseline": round(mean(row["baseline"] for row in by_id.values()), 4) if by_id else None,
            "matched_candidate": round(mean(row["candidate"] for row in by_id.values()), 4) if by_id else None,
            "uses_edition_default_token_limits": after.get("max_tokens") is None,
            "tests": by_id}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--baseline", type=Path, help="Pair a frontier report with an earlier NOEMA baseline")
    args = parser.parse_args()
    try:
        report = json.loads(args.report.read_text(encoding="utf-8-sig"))
        diagnostic = diagnose(report)
        if args.baseline is not None:
            baseline = json.loads(args.baseline.read_text(encoding="utf-8-sig"))
            diagnostic["pilot_comparison"] = compare_pilot(baseline, report)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"{args.report}: {exc}\n")
    print(json.dumps(diagnostic, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
