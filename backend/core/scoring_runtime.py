"""Transparent score aggregation, coverage and configuration-aware comparisons."""

from __future__ import annotations

from collections import defaultdict
from collections import Counter
import math
import re
import statistics
from typing import Any

from backend.core.catalog import MODULES


_BRIER_RE = re.compile(r"(?:^|;\s*)brier=([0-9]+(?:\.[0-9]+)?)\s*(?=;|$)")


def _brier_from_result(entry: dict) -> float | None:
    """Parse grader-produced calibration diagnostics for valid scored F trials."""
    if entry.get("status") not in {"graded", "wrong"} or entry.get("score") is None:
        return None
    details = entry.get("details", {})
    if isinstance(details, dict):
        details = details.get("details", "")
    if not isinstance(details, str):
        return None
    match = _BRIER_RE.search(details)
    if not match:
        return None
    value = float(match.group(1))
    return value if math.isfinite(value) and 0 <= value <= 1 else None


def _statistics(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "median": None, "stdev": None, "minimum": None, "maximum": None, "success_rate": None, "count": 0}
    return {
        "mean": round(statistics.mean(values), 6),
        "median": round(statistics.median(values), 6),
        "stdev": round(statistics.stdev(values), 6) if len(values) > 1 else 0.0,
        "minimum": min(values), "maximum": max(values),
        "success_rate": round(sum(s >= 0.999999 for s in values) / len(values), 6), "count": len(values),
    }


# Runtime provenance v2. Historical two/three-key manifests remain readable,
# but cannot attest the active provider adapter AND sandbox implementation.
_RUNTIME_HASH_KEYS = ("scoring_runtime", "runner_runtime", "provider_openai", "sandbox_runtime")
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_SCORED_STATUSES = frozenset(("graded", "wrong", "invalid"))


def _finite_scored_value(entry: dict) -> float | None:
    """Best-effort legacy numeric score; never propagate NaN/Infinity."""
    if entry.get("status") not in _SCORED_STATUSES or entry.get("score") is None:
        return None
    try:
        value = float(entry["score"])
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _valid_scored_value(entry: dict) -> float | None:
    value = _finite_scored_value(entry)
    return value if value is not None and 0 <= value <= 1 else None


def runtime_provenance_attested(manifest: dict) -> bool:
    """Whether the run records both executable runtime source fingerprints.

    Old manifests are still readable, but their execution code cannot be
    reconstructed from the frozen dataset hash alone.
    """
    fingerprints = manifest.get("runtime_source_sha256")
    return (isinstance(fingerprints, dict)
            and set(fingerprints) == set(_RUNTIME_HASH_KEYS)
            and all(isinstance(fingerprints.get(key), str)
                    and _SHA256_RE.fullmatch(fingerprints[key])
                    for key in _RUNTIME_HASH_KEYS))


def _compaction_totals(rows: list[dict]) -> dict:
    """Include paid work on failed trials, without counting duplicate results."""
    totals = {"count": 0, "prompt_tokens": 0, "completion_tokens": 0, "duration": 0.0}
    for row in rows:
        metrics = row.get("metrics")
        if not isinstance(metrics, dict):
            continue
        for key in ("count", "prompt_tokens", "completion_tokens"):
            value = metrics.get("compactions" if key == "count" else f"compaction_{key}")
            if type(value) is int and value >= 0:
                totals[key] += value
        seconds = metrics.get("compaction_duration")
        if type(seconds) in (float, int) and 0 <= seconds < math.inf:
            totals["duration"] += seconds
    return totals


def summarize(manifest: dict, results: list[dict]) -> dict:
    tests = manifest.get("test_ids", [])
    repeats = int(manifest.get("repeats", 1))
    expected = len(tests) * repeats
    scheduled = set(tests)
    seen_keys = set()
    valid_results = []
    for item in results:
        key = (item.get("test_id"), item.get("repetition"))
        if item.get("test_id") in scheduled and isinstance(item.get("repetition"), int) and 0 <= item["repetition"] < repeats and key not in seen_keys:
            valid_results.append(item)
            seen_keys.add(key)
    unexpected_results = len(results) - len(valid_results)
    # Corrupt grades cannot qualify for official scoring. Preserve finite
    # legacy scores for descriptive capability calculations where possible,
    # but never include them in supported-only averages or evaluations.
    invalid_score_keys = {
        id(e) for e in valid_results
        if e.get("status") in _SCORED_STATUSES and e.get("score") is not None
        and _valid_scored_value(e) is None
    }
    categories = {f"{p}{i:02d}": c for c, p, count in MODULES for i in range(1, count + 1)}
    by_test: dict[str, list[dict]] = defaultdict(list)
    by_category: dict[str, list[float]] = defaultdict(list)
    errors: dict[str, int] = defaultdict(int)
    for entry in valid_results:
        by_test[entry["test_id"]].append(entry)
        if entry["status"] not in {"graded", "wrong", "invalid"}:
            errors[entry["status"]] += 1
    per_test = {}
    all_grades: list[float] = []
    for test_id in tests:
        entries = by_test[test_id]
        scores = [value for e in entries if (value := _finite_scored_value(e)) is not None]
        per_test[test_id] = {**_statistics(scores), "expected": repeats, "recorded": len(entries), "category": categories.get(test_id)}
        if scores:
            avg = statistics.mean(scores)
            by_category[categories[test_id]].append(avg)
            all_grades.append(avg)
    category_stats = {cat: {**_statistics(by_category.get(cat, [])), "score": round(100 * statistics.mean(by_category[cat]), 4) if by_category.get(cat) else None,
                           "expected": sum(categories.get(test_id) == cat for test_id in tests)}
                      for cat, _, _ in MODULES}
    reliability_rows = [item for item in valid_results if categories.get(item["test_id"]) == "reliability"]
    briers = [value for item in reliability_rows if id(item) not in invalid_score_keys
              and (value := _brier_from_result(item)) is not None]
    calibration = {
        "mean_brier": round(statistics.mean(briers), 8) if briers else None,
        "calibrated_samples": len(briers),
        "reliability_attempts": len(reliability_rows),
        "note": "Graded F01-F10 answerability Brier loss; lower is better. Invalid/missing values are excluded.",
    }
    category_stats["reliability"]["mean_brier"] = calibration["mean_brier"]
    category_stats["reliability"]["calibrated_samples"] = len(briers)
    graded = sum(len([e for e in entries if e["score"] is not None and e["status"] in ("graded", "wrong", "invalid")]) for entries in by_test.values())
    scores = [value for e in valid_results if (value := _finite_scored_value(e)) is not None]
    full = (graded == expected and not invalid_score_keys and expected > 0 and len(tests) == 100
            and len(set(tests)) == 100 and unexpected_results == 0
            and not manifest.get("synthetic", False))
    capability = 100 * statistics.mean(all_grades) if all_grades else None
    # Orthogonal to the original stored capability_score: infrastructure
    # failures and unsupported tests must not be counted as zero. A malformed
    # response is visibly classified as format rather than silently graded.
    def reason(entry: dict) -> str:
        if id(entry) in invalid_score_keys:
            return "invalid_grade_score"
        status = str(entry.get("status", "missing"))
        if status == "unsupported":
            details = entry.get("details", {})
            detail_text = str(details.get("details", "")) if isinstance(details, dict) else str(details)
            if "context" in detail_text.lower() or "token" in detail_text.lower():
                return "context"
            return "unsupported"
        if status == "invalid":
            return "format"
        if status in ("graded", "wrong", "truncated", "timeout", "provider_error",
                      "benchmark_error"):
            return status
        return status

    reasons = Counter(reason(e) for e in valid_results)
    missing = max(0, expected - len(valid_results))
    if missing:
        reasons["missing"] += missing
    evaluated_rows = [e for e in valid_results if _valid_scored_value(e) is not None]
    supported_count = max(0, expected - reasons["unsupported"] - reasons["context"])
    supported_by_test: dict[str, list[float]] = defaultdict(list)
    for entry in evaluated_rows:
        supported_by_test[entry["test_id"]].append(float(entry["score"]))
    supported_means = [statistics.mean(v) for v in supported_by_test.values() if v]
    supported_score = (round(100 * statistics.mean(supported_means), 4)
                       if supported_means else None)
    category_breakdown = {}
    for cat, _, _ in MODULES:
        category_ids = [t for t in tests if categories.get(t) == cat]
        matching = [e for e in valid_results if categories.get(e["test_id"]) == cat]
        bucket = Counter(reason(e) for e in matching)
        category_expected = len(category_ids) * repeats
        bucket["missing"] += max(0, category_expected - len(matching))
        counts = {k: int(bucket.get(k, 0)) for k in (
            "graded", "wrong", "truncated", "timeout", "unsupported",
            "context", "format", "provider_error", "benchmark_error", "missing",
            "invalid_grade_score"
        )}
        counts["evaluated"] = sum(_valid_scored_value(e) is not None for e in matching)
        counts["supported"] = max(0, category_expected - counts["unsupported"] - counts["context"])
        counts["expected"] = category_expected
        counts["recorded"] = len(matching)
        category_breakdown[cat] = counts
        category_stats[cat]["breakdown"] = counts
    not_official = []
    if manifest.get("synthetic"):
        not_official.append("synthetic")
    if len(tests) != 100:
        not_official.append("subset_not_full_100")
    if graded != expected or unexpected_results:
        not_official.append("incomplete_coverage")
    if invalid_score_keys:
        not_official.append("invalid_grade_score")
    if reasons["unsupported"]:
        not_official.append("docker_or_provider_unsupported")
    if reasons["context"]:
        not_official.append("context")
    if reasons["truncated"]:
        not_official.append("truncated")
    if reasons["timeout"]:
        not_official.append("timeout")
    if reasons["provider_error"]:
        not_official.append("provider_error")
    def specialty(cats: tuple[str, ...]) -> float | None:
        relevant = [score for test_id, data in per_test.items() if data["mean"] is not None and data["category"] in cats for score in [data["mean"]]]
        return round(100 * statistics.mean(relevant), 4) if relevant else None
    return {
        "capability_score": round(capability, 4) if capability is not None else None,
        "capability_score_supported": supported_score,
        "evaluated": len(evaluated_rows),
        "supported": supported_count,
        "supported_coverage": round(len(evaluated_rows) / supported_count, 6) if supported_count else 0.0,
        "coverage_reason": dict(sorted(reasons.items())),
        "category_breakdown": category_breakdown,
        "capability_official_reasons": not_official,
        # Full coverage alone does not establish comparable execution code.
        # Pairwise comparability also requires compare_manifests().
        "ranking_comparable": full and runtime_provenance_attested(manifest),
        "capability_official": full,
        "coverage": round(graded / expected, 6) if expected else 0,
        "coverage_pct": round(100 * graded / expected, 3) if expected else 0,
        "graded": graded, "expected": expected, "recorded": len(valid_results), "unexpected_records": unexpected_results,
        "reliability_score": specialty(("reliability", "instruction_following")),
        "calibration": calibration,
        "coding_score": specialty(("programming", "debugging")),
        "agentic_score": specialty(("agentic",)),
        "performance_score": None,  # not inferred from capability; separate instrumented suite
        "compaction": _compaction_totals(valid_results),
        "categories": category_stats,
        "tests": per_test,
        "repetition_stats": _statistics([float(v) for v in scores]),
        "errors": dict(errors),
    }


COMPARISON_FIELDS = ("dataset_version", "dataset_hash", "sandbox_image_id", "seed", "test_ids", "repeats",
                     "temperature", "max_tokens", "timeout", "tool_protocol", "timeout_multiplier",
                     "reasoning_effort", "enable_thinking", "top_p", "top_k", "min_p",
                     "send_seed", "auto_compact", "runtime_source_sha256")


def compare_manifests(a: dict, b: dict) -> dict:
    legacy_defaults = {"timeout_multiplier": 1.0, "reasoning_effort": "none", "auto_compact": False}
    def normalized(manifest: dict, key: str):
        if key == "send_seed":
            # The model identity is the experimental variable, but opt-in
            # request seeding is a behavioral control: do not silently rank
            # seeded and unseeded provider calls in the same cohort.
            model = manifest.get("model")
            return bool(model.get("send_seed", False)) if isinstance(model, dict) else False
        return manifest.get(key, legacy_defaults.get(key)) if manifest.get(key) is not None else legacy_defaults.get(key)
    differences = {key: {"a": normalized(a, key), "b": normalized(b, key)}
                   for key in COMPARISON_FIELDS if normalized(a, key) != normalized(b, key)}
    unknown_runtime = not (runtime_provenance_attested(a) and runtime_provenance_attested(b))
    hardware_differences = {key: {"a": a.get("model", {}).get(key), "b": b.get("model", {}).get(key)}
                            for key in ("engine", "quantization", "hardware", "context_window")
                            if a.get("model", {}).get(key) != b.get("model", {}).get(key)}
    notes = []
    if unknown_runtime:
        notes.append("unknown_runtime: at least one run lacks attested scoring/execution runtime fingerprints.")
    if hardware_differences:
        notes.append("Different engine, precision or hardware may change latency and timeouts; performance scores require controlled conditions.")
    return {"comparable": not bool(differences or hardware_differences or unknown_runtime),
            "differences": differences, "environment_differences": hardware_differences,
            "reason_codes": ["unknown_runtime"] if unknown_runtime else [],
            "note": " ".join(notes)}
