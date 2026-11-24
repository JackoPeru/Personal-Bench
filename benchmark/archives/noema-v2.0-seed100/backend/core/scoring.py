"""Transparent score aggregation, coverage and configuration-aware comparisons."""

from __future__ import annotations

from collections import defaultdict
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
        scores = [float(e["score"]) for e in entries if e["score"] is not None and e["status"] in ("graded", "wrong", "invalid")]
        per_test[test_id] = {**_statistics(scores), "expected": repeats, "recorded": len(entries), "category": categories.get(test_id)}
        if scores:
            avg = statistics.mean(scores)
            by_category[categories[test_id]].append(avg)
            all_grades.append(avg)
    category_stats = {cat: {**_statistics(by_category.get(cat, [])), "score": round(100 * statistics.mean(by_category[cat]), 4) if by_category.get(cat) else None,
                           "expected": sum(categories.get(test_id) == cat for test_id in tests)}
                      for cat, _, _ in MODULES}
    reliability_rows = [item for item in valid_results if categories.get(item["test_id"]) == "reliability"]
    briers = [value for item in reliability_rows if (value := _brier_from_result(item)) is not None]
    calibration = {
        "mean_brier": round(statistics.mean(briers), 8) if briers else None,
        "calibrated_samples": len(briers),
        "reliability_attempts": len(reliability_rows),
        "note": "Graded F01-F10 answerability Brier loss; lower is better. Invalid/missing values are excluded.",
    }
    category_stats["reliability"]["mean_brier"] = calibration["mean_brier"]
    category_stats["reliability"]["calibrated_samples"] = len(briers)
    graded = sum(len([e for e in entries if e["score"] is not None and e["status"] in ("graded", "wrong", "invalid")]) for entries in by_test.values())
    scores = [e["score"] for e in valid_results if e["score"] is not None and e["status"] in ("graded", "wrong", "invalid")]
    full = (graded == expected and expected > 0 and len(tests) == 100
            and len(set(tests)) == 100 and unexpected_results == 0
            and not manifest.get("synthetic", False))
    capability = 100 * statistics.mean(all_grades) if all_grades else None
    def specialty(cats: tuple[str, ...]) -> float | None:
        relevant = [score for test_id, data in per_test.items() if data["mean"] is not None and data["category"] in cats for score in [data["mean"]]]
        return round(100 * statistics.mean(relevant), 4) if relevant else None
    return {
        "capability_score": round(capability, 4) if capability is not None else None,
        "capability_official": full,
        "coverage": round(graded / expected, 6) if expected else 0,
        "coverage_pct": round(100 * graded / expected, 3) if expected else 0,
        "graded": graded, "expected": expected, "recorded": len(valid_results), "unexpected_records": unexpected_results,
        "reliability_score": specialty(("reliability", "instruction_following")),
        "calibration": calibration,
        "coding_score": specialty(("programming", "debugging")),
        "agentic_score": specialty(("agentic",)),
        "performance_score": None,  # not inferred from capability; separate instrumented suite
        "categories": category_stats,
        "tests": per_test,
        "repetition_stats": _statistics([float(v) for v in scores]),
        "errors": dict(errors),
    }


COMPARISON_FIELDS = ("dataset_version", "dataset_hash", "sandbox_image_id", "seed", "test_ids", "repeats", "temperature", "max_tokens", "timeout", "tool_protocol")


def compare_manifests(a: dict, b: dict) -> dict:
    differences = {key: {"a": a.get(key), "b": b.get(key)} for key in COMPARISON_FIELDS if a.get(key) != b.get(key)}
    hardware_differences = {key: {"a": a.get("model", {}).get(key), "b": b.get("model", {}).get(key)}
                            for key in ("engine", "quantization", "hardware", "context_window")
                            if a.get("model", {}).get(key) != b.get("model", {}).get(key)}
    return {"comparable": not bool(differences or hardware_differences), "differences": differences, "environment_differences": hardware_differences,
            "note": "Different engine, precision or hardware may change latency and timeouts; performance scores require controlled conditions." if hardware_differences else ""}
