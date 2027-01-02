"""Measure cross-edition difficulty on matched full NOEMA JSON reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

from backend.core.catalog import MODULES
from backend.core.scoring_runtime import summarize


_IDS = {f"{prefix}{i:02d}" for _, prefix, count in MODULES for i in range(1, count + 1)}
_SETTINGS = (
    "seed", "repeats", "temperature", "max_tokens", "timeout", "timeout_multiplier",
    "auto_compact", "reasoning_effort", "enable_thinking", "top_p", "top_k", "min_p",
    "tool_protocol", "sandbox_image_id",
)
_MODEL = ("provider_model", "base_url", "engine", "quantization", "context_window", "hardware", "send_seed")


def _complete(report: dict[str, Any]) -> tuple[dict, dict]:
    if not isinstance(report, dict) or report.get("software") != "NOEMA-100":
        raise ValueError("Expected a NOEMA-100 JSON report")
    run, rows = report.get("run"), report.get("results")
    if not isinstance(run, dict) or run.get("status") != "completed" or not isinstance(rows, list):
        raise ValueError("Report must contain one completed run and its results")
    manifest = run.get("manifest")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("model"), dict):
        raise ValueError("Report is missing the model and run manifest")
    model = manifest["model"]
    if (manifest.get("synthetic") is not False or not model.get("provider_model")
            or not isinstance(model.get("base_url"), str)
            or not model["base_url"].startswith(("http://", "https://"))):
        raise ValueError("Calibration requires a real provider run")
    tests, repeats = manifest.get("test_ids"), manifest.get("repeats")
    if (not isinstance(tests, list) or not all(isinstance(item, str) for item in tests)
            or len(tests) != 100 or set(tests) != _IDS or type(repeats) is not int or not 1 <= repeats <= 50):
        raise ValueError("Calibration requires all 100 NOEMA IDs and a valid repeat count")
    digest = manifest.get("dataset_hash")
    if not isinstance(digest, str) or re.fullmatch(r"[a-f0-9]{64}", digest) is None:
        raise ValueError("Missing or invalid dataset hash")
    if type(manifest.get("seed")) is not int:
        raise ValueError("Missing or invalid dataset seed")
    if any(not isinstance(row, dict) or type(row.get("repetition")) is not int for row in rows):
        raise ValueError("Malformed attempt rows")
    summary = summarize(manifest, rows)
    if not summary["capability_official"] or summary["coverage"] != 1:
        raise ValueError("Calibration requires complete scored attempts with no duplicates")
    return manifest, summary


def _setting(manifest: dict, key: str):
    # Older reports predate the compaction switch. The runtime treats that
    # absence as disabled, so they can be paired with an explicit false.
    return manifest.get(key, False if key == "auto_compact" else None)


def measure_pair(baseline: dict, candidate: dict) -> dict:
    before, old = _complete(baseline)
    after, new = _complete(candidate)
    valid_baselines = {
        "5.1": ("4.0", "5.0"),
        "5.2": ("4.0", "5.0", "5.1"),
        "5.3": ("4.0", "5.0", "5.1", "5.2"),
        "5.4": ("4.0", "5.0", "5.1", "5.2", "5.3"),
        "5.5": ("4.0", "5.0", "5.1", "5.2", "5.3", "5.4"),
    }
    if before.get("dataset_version") not in valid_baselines.get(after.get("dataset_version"), ()):
        raise ValueError("Pair an earlier full edition with a candidate from v5.1 to v5.5")
    if before["dataset_hash"] == after["dataset_hash"]:
        raise ValueError("The pair must record distinct dataset hashes")
    differences = [key for key in _SETTINGS if _setting(before, key) != _setting(after, key)]
    differences.extend(f"model.{key}" for key in _MODEL
                       if before["model"].get(key) != after["model"].get(key))
    if differences:
        raise ValueError("Run settings differ: " + ", ".join(differences))

    def delta(a, b):
        return {"baseline": a, "candidate": b, "delta_points": round(b - a, 4)}

    scores = delta(old["capability_score"], new["capability_score"])
    v4_target_applies = before["dataset_version"] == "4.0" and 90 <= scores["baseline"] <= 95
    target_applies = v4_target_applies or (before["dataset_version"] in {"5.1", "5.2", "5.3", "5.4"}
                                          and scores["baseline"] >= 90)
    return {
        "provider_model": after["model"]["provider_model"],
        "seed": after["seed"], "repeats": after["repeats"],
        "versions": [before["dataset_version"], after["dataset_version"]],
        "dataset_hashes": [before["dataset_hash"], after["dataset_hash"]],
        "edition_default_token_limit": after.get("max_tokens") is None,
        "edition_default_timeout": after.get("timeout") is None,
        "capability": scores,
        "categories": {category: delta(old["categories"][category]["score"], new["categories"][category]["score"])
                       for category, _, _ in MODULES},
        "v4_target_applies": v4_target_applies,
        "target_applies": target_applies,
        "within_40_to_45": 40 <= scores["candidate"] <= 45 if target_applies else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, action="append", required=True, metavar=("BASELINE", "CANDIDATE"),
                        type=Path, help="NOEMA JSON report paths in baseline, candidate order")
    args = parser.parse_args()
    pairs = []
    for left, right in args.pair:
        try:
            baseline, candidate = [json.loads(path.read_text(encoding="utf-8-sig")) for path in (left, right)]
            pairs.append(measure_pair(baseline, candidate))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            parser.exit(2, f"{left} / {right}: {exc}\n")
    print(json.dumps({"pairs": pairs, "eligible_v4_pairs": sum(item["v4_target_applies"] for item in pairs),
                      "eligible_pairs": sum(item["target_applies"] for item in pairs),
                      "pairs_in_target": sum(item["within_40_to_45"] is True for item in pairs)}, indent=2))


if __name__ == "__main__":
    main()
