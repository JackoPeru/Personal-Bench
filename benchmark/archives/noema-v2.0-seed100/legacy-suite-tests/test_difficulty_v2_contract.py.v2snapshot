"""Release-wide invariants for the hard NOEMA-100 dataset v2.0.

No real provider, Docker daemon, submitted-code execution, GPU or production
data is accessed. Coding references are only parsed, never executed here.
"""

from __future__ import annotations

import ast
import json
from collections import Counter

import pytest

from backend.core.catalog import (
    DATASET_VERSION, MODULES, PUBLIC_FIELDS, catalog_hash,
    generate_catalog, grade_case, public_case, reference_answer,
    source_hashes,
)


EXPECTED_CATEGORIES = {
    "reasoning": 20,
    "programming": 20,
    "debugging": 15,
    "agentic": 15,
    "long_context": 15,
    "reliability": 10,
    "instruction_following": 5,
}


def test_major_version_and_frozen_manifest_match_sources():
    from pathlib import Path

    assert DATASET_VERSION == "2.0"
    manifest = json.loads(
        (Path(__file__).resolve().parents[1] / "benchmark/manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["dataset_version"] == DATASET_VERSION
    assert manifest["sha256"] == catalog_hash(100)
    assert manifest["grader_source_sha256"] == source_hashes()
    assert manifest["categories"] == EXPECTED_CATEGORIES


@pytest.mark.parametrize("seed", [0, 42, 100, 2027])
def test_all_100_are_unique_public_deterministic_and_graded(seed):
    batch = generate_catalog(seed)
    assert len(batch) == 100
    assert len({case["id"] for case in batch}) == 100
    assert Counter(case["category"] for case in batch) == EXPECTED_CATEGORIES
    assert [case["id"] for case in batch] == [
        f"{prefix}{i:02d}"
        for _, prefix, count in MODULES
        for i in range(1, count + 1)
    ]
    for case in batch:
        public = public_case(case)
        assert set(public) == set(PUBLIC_FIELDS)
        assert not any(key.startswith("_") for key in public)
        assert isinstance(public["prompt"], str) and len(public["prompt"]) > 150
        assert public["version"] not in ("1.0", "1.1", "1.2", "1.3") or (
            case["category"] != "long_context"
            and public["version"] in ("1.3",)
        )
        assert public["difficulty"] in {"hard", "expert"}
        assert public["max_tokens"] > 0
        assert public["timeout"] > 0
        assert case == next(c for c in generate_catalog(seed) if c["id"] == case["id"])
        if case["category"] in {"programming", "debugging"}:
            # Trusted reference is *parsed*, not executed outside the sandbox.
            source = reference_answer(case)
            module = ast.parse(source)
            assert any(
                isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                and item.name == "solve"
                for item in module.body
            ), case["id"]
        else:
            reference = reference_answer(case)
            result = grade_case(case, reference)
            assert result["status"] == "graded", (case["id"], seed, result)
            assert result["score"] == pytest.approx(1.0), (case["id"], seed, result)
            # Never give full credit for empty/constant/no-answer shortcuts.
            invalid = grade_case(case, "NOEMA_INVALID_SENTINEL_3A61")
            assert invalid["score"] is not None and invalid["score"] < 1, (
                case["id"], seed, invalid
            )


def test_hardness_is_not_a_rename_of_old_cases():
    """Each authored case must have a new per-case version, not just metadata."""
    batch = generate_catalog(100)
    old = {
        "reasoning": {"1.2"},
        "programming": {"1.0", "1.2"},
        "debugging": {"1.1"},
        "agentic": {"1.2"},
        "long_context": {"1.3"},
        "reliability": {"1.2"},
        "instruction_following": {"1.0"},
    }
    for case in batch:
        assert case["version"] not in old[case["category"]], case["id"]
