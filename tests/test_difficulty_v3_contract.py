"""Release contract for the expert NOEMA-100 v5.3 catalog.

This is not a model-capability claim. It checks the authored dataset: all 100
case IDs, fully versioned prompts, deterministic private oracles, historical
v2 source preservation, and negative output fixtures without executing model
code or requiring Docker/GPU/network access.
"""

from __future__ import annotations

import ast
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path, PureWindowsPath
import sys

import pytest

from backend.core.catalog import (
    DATASET_VERSION, MODULES, PUBLIC_FIELDS, catalog_hash, generate_catalog,
    grade_case, public_case, reference_answer, source_hashes,
)


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "benchmark" / "archives" / "noema-v2.0-seed100"
FROZEN_V2_HASH = "084edc805d9dd22ce0dd2d00927a9019c99858903a9e7f6bb1069423d1306df3"
EXPECTED = {category: count for category, _, count in MODULES}


def test_historical_v2_dataset_archived_byte_exact():
    manifest = json.loads((ARCHIVE / "benchmark" / "manifest.json").read_text(encoding="utf-8"))
    separate = json.loads((ROOT / "benchmark" / "manifests" / "noema-v2.0-seed100.json").read_text(encoding="utf-8"))
    assert manifest == separate
    assert manifest["dataset_version"] == "2.0"
    assert manifest["sha256"] == FROZEN_V2_HASH
    snapshot = json.loads((ARCHIVE / "archive-integrity.json").read_text(encoding="utf-8-sig"))
    assert snapshot["dataset_hash"] == FROZEN_V2_HASH
    assert len(snapshot["files"]) == 13
    for entry in snapshot["files"]:
        path = ARCHIVE.joinpath(*PureWindowsPath(entry["path"]).parts)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], entry["path"]
    legacy_tests = json.loads((ARCHIVE / "legacy-tests-integrity.json").read_text(encoding="utf-8-sig"))
    assert len(legacy_tests) >= 50
    for item in legacy_tests:
        snapshot = ROOT.joinpath(*PureWindowsPath(item["archive"]).parts)
        assert snapshot.is_file(), item["archive"]
        assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == item["sha256"]


def test_historical_v2_dataset_can_be_recomputed_from_archived_oracles():
    """Rebuild the v2 fingerprint from archives, not today's imported v4 modules."""
    saved = json.loads((ARCHIVE / "benchmark" / "manifest.json").read_text(encoding="utf-8"))
    source_paths = {
        **{category: ARCHIVE / "benchmark" / f"{category}.py"
           for category, _, _ in MODULES},
        "sandbox_runner": ARCHIVE / "sandbox" / "runner.py",
        "catalog_assembly": ARCHIVE / "backend" / "core" / "catalog.py",
        "scoring_engine": ARCHIVE / "backend" / "core" / "scoring.py",
        "execution_engine": ARCHIVE / "backend" / "core" / "runner.py",
        "resource_serialization": ARCHIVE / "backend" / "core" / "resource_lock.py",
    }
    source_hashes_v2 = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for name, path in source_paths.items()}
    assert source_hashes_v2 == saved["grader_source_sha256"]
    cases = []
    for category, prefix, count in MODULES:
        source = source_paths[category]
        name = f"_noema_reconstruct_v2_{category}"
        spec = importlib.util.spec_from_file_location(name, source)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
            batch = module.generate(100)
            assert [c["id"] for c in batch] == [f"{prefix}{i:02d}" for i in range(1, count + 1)]
            cases.extend({field: c[field] for field in PUBLIC_FIELDS if field in c} for c in batch)
        finally:
            sys.modules.pop(name, None)
    payload = {"public_cases": cases, "grader_source_sha256": source_hashes_v2}
    digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                       separators=(",", ":")).encode()).hexdigest()
    assert digest == FROZEN_V2_HASH


def test_v5_manifest_matches_every_executable_source():
    manifest = json.loads((ROOT / "benchmark" / "manifest.json").read_text(encoding="utf-8"))
    snapshot = ROOT / "benchmark" / "manifests" / "noema-v5.3-seed100.json"
    assert manifest == json.loads(snapshot.read_text(encoding="utf-8"))
    assert DATASET_VERSION == "5.3"
    assert manifest["dataset_version"] == DATASET_VERSION
    assert manifest["sha256"] == catalog_hash(100)
    assert manifest["sha256"] != FROZEN_V2_HASH
    assert manifest["grader_source_sha256"] == source_hashes()
    assert manifest["categories"] == EXPECTED


@pytest.mark.parametrize(("version", "digest"), [
    ("2.0", FROZEN_V2_HASH),
    ("3.0", "60a98cbacee04e1a11cb26d8caa253a2adfabac2f38ceb017533735f0a3267ef"),
    ("4.0", "c0e8729c26518916ec2f0faa891ebea1e8f79d9a56cc602f6c1b51e7be8dc75e"),
    ("5.0", "8ea288b7a61305ba67e7238803c4155f5401436ba530ba9c23e331d4534c7579"),
    ("5.1", "fdc61fbbc8a83a74950e99fc847f13fc9c79c81a8d9fe11a0f13eeff3dc1bb87"),
])
def test_historical_runs_are_not_comparable_even_with_matching_seed(version, digest):
    from backend.core.scoring_runtime import compare_manifests

    archived = ROOT / "benchmark" / "manifests" / f"noema-v{version}-seed100.json"
    assert json.loads(archived.read_text(encoding="utf-8"))["sha256"] == digest
    old = {"dataset_version": version, "dataset_hash": digest,
           "seed": 100, "test_ids": [f"{prefix}{i:02d}" for _, prefix, n in MODULES
                                       for i in range(1, n + 1)], "repeats": 1}
    new = {**old, "dataset_version": DATASET_VERSION, "dataset_hash": catalog_hash(100)}
    compared = compare_manifests(old, new)
    assert compared["comparable"] is False
    assert "dataset_version" in compared["differences"]
    assert "dataset_hash" in compared["differences"]


def test_every_v5_case_changes_the_v3_prompt_and_reference():
    # SHA-256 of the UTF-8 prompt and reference from b5e94a6 (dataset v3.0).
    path = ROOT / "benchmark/archives/noema-v3.0-seed100/fingerprints.json"
    previous = json.loads(path.read_text(encoding="utf-8"))
    cases = generate_catalog(100)
    assert set(previous) == {case["id"] for case in cases}
    for case in cases:
        prompt, reference = previous[case["id"]]
        assert hashlib.sha256(case["prompt"].encode()).hexdigest() != prompt, case["id"]
        assert hashlib.sha256(reference_answer(case).encode()).hexdigest() != reference, case["id"]


def test_all_100_v5_tasks_change_the_v4_prompt_and_reference():
    from importlib import import_module

    previous = {case["id"]: case for category, _, _ in MODULES
                for case in import_module(f"benchmark.{category}").generate(100)}
    cases = generate_catalog(100)
    assert set(previous) == {case["id"] for case in cases}
    for case in cases:
        original = previous[case["id"]]
        assert case["prompt"] != original["prompt"], case["id"]
        assert reference_answer(case) != reference_answer(original), case["id"]


def test_every_v5_case_differs_from_its_archived_v2_prompt():
    old = json.loads((ARCHIVE / "public-fingerprints-seed100.json").read_text(encoding="utf-8"))
    archived = {entry["id"]: entry for entries in old.values() for entry in entries}
    cases = generate_catalog(100)
    assert len(archived) == len(cases) == 100
    for case in cases:
        public = public_case(case)
        assert case["id"] in archived
        assert public["version"] == "5.3", case["id"]
        assert public["difficulty"] in {"expert", "very_hard"}, case["id"]
        assert hashlib.sha256(public["prompt"].encode("utf-8")).hexdigest() != archived[case["id"]]["prompt_sha256"], case["id"]
        assert public["category"] == case["category"]
        assert set(public) == set(PUBLIC_FIELDS)
        assert not any(name.startswith("_") for name in public)
        assert "_oracle" not in public and "_answer" not in public
        assert public["max_tokens"] > 0 and public["timeout"] > 0
        # A challenge cannot become 'harder' merely through huge irrelevant
        # context inflation; L01..L15 already have calibrated context tiers.
        before = archived[case["id"]]["prompt_bytes"]
        if case["category"] == "long_context":
            assert len(public["prompt"].encode("utf-8")) <= before * 1.6 + 4000, case["id"]


@pytest.mark.parametrize("seed", [0, 42, 100, 2027, 99173])
def test_v5_reference_oracles_and_nontrivial_negative_baseline(seed: int):
    catalog = generate_catalog(seed)
    assert len(catalog) == 100
    assert len({c["id"] for c in catalog}) == 100
    assert Counter(c["category"] for c in catalog) == EXPECTED
    assert [c["id"] for c in catalog] == [
        f"{prefix}{n:02d}"
        for _, prefix, count in MODULES
        for n in range(1, count + 1)
    ]
    for case in catalog:
        assert case["version"] == "5.3", (seed, case["id"])
        reference = reference_answer(case)
        assert isinstance(reference, str) and reference.strip(), (seed, case["id"])
        if case["category"] in {"programming", "debugging"}:
            tree = ast.parse(reference)
            assert any(isinstance(node, ast.FunctionDef) and node.name == "solve"
                       for node in tree.body), (seed, case["id"])
            # Never execute untrusted code outside Docker: source parsing only.
        else:
            correct = grade_case(case, reference)
            assert correct["status"] == "graded", (seed, case["id"], correct)
            assert correct["score"] == pytest.approx(1.0), (seed, case["id"], correct)
            wrong = grade_case(case, "NOEMA_INCORRECT_OUTPUT_V5")
            assert wrong["score"] is not None and wrong["score"] < 1, (seed, case["id"], wrong)


def test_seeded_v5_public_data_changes_with_seed():
    first = generate_catalog(100)
    second = generate_catalog(101)
    assert [entry["id"] for entry in first] == [entry["id"] for entry in second]
    changed = 0
    for a, b in zip(first, second):
        if a["category"] in {"programming", "debugging"}:
            # A coding specification can correctly remain fixed while the
            # hidden evaluation instances vary by seed. Validate the hidden
            # private corpus rather than demanding meaningless prompt churn.
            key = "_tests" if a["category"] == "programming" else "_hidden_tests"
            assert a[key] != b[key], a["id"]
        else:
            assert public_case(a)["prompt"] != public_case(b)["prompt"], a["id"]
        changed += 1
    assert changed == 100
    assert catalog_hash(100) != catalog_hash(101)


@pytest.mark.parametrize("seed", [100, 2027])
def test_v52_debugging_batches_fit_the_sandbox_and_expose_each_journal_fault(seed):
    from benchmark.v52 import debugging

    def compact(data):
        return json.dumps(data, ensure_ascii=False, separators=(",", ":"))

    for case in debugging.generate(seed):
        for start in range(0, len(case["_hidden_tests"]), 5):
            batch = case["_hidden_tests"][start:start + 5]
            expected = case["_hidden_expected"][start:start + 5]
            assert len(compact({"tests": batch}).encode()) <= 65536, case["id"]
            assert len(compact(expected).encode()) <= 65536, case["id"]

        payload = compact({"tests": case["_hidden_tests"]})
        for mutant in case["_negative_mutants"]:
            authored_code = {}
            exec(mutant, authored_code)
            assert json.loads(authored_code["solve"](payload)) != case["_hidden_expected"], case["id"]
