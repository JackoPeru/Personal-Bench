"""Versioned, deterministic test catalog with a strict public/private boundary."""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from typing import Any

DATASET_VERSION = "5.5"
_PILOT_IDS = {
    "reasoning": ("R01", "R02", "R03", "R04", "R05", "R09", "R10", "R11"),
    "programming": ("P01", "P02", "P03", "P04"),
    "debugging": ("D08",),
    "agentic": ("A03",),
    "long_context": ("L11",),
    "reliability": ("F05",),
    "instruction_following": ("I01",),
}
_FIRST_PILOT_IDS = {"reasoning": tuple(f"R{i:02d}" for i in range(1, 9)),
                    "programming": _PILOT_IDS["programming"]}
_V51_MODULES = frozenset({"reasoning", "programming", "debugging"})
_V5_MODULES = frozenset({"reasoning", "programming", "debugging", "agentic", "reliability", "instruction_following"})
MODULES = (
    ("reasoning", "R", 20),
    ("programming", "P", 20),
    ("debugging", "D", 15),
    ("agentic", "A", 15),
    ("long_context", "L", 15),
    ("reliability", "F", 10),
    ("instruction_following", "I", 5),
)
PUBLIC_FIELDS = ("id", "title", "category", "difficulty", "version", "seed", "prompt", "max_tokens", "timeout", "metadata")
CATALOG_FIELDS = ("id", "title", "category", "difficulty", "version", "seed", "max_tokens", "timeout", "metadata")
_JSON_OUTPUT_CATEGORIES = frozenset({"reasoning", "agentic", "long_context", "reliability", "instruction_following"})
_MAX_JSON_RESPONSE_BYTES = 1_048_576
_MAX_JSON_DEPTH = 250


def _json_output_limit_violation(response: str) -> str | None:
    """Reject model-controlled resource exhaustion before JSON graders run.

    Count JSON brackets only outside quoted strings. An arbitrary user/model
    response must never be able to turn the grader's JSON RecursionError into
    a benchmark infrastructure failure and thereby evade an objectively bad
    score. The 250-level limit is well above every legitimate NOEMA answer.
    """
    if len(response.encode("utf-8", errors="replace")) > _MAX_JSON_RESPONSE_BYTES:
        return "Model JSON response exceeded size limit"
    depth = 0
    quoted = False
    escaped = False
    for char in response:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "[{":
            depth += 1
            if depth > _MAX_JSON_DEPTH:
                return "Model JSON response exceeded nesting depth limit"
        elif char in "]}" and depth > 0:
            depth -= 1
    return None


def _module(category: str, version: str, test_id: str | None = None):
    if version == "5.5":
        return import_module(f"benchmark.v55.{category}")
    if version == "5.4":
        return import_module(f"benchmark.v54.{category}")
    if version == "5.3":
        return import_module(f"benchmark.v53.{category}")
    if version == "5.2":
        return import_module(f"benchmark.v52.{category}")
    if version in ("5.2-pilot", "5.2-pilot2"):
        ids = _FIRST_PILOT_IDS if version == "5.2-pilot" else _PILOT_IDS
        if test_id is not None and test_id in ids.get(category, ()):
            return import_module(f"benchmark.frontier.{category}")
        version = "5.1"
    if version == "5.1" and category in _V51_MODULES:
        return import_module(f"benchmark.v51.{category}")
    if version in ("5.0", "5.1") and category in _V5_MODULES:
        return import_module(f"benchmark.v5.{category}")
    return import_module(f"benchmark.{category}")


@lru_cache(maxsize=12)
def generate_catalog(seed: int = 100) -> tuple[dict[str, Any], ...]:
    tests: list[dict[str, Any]] = []
    for category, prefix, count in MODULES:
        module = _module(category, DATASET_VERSION)
        batch = module.generate(seed)
        expected = [f"{prefix}{i:02d}" for i in range(1, count + 1)]
        actual = [t["id"] for t in batch]
        if actual != expected:
            raise ValueError(f"{category}: expected {expected}, got {actual}")
        for test in batch:
            if test.get("category") != category:
                raise ValueError(f"Incorrect category for {test['id']}")
            if test.get("version") != DATASET_VERSION:
                raise ValueError(f"{test['id']} does not belong to dataset {DATASET_VERSION}")
            if not isinstance(test.get("prompt"), str) or not test["prompt"].strip():
                raise ValueError(f"Missing prompt for {test['id']}")
            grader = _module(category, DATASET_VERSION, test["id"])
            if not callable(getattr(grader, "grade", None)) or not callable(getattr(grader, "reference", None)):
                raise ValueError(f"Missing oracle for {test['id']}")
            if any(k not in test for k in PUBLIC_FIELDS):
                raise ValueError(f"Incomplete metadata for {test['id']}")
            if not all(isinstance(k, str) for k in test):
                raise ValueError(f"Unexpected field type for {test['id']}")
            tests.append(test)
    if len(tests) != 100 or len({t["id"] for t in tests}) != 100:
        raise ValueError("NOEMA dataset must have exactly 100 unique tests")
    return tuple(tests)


def public_case(case: dict[str, Any], include_prompt: bool = True) -> dict[str, Any]:
    """Allowlist is intentional: new hidden oracle keys cannot accidentally leak."""
    fields = PUBLIC_FIELDS if include_prompt else CATALOG_FIELDS
    return {key: case[key] for key in fields if key in case}


def catalog_hash(seed: int = 100) -> str:
    payload = {"public_cases": [public_case(c) for c in generate_catalog(seed)],
               "grader_source_sha256": source_hashes()}
    return sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def source_hashes() -> dict[str, str]:
    """Fingerprint executable oracles as well as prompts; a grader edit changes the dataset hash."""
    result = {}
    for category, _, _ in MODULES:
        path = import_module(f"benchmark.{category}").__file__
        if not path:
            raise ValueError(f"Cannot fingerprint {category}")
        with open(path, "rb") as file:
            result[category] = sha256(file.read()).hexdigest()
        for version, suffix, categories in (
            ("5.0", "v5", _V5_MODULES), ("5.1", "v51", _V51_MODULES),
            ("5.2", "v52", None), ("5.3", "v53", None), ("5.4", "v54", None), ("5.5", "v55", None),
        ):
            if categories is None or category in categories:
                source = _module(category, version).__file__
                if not source:
                    raise ValueError(f"Cannot fingerprint {version} {category}")
                result[f"{category}_{suffix}"] = sha256(Path(source).read_bytes()).hexdigest()
        if category in _PILOT_IDS:
            pilot_module = import_module(f"benchmark.frontier.{category}")
            source = pilot_module.__file__
            if not source:
                raise ValueError(f"Cannot fingerprint pilot {category}")
            result[f"{category}_frontier"] = sha256(Path(source).read_bytes()).hexdigest()
    sandbox_source = Path(__file__).resolve().parents[2] / "sandbox" / "runner.py"
    if sandbox_source.is_file():
        result["sandbox_runner"] = sha256(sandbox_source.read_bytes()).hexdigest()
    sandbox_runtime = sandbox_source.with_name("runner_runtime.py")
    if sandbox_runtime.is_file():
        result["sandbox_runtime"] = sha256(sandbox_runtime.read_bytes()).hexdigest()
    for key, source in {
        "catalog_assembly": Path(__file__),
        "scoring_engine": Path(__file__).with_name("scoring.py"),
        "execution_engine": Path(__file__).with_name("runner.py"),
        "resource_serialization": Path(__file__).with_name("resource_lock.py"),
        "v52_common": Path(import_module("benchmark.v52.common").__file__),
        "v53_common": Path(import_module("benchmark.v53.common").__file__),
        "v54_common": Path(import_module("benchmark.v54.common").__file__),
        "v55_common": Path(import_module("benchmark.v55.common").__file__),
        "v55_decisions": Path(import_module("benchmark.v55.decisions").__file__),
    }.items():
        result[key] = sha256(source.read_bytes()).hexdigest()
    return result


def test_by_id(test_id: str, seed: int = 100) -> dict[str, Any]:
    for case in generate_catalog(seed):
        if case["id"] == test_id:
            return case
    raise KeyError(f"Unknown test ID: {test_id}")


def case_module(case: dict[str, Any]):
    return _module(case["category"], case.get("version", DATASET_VERSION), case.get("id"))


def grade_case(case: dict[str, Any], response: str) -> dict[str, Any]:
    category = case["category"]
    if category not in {c for c, _, _ in MODULES}:
        return {"score": None, "status": "benchmark_error", "details": "Unknown category"}
    if category in _JSON_OUTPUT_CATEGORIES and isinstance(response, str):
        violation = _json_output_limit_violation(response)
        if violation:
            return {"score": 0.0, "status": "invalid", "details": violation}
    try:
        output = case_module(case).grade(case, response)
        score, status = output.get("score"), output.get("status", "graded")
        # Invalid model output is an objectively evaluated failure. Preserve its
        # distinct status while recording a zero (unlike unsupported/benchmark errors).
        if status == "invalid" and score is None:
            score = 0.0
        if status in {"unsupported", "benchmark_error", "cancelled", "timeout"}:
            score = None
        if score is not None and (not isinstance(score, (int, float)) or not 0 <= score <= 1):
            raise ValueError("Invalid grader score")
        if status not in {"graded", "invalid", "unsupported", "benchmark_error", "cancelled", "timeout"}:
            raise ValueError(f"Invalid grader status: {status}")
        if status == "graded" and score is None:
            raise ValueError("Graded result requires score")
        return {"score": score, "status": status, "details": str(output.get("details", ""))}
    except Exception as exc:
        return {"score": None, "status": "benchmark_error", "details": f"{type(exc).__name__}: {exc}"}


def reference_answer(case: dict[str, Any]) -> str:
    return str(case_module(case).reference(case))


def estimate_tokens(text: str) -> int:
    """Conservative rough proxy; deliberately labelled estimate, never actual token count."""
    return max(1, (len(text.encode("utf-8")) + 2) // 3)


def category_from_suite(suite: str) -> str | None:
    aliases = {"full": None, "all": None, "coding": "coding", "instruction": "instruction_following",
               "frontier": "frontier"}
    if suite in aliases:
        return aliases[suite]
    if suite in {c for c, _, _ in MODULES}:
        return suite
    raise ValueError(f"Unknown suite: {suite}")


def select_suite(cases, suite: str) -> list[dict[str, Any]]:
    """Select a category, the full suite, or the seven-category calibration subset."""
    category = category_from_suite(suite)
    if category == "frontier":
        return [case for case in cases
                if (case["version"] in {"5.2", "5.3", "5.4", "5.5"} and case["id"] in _PILOT_IDS[case["category"]])
                or case["metadata"].get("task_type") == "private_frontier_pilot"]
    if category == "coding":
        return [case for case in cases if case["category"] in {"programming", "debugging"}]
    return [case for case in cases if category is None or case["category"] == category]
