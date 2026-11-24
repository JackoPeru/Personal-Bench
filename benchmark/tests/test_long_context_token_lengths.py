"""Offline Qwen3.8 long-context token-length acceptance tests.

The tokenizer is deliberately NOT installed as a NOEMA runtime dependency.
When the official reference file or optional 'tokenizers' wheel is absent,
the exact-token check explicitly skips; deterministic/oracle tests still run.
No network, GPU, provider requests or production files are used.
"""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import pytest

from backend.core.catalog import public_case
from benchmark import long_context
from benchmark.tests.test_long_context_hard_v3 import independent_answer


SEEDS = (0, 42, 100, 2026)
QWEN_TOKENIZER_SHA256 = (
    "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
)
TOKENIZER_PATH = (
    Path(__file__).resolve().parents[2] /
    ".validation" / "acceptance-recovery" / "tokenizer-qwen38" / "tokenizer.json"
)


@lru_cache(maxsize=1)
def _reference_tokenizer():
    if not TOKENIZER_PATH.is_file():
        pytest.skip(
            "Official Qwen3.8 reference tokenizer.json not installed: "
            "optional validation asset only, never a NOEMA runtime dependency."
        )
    tokenizers = pytest.importorskip(
        "tokenizers",
        reason="Optional Rust tokenizers wheel unavailable in this Python environment",
    )
    assert sha256(TOKENIZER_PATH.read_bytes()).hexdigest() == QWEN_TOKENIZER_SHA256, (
        "Official tokenizer changed or reference asset is corrupted"
    )
    return tokenizers.Tokenizer.from_file(str(TOKENIZER_PATH))


@pytest.mark.parametrize("seed", SEEDS)
def test_raw_official_qwen38_counts_within_ten_percent_of_nominal_tier(seed: int):
    """This proves official tokenizer.json RAW counts, not serving-model counts."""
    tokenizer = _reference_tokenizer()
    cases = long_context.generate(seed)
    assert len(cases) == 15
    for case in cases:
        public = public_case(case)
        assert public["version"] == "3.0"
        nominal = public["metadata"]["target_tokens"]
        actual = len(tokenizer.encode(
            public["prompt"], add_special_tokens=False,
        ).ids)
        assert 0.9 * nominal <= actual <= 1.1 * nominal, (
            seed, case["id"], nominal, actual
        )


@pytest.mark.parametrize("seed", SEEDS)
def test_calibrated_dossiers_have_complete_independent_public_oracles(seed: int):
    """No evidence is truncated; answers derive from visible text alone."""
    cases = long_context.generate(seed)
    for case in cases:
        public = public_case(case)
        assert public["version"] == "3.0"
        assert public["metadata"]["document_chars"] == len(public["prompt"])
        assert public["metadata"]["target_tokens"] in (8000, 16000, 32000, 64000)
        assert public["metadata"]["archive_entries"] >= 12
        assert "BEGIN ARCHIVE" in public["prompt"]
        assert public["prompt"].endswith("END ARCHIVE\n")
        assert not any(k.startswith("_") for k in public)
        independently_solved, applied_rules = independent_answer(public["prompt"])
        assert len(applied_rules) >= 2, (seed, case["id"])
        reference = json.loads(long_context.reference(case))["answer"]
        assert independently_solved == reference, (seed, case["id"])
        grade = long_context.grade(
            case, json.dumps({"answer": independently_solved}),
        )
        assert (grade["status"], grade["score"]) == ("graded", 1.0)


@pytest.mark.parametrize("seed", (100, 2026))
def test_static_calibration_does_not_change_seed_determinism(seed: int):
    first = [public_case(c) for c in long_context.generate(seed)]
    second = [public_case(c) for c in long_context.generate(seed)]
    assert first == second
    assert all(c["version"] == "3.0" for c in first)
