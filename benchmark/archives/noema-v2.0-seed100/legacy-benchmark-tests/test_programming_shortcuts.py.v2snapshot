"""P04 v2 anti-shortcut regression for weighted key/door routing.

Independent Bellman-Ford oracle reconstructed from public grid. No LLM code,
provider, real Docker or production database is executed or accessed.
"""

from __future__ import annotations

import json
import random

from backend.core.catalog import public_case
from benchmark import programming
from benchmark.tests.test_programming_hard_v2 import independent_weighted_grid


def test_p04_hidden_independent_oracle_no_constant_minus_one_shortcut():
    blocked = 0
    total = 0
    weights_seen = set()
    for seed in range(40):
        case = programming.generate(seed)[3]
        assert case["id"] == "P04"
        assert case["version"] == "2.0"
        hidden = case["_tests"]
        public = case["metadata"]["public_examples"]
        assert len(hidden) == 12 and len(public) == 2
        assert len({row["input"] for row in hidden}) == 12
        assert not set(row["input"] for row in hidden) & set(row["input"] for row in public)
        for row in hidden:
            payload = json.loads(row["input"])
            independent = independent_weighted_grid(payload)
            assert int(row["expected"]) == independent, (seed, payload)
            assert int(programming._SOLVERS["P04"](row["input"])) == independent
            blocked += independent == -1
            total += 1
            weights_seen.update(ch for line in payload["grid"] for ch in line if ch in "234")
        visible = public_case(case)
        assert "_tests" not in visible and "_oracle" not in visible
        assert visible["metadata"]["hidden_test_count"] == 12
    assert 0 < blocked / total < 0.35
    assert weights_seen == {"2", "3", "4"}


def test_p04_weighted_gate_and_mask_counterexamples():
    candidates = (
        ({"grid": [".aA."], "start": [0, 0], "target": [0, 3]}, 3),
        ({"grid": [".A."], "start": [0, 0], "target": [0, 2]}, -1),
        ({"grid": [".4.", "..."], "start": [0, 0], "target": [0, 2]}, 4),
        ({"grid": ["aB.", "b.."], "start": [0, 0], "target": [0, 2]}, 4),
        ({"grid": ["#"], "start": [0, 0], "target": [0, 0]}, -1),
        ({"grid": ["."], "start": [0, 0], "target": [0, 0]}, 0),
        ({"grid": ["..", ".."], "start": [-1, 0], "target": [1, 1]}, -1),
    )
    for value, expected in candidates:
        source = json.dumps(value, ensure_ascii=False)
        assert independent_weighted_grid(value) == expected
        assert int(programming._SOLVERS["P04"](source)) == expected


def test_p04_seed_variation_and_private_input_uniqueness():
    cases = [programming.generate(seed)[3] for seed in (0, 1, 7, 42, 100, 2026)]
    # The public specification may be stable across seeds; the hidden
    # adversarial inputs, rather than the public contract, must vary.
    assert len({tuple(row["input"] for row in case["_tests"]) for case in cases}) == len(cases)
    assert all(case == programming.generate(case["seed"])[3] for case in cases)
    for case in cases:
        assert "shortest" in case["prompt"].lower() or "minimum" in case["prompt"].lower()
        assert all("expected" in row and "input" in row for row in case["_tests"])
        assert all(row["input"] not in case["prompt"] for row in case["_tests"])
