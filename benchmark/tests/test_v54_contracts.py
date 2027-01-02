"""Regression cases for the new coupled behavior in v5.4."""

from itertools import product
import json

import pytest

from benchmark.v53 import agentic as previous_agentic
from benchmark.v54 import agentic, debugging, long_context, programming, reliability
from benchmark.v54.common import compact


def test_policy_must_cover_visible_dropout_and_hidden_inversion_together():
    data = {
        "worlds": [[[0, 0, 0, 0], [0]], [[1, 1, 1, 1], [1]]],
        "probes": [[1, 0, True]] * 4,
        "remedies": [[2, 0]] * 2,
        "budget": 7,
        "stock": 1,
        "regret": False,
        "wear_price": 0,
        "retry_fee": 1,
    }
    prior_input = {**data, "probes": [[1, 0]] * 4}
    before, old_optimize, _ = previous_agentic._engine(prior_input)
    old_optimum, old_policy = old_optimize(*before)
    initial, optimize, check = agentic._engine(data)
    assert old_optimum == 5
    assert check(*initial, old_policy) is None
    optimum, policy = optimize(*initial)
    assert optimum == check(*initial, policy) == 7
    for world, erased, flipped in product(range(2), range(-1, 4), range(-1, 4)):
        if erased == flipped and erased != -1:
            continue
        case = {
            "_data": data,
            "_optimum": optimum,
            "_policy": policy,
            "_actual": world,
            "_flip": flipped,
            "_dropout": erased,
            "metadata": {"max_operations": 15},
        }
        assert agentic.grade(case, agentic.reference(case))["score"] == 1


def test_arbitration_chooses_a_mixed_merge_before_rolling_back_local_edits():
    dossier = {
        "base": {"x": 0, "y": 0, "z": 0},
        "fields": [["x"], ["y"], ["z"]],
        "versions": [
            [8, 3, 5, 0, 1, 38, False, [[2, 4, [11, 5]]], 0],
            [5, 0, None, 0, 0, 0, False, [[0, 6, None], [1, 7, None]], None],
            [3, 0, None, 0, 0, 0, False, [[0, 1, None], [1, 2, None]], None],
            [9, 8, None, 0, 0, 0, False, [[2, 37, [11, 5]]], None],
        ],
        "queries": [8, 9, 3, 5],
    }

    def solve(row, variant):
        return 3 * row["x"] + 5 * row["y"] + row["z"]

    assert programming._dossier(dossier, solve, 0) == [
        [8, [1], [], False, (1, 7, 0), 38],
        [9, [], [2], True, (1, 7, 37), 75],
        [3, [], [0, 1], True, (1, 2, 0), 13],
        [5, [], [0, 1], True, (6, 7, 0), 53],
    ]


def test_archive_allocation_can_require_the_lower_ranked_receipt():
    case = {"capacity": {seat: 1 for seat in "ABCD"}}
    candidate = {
        "A": [({"receipt": "r1", "revision": 1}, list("ABC"), 5)],
        "B": [
            ({"receipt": "r2", "revision": 1}, list("AB"), 7),
            ({"receipt": "r3", "revision": 1}, list("CD"), 2),
        ],
    }
    assert long_context._allocate(case, candidate) == (
        [2, 5, 7, 2],
        (("A", "r1", "A", "B"), ("B", "r3", "C", "D")),
    )


def test_audit_union_counts_duplicate_profiles_once_and_never_mixes_columns():
    one = [[1, 0, 0, 0, 0], [0, 0, 0, 0, 0]]
    two = [[0, 0, 0, 0, 0], [1, 0, 0, 0, 0]]
    query = [[0, 0, 2, 0, 0], [0, 0, 1, 0, 0]]
    groups = [
        [(0, 0, 0, 0, 0), (1, 0, 1, 0, 0)],
        [(0, 0, 2, 0, 0), (1, 0, 1, 0, 0)],
    ]
    log = [
        {"id": "p", "revision": 2, "state": "posted", "rhs": [1, 0]},
        {"id": "q", "revision": 3, "state": "posted", "rhs": [1, 0]},
        {"id": "r", "revision": 1, "state": "posted", "rhs": [0, 1]},
        {"id": "r", "revision": 2, "state": "draft", "rhs": [1, 1]},
    ]
    result, participating = reliability._oracle(groups, [one, two], reliability._current(log), query)
    assert participating == {(1, 0), (0, 1)}
    assert result["evidence"] == {"worlds": 2, "q_min": 1, "q_max": 4}


@pytest.mark.parametrize("seed", [100, 2027])
def test_hidden_batches_expose_each_expiry_and_recusal_mutant(seed):
    for case in debugging.generate(seed):
        encoded = compact({"tests": case["_hidden_tests"]})
        for mutant in case["_negative_mutants"]:
            authors_code = {}
            exec(mutant, authors_code)
            assert json.loads(authors_code["solve"](encoded)) != case["_hidden_expected"], case["id"]
