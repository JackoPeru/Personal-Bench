"""Regression checks for the new coupled behavior in v5.3."""

from itertools import product
import json

import pytest

from benchmark.v53 import agentic, debugging, programming, reliability
from benchmark.v53.common import compact


def test_policy_must_survive_an_incorrect_reading_even_when_the_true_world_matches():
    problem = {
        "worlds": [[[0, 0, 0], [0]], [[1, 1, 1], [1]]],
        "probes": [[1, 0]] * 3,
        "remedies": [[2, 0]] * 2,
        "regret": False,
        "wear_price": 0,
        "stock": 0,
        "budget": 5,
    }
    initial, optimize, check = agentic._engine(problem)
    assert check(*initial, ["probe", 0, {"0": ["decide", 0], "1": ["decide", 1]}]) is None
    optimum, policy = optimize(*initial)
    assert optimum == check(*initial, policy) == 5
    for world, flip in product(range(2), range(-1, 3)):
        case = {
            "_data": problem,
            "_optimum": optimum,
            "_policy": policy,
            "_actual": world,
            "_flip": flip,
            "metadata": {"max_operations": 15},
        }
        assert agentic.grade(case, agentic.reference(case))["score"] == 1


def test_version_programs_merge_against_the_ancestor_and_test_guards_together():
    dossier = {
        "base": {"x": 2, "y": 1},
        "fields": [["x"], ["y"]],
        "versions": [
            [8, 3, 5, 0, False, [[1, 4, [5, 1]], [0, 9, [5, 2]]]],
            [5, 0, None, 0, False, [[0, 4, None], [1, 2, None]]],
            [3, 0, None, 0, False, [[0, 3, None]]],
        ],
        "queries": [8, 3, 5, 0],
    }

    def solve(row, variant):
        return row["x"] * row["y"]

    assert programming._dossier(dossier, solve, 0) == [
        [8, [1], 12],
        [3, [0], 3],
        [5, [0, 1], 8],
        [0, [], 2],
    ]


def test_cohort_tables_are_counted_once_when_the_subgroup_right_split_is_hidden():
    cohorts = [[6, 3, 2, 1, 3], [7, 4, 2, 2, 4]]

    def tables(cohort):
        n, eligible, inside_left, outside_left, total_right = cohort
        return {
            (a, c, b, d, abs(a - c))
            for a, b, c, d in product(range(n + 1), repeat=4)
            if a <= inside_left
            and b <= eligible - inside_left
            and c <= outside_left
            and d <= n - eligible - outside_left
            and a + b + c + d == total_right
        }

    groups = [tuple(reliability._local(cohort)) for cohort in cohorts]
    assert all(
        set(local) == tables(cohort) and len(local) == len(set(local)) for local, cohort in zip(groups, cohorts)
    )
    query = [[0, 0, 1, 0, 1], [0, 0, 2, 0, 0]]
    feature = [[1, 1, 0, 0, 0]] * 2
    rhs = 4
    projections = [
        a[2] + a[4] + 2 * b[2] for a, b in product(*map(tables, cohorts)) if a[0] + a[1] + b[0] + b[1] == rhs
    ]
    answer = reliability._oracle(groups, [[feature, rhs]], query)
    assert answer["evidence"] == {"worlds": len(projections), "q_min": min(projections), "q_max": max(projections)}


@pytest.mark.parametrize("seed", [100, 2027])
def test_hidden_debug_batches_detect_each_quorum_regression(seed):
    for case in debugging.generate(seed):
        encoded = compact({"tests": case["_hidden_tests"]})
        for mutant in case["_negative_mutants"]:
            author_code = {}
            exec(mutant, author_code)
            assert json.loads(author_code["solve"](encoded)) != case["_hidden_expected"], case["id"]
