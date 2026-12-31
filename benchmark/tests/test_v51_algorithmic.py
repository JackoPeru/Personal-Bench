"""Small hand-checkable witnesses and versioned holdout contracts."""

import json
from itertools import permutations

import pytest

from backend.core.catalog import reference_answer
from benchmark.v51 import debugging
from benchmark.v51 import programming as p
from benchmark.v51 import reasoning as r


def test_temporal_constraints_are_half_open_and_use_independent_withdrawals():
    case = {"n": 4,
            "links": [[0, 1, 0, 0, 3, 0], [1, 2, 1, 0, 3, 0], [2, 0, 0, 1, 2, 1]],
            "queries": [[1, 0, 2, 1], [2, 0, 2, 1], [3, 0, 2, 1], [1, 2, 3, 1]]}
    assert p._temporal_signs(case, 0) == [
        ["contradiction", 3, 1], ["different", 3, 0], ["disconnected", 1, 0], ["disconnected", 3, 1]]
    assert p._temporal_signs(case, 1)[0] == ["different", 3, 0]


def test_parse_forest_counts_ties_across_rotations():
    case = {"symbols": [0, 0, 0], "combine": [[[0, 0]]], "split": [0, 0, 0],
            "target": 0, "rotations": [0, 1, 2]}
    assert p._parse_forest(case, 0) == [0, 2, 0, "((0,1),2)"]
    assert p._parse_forest(case, 1) == [0, 6, 0, "((0,1),2)"]


def test_transport_revises_the_first_cheapest_augmentation():
    case = {"n": 6, "arcs": [[0, 1, 1, 0], [0, 2, 1, 0],
                             [1, 3, 1, -1], [1, 4, 1, 1],
                             [2, 3, 1, 0], [2, 4, 1, 99],
                             [3, 5, 1, 0], [4, 5, 1, 0]],
            "queries": [[1, -1, 0], [2, -1, 0], [2, 3, 1]]}
    assert p._transport(case, 0) == [[1, -1], [2, 1], [2, 98]]
    assert p._transport(case, 1)[-1] == [2, 1]


def test_terrain_counts_inner_edges_and_holes_independently():
    case = {"rectangles": [[0, 0, 7, 2, 1], [0, 5, 7, 7, 1],
                           [0, 2, 2, 5, 1], [5, 2, 7, 5, 1]],
            "queries": [[4, 1], [3, 1]]}
    assert p._terrain(case, 0) == [[40, 40, 1], [34, 38, 1]]
    assert p._terrain(case, 1) == [[40, 1, 40], [34, 0, 34]]


def test_route_counts_equal_timed_connections_and_charging_choices():
    case = {"n": 5, "capacity": 2, "recharge": [0, 0, 0, 1, 0], "start": 0, "goal": 4,
            "roads": [[0, 1, 1, 1, 2, 0, 0], [1, 4, 1, 1, 3, 2, 1],
                      [0, 2, 1, 1, 2, 0, 0], [2, 4, 1, 1, 3, 2, 1],
                      [0, 3, 2, 1, 2, 0, 0], [3, 4, 2, 1, 3, 2, 1]]}
    assert p._routes(case, 0) == [3, 2, [[0, 0], [1, 0]]]
    assert p._routes(case, 1) == [3, 3, [[0, 0], [1, 0]]]


def test_precedence_and_setup_with_exhaustively_enumerated_schedules():
    case = {"jobs": [[0, 6, 2, 4, 0, 1, []], [0, 9, 2, 6, 1, 2, [0]],
                     [1, 6, 1, 5, 1, 1, []], [2, 5, 2, 8, 0, 1, []]],
            "fuel": 4, "required": 1, "setup": [[0, 2], [1, 1]]}
    for variant in (0, 1):
        possible = []
        for size in range(1, len(case["jobs"]) + 1):
            for order in permutations(range(len(case["jobs"])), size):
                done, clock, fuel, gain, last = [], 0, 0, 0, None
                for index in order:
                    release, deadline, duration, value, kind, draw, prerequisites = case["jobs"][index]
                    starting = max(release, clock + (0 if last is None else case["setup"][last][kind]))
                    clock = starting + duration
                    fuel += draw
                    if clock > deadline or fuel > case["fuel"] or any(job not in done for job in prerequisites):
                        break
                    done.append(index)
                    gain += value - variant * (starting - release)
                    last = kind
                else:
                    if case["required"] in [case["jobs"][index][4] for index in order]:
                        possible.append((-gain, clock, order))
        value, finish, witness = min(possible)
        ways = sum(x[:2] == (value, finish) for x in possible)
        assert p._schedule(case, variant) == [-value, finish, ways, list(witness)]


def test_affine_alignment_counts_swap_and_substitution_tie():
    case = {"a": "AB", "b": "BA", "costs": [3, 1, 1, 2, 1]}
    assert p._edit_alignment(case, 0) == [2, 2, "T"]
    assert p._edit_alignment(case, 1) == [2, 1, "T"]


def test_game_refund_changes_future_eligibility():
    case = {"items": [[1, 1, -1], [1, 1, 0], [1, 10, 1]],
            "funds": [2, 0], "turns": "AABA", "links": [[0, 1, 3]]}
    assert p._draft_game(case, 0) == [5, 1, [0, 1, -1, -1]]
    assert p._draft_game(case, 1) == [15, 1, [0, 1, -1, 2]]


def test_unranking_checks_all_prefixes_and_out_of_range():
    case = {"events": [[0, 2, [], 1, 0], [0, 2, [], -1, 0], [0, 2, [], 0, 1]],
            "adjacencies": [], "capacity": 1, "opening": 0, "final": 0, "ranks": [1, 2, 3, 4]}
    assert p._linearize(case, 0) == [3, [[0, 1, 2], [0, 2, 1], [2, 0, 1], None]]
    assert p._linearize(case, 1) == [1, [[0, 2, 1], None, None, None]]


def test_shared_inventory_activation_and_capacity_constrain_the_witness():
    case = {"demands": [1, 1], "offers": [[0, 2, 2, 1, -2, 0], [0, 2, 1, 1, -1, 1]],
            "region_caps": [[0, 1], [1, 1]]}
    assert p._reserves(case, 0) == [-1, 2, [[0], [1]]]
    assert p._reserves(case, 1) == [-1, 1, [[1], [0]]]


@pytest.mark.parametrize("seed", [100, 2027])
def test_new_catalog_has_distinct_engines_and_hidden_counterexamples(seed):
    catalog = [*r.generate(seed), *p.generate(seed), *debugging.generate(seed)]
    assert len({c["metadata"]["family"] for c in catalog if c["category"] == "reasoning"}) == 5
    assert len({c["metadata"]["family"] for c in catalog if c["category"] == "programming"}) == 10
    for case in catalog:
        if case["id"] in {"R01", "R02", "R03", "R04"}:
            policy = case["_answer"]["policy"]
            assert policy[0] == "test" and policy[2][:2] != policy[3][:2]
        if case["metadata"].get("family") == "diagnosis":
            assert case["_answer"]["world_count"] >= 10
        if case["category"] == "debugging":
            target = (1 << len(case["_negative_mutants"])) - 1
            assert case["_mutation_group_masks"] == [target] * 5, case["id"]
        if case["category"] == "programming":
            trusted = {}
            exec(reference_answer(case), trusted)
            rows = case["_tests"]
            assert len({row["expected"] for row in rows}) >= 8, case["id"]
            for row in rows:
                assert json.loads(trusted["solve"](row["input"])) == json.loads(row["expected"]), case["id"]


def test_diagnostics_disagree_with_the_wrong_causal_estimands():
    cases = r.generate(100)
    for case in cases[8:12]:
        answer = case["_answer"]
        assert answer["observed_difference"] != answer["population_effect"]
        assert answer["policy_value"] != answer["post_selection_difference"]
