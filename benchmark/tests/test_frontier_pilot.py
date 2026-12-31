"""Independent witnesses for the frontier candidate with the normal catalog entry points."""

from itertools import permutations, product
import json
import random

from backend.core.catalog import generate_catalog, grade_case, reference_answer, select_suite
from backend.core.runner_runtime import build_manifest
from benchmark.frontier import programming, reasoning


def test_inverse_programs_count_all_orders_even_if_they_commute(monkeypatch):
    monkeypatch.setattr(reasoning, "_COMMANDS", reasoning._COMMANDS[:4])
    board = "01230113203102100213"
    examples = [{"board": board, "observed": [[0, 3], [3, 0], [8, 1]]}]

    def transform(commands):
        grid = [list(map(int, board[i:i+5])) for i in range(0, 20, 5)]
        for command in commands:
            if command == 0:
                grid = [list(reversed(row)) for row in grid]
            elif command == 1:
                grid.reverse()
            elif command == 2:
                grid = [row[1:] + row[:1] for row in grid]
            else:
                grid = grid[-1:] + grid[:-1]
        return sum(grid, [])

    expected = []
    for order in permutations(range(4)):
        output = transform(order)
        errors = [cell for cell, value in examples[0]["observed"] if output[cell] != value]
        if len(errors) == 1:
            expected.append((order, [0, errors[0]]))
    assert expected
    assert reasoning._programs(examples) == expected


def test_exact_cover_price_depends_on_selected_pairs_and_omissions():
    data = {"cells": 3, "placements": [[[0], 4, 0], [[1], 3, 0], [[0, 1], 1, 0], [[2], 0, 0]],
            "interactions": [[0, 1, -8]], "conflicts": [], "quotas": [[1, 3]], "omission_price": [4, 4, -2],
            "queries": [{"disabled": [], "price_delta": [], "max_omissions": 1},
                        {"disabled": [1], "price_delta": [[2, -2]], "max_omissions": 1}]}
    assert programming._cover(data, False) == [[-1, 0, 1, [0, 1, 3], []], [-1, 0, 1, [2, 3], []]]
    assert programming._cover(data, True) == [[-3, 1, 1, [0, 1], [2]], [-3, 1, 1, [2], [2]]]


def test_sequence_solution_matches_an_explicit_exhaustive_enumeration():
    data = programming._draw_sequence(random.Random(100), 0)
    for switch in (False, True):
        verified = []
        for query in data["queries"]:
            feasible = []
            for word in product((0, 1), repeat=len(data["slots"])):
                if any(word[i] != bit for i, bit in query["pins"]):
                    continue
                balance, fee = data["opening"], 0
                for i, bit in enumerate(word):
                    lo, hi, dz, do, fz, fo, even, odd = data["slots"][i]
                    if switch and i and bit != word[i-1]:
                        fee += odd if balance % 2 else even
                    balance += do if bit else dz
                    fee += fo if bit else fz
                    if not lo <= balance <= hi:
                        break
                else:
                    if not data["final"][0] <= balance <= data["final"][1]:
                        continue
                    for terms, low, high, penalty in data["rules"]:
                        if not low <= sum(word[i] * w for i, w in terms) <= high:
                            if penalty is None:
                                break
                            fee += penalty
                    else:
                        feasible.append((fee, "".join(map(str, word))))
            price = min((score for score, _ in feasible), default=None)
            words = sorted(w for score, w in feasible if score == price)
            verified.append([price, len(words), [words[rank-1] if rank <= len(words) else None
                                                   for rank in query["ranks"]]])
        assert programming._sequence(data, switch) == verified


def test_pilot_uses_the_normal_full_catalog_and_selects_only_twelve_cases(monkeypatch):
    import backend.core.runner_runtime as runner

    catalog = generate_catalog(100)
    pilot = select_suite(catalog, "frontier")
    identifiers = [*(f"R{i:02d}" for i in range(1, 9)), *(f"P{i:02d}" for i in range(1, 5))]
    assert len(catalog) == 100
    assert [case["id"] for case in pilot] == identifiers
    monkeypatch.setattr(runner, "sandbox_image_id", lambda: None)
    manifest = build_manifest({"base_url": "mock://local"}, seed=100, suite="frontier")
    assert manifest["test_ids"] == identifiers
    assert manifest["dataset_version"] == "5.2-pilot"
    for case in pilot:
        reply = reference_answer(case)
        if case["category"] == "reasoning":
            assert grade_case(case, reply)["score"] == 1
        else:
            trusted = {}
            exec(reply, trusted)
            for entry in case["_tests"]:
                assert json.loads(trusted["solve"](entry["input"])) == json.loads(entry["expected"])
