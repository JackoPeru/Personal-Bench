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


def test_pilot_uses_the_normal_full_catalog_and_selects_all_seven_categories(monkeypatch):
    import backend.core.runner_runtime as runner

    catalog = generate_catalog(100)
    pilot = select_suite(catalog, "frontier")
    identifiers = ["R01", "R02", "R03", "R04", "R05", "R09", "R10", "R11",
                   "P01", "P02", "P03", "P04", "D08", "A03", "L11", "F05", "I01"]
    assert len(catalog) == 100
    assert [case["id"] for case in pilot] == identifiers
    monkeypatch.setattr(runner, "sandbox_image_id", lambda: None)
    manifest = build_manifest({"base_url": "mock://local"}, seed=100, suite="frontier", reasoning_effort="max")
    assert manifest["test_ids"] == identifiers
    assert manifest["dataset_version"] == "5.2-pilot2"
    assert manifest["reasoning_effort"] == "max"
    assert len({case["category"] for case in pilot}) == 7
    for case in pilot:
        reply = reference_answer(case)
        if case["category"] not in {"debugging", "programming"}:
            assert grade_case(case, reply)["score"] == 1
        elif case["category"] == "programming":
            trusted = {}
            exec(reply, trusted)
            for entry in case["_tests"]:
                assert json.loads(trusted["solve"](entry["input"])) == json.loads(entry["expected"])


def test_closed_loop_certification_cannot_skip_observation_or_plan_safety():
    from benchmark.frontier import agentic

    case, = agentic.generate(100)
    session = agentic.create_session(case)
    assert not agentic.execute(session, "apply_remedy", {"remedy": 0})["ok"]
    assert not agentic.execute(session, "certify_plan", {"plan": ["apply", 0]})["ok"]
    assert agentic.assess(session)["score"] == 0
    for move in agentic.reference_plan(case):
        assert agentic.execute(session, move["name"], move["arguments"])["ok"]
    assert agentic.assess(session)["score"] == 1


def test_cohort_meet_in_middle_counts_independent_full_enumeration():
    from benchmark.frontier.reliability import _worlds

    cohorts = [[5, 3, 3], [6, 2, 4], [4, 3, 3]]
    constraints = [([1, 1, 0], 4)]
    weights = [3, 4, 2]
    all_q = [sum(w * (row[2] - x) for w, row, x in zip(weights, cohorts, choices))
             for choices in product(range(1, 4), range(0, 3), range(2, 4))
             if choices[0] + choices[1] == 4]
    verdict = _worlds(cohorts, constraints, weights)
    assert verdict["status"] == "insufficient_data"
    assert verdict["evidence"] == {"worlds": len(all_q), "q_min": min(all_q), "q_max": max(all_q)}


def test_ledger_tombstone_and_conflict_do_not_mutate_parent_versions():
    from benchmark.frontier.debugging import _timeline

    test = {"event_log": [
        {"id": 7, "parents": [5, 4], "edits": []},
        {"id": 1, "parents": [0], "edits": [["X", 1, "post", 0, 3, 4]]},
        {"id": 2, "parents": [1], "edits": [["X", 2, "post", 0, 3, 2]]},
        {"id": 3, "parents": [1], "edits": [["X", 2, "post", 0, 3, 3]]},
        {"id": 4, "parents": [2, 3], "edits": []},
        {"id": 5, "parents": [3], "edits": [["X", 2, "withdraw", 0, 0, 0]]},
    ], "queries": [[1, 0, 4], [4, 0, 4], [7, 0, 4], [3, 0, 4]]}
    assert _timeline(test) == [
        {"conflicts": [], "segments": [[0, 3, 4]]},
        {"conflicts": ["X"], "segments": []},
        {"conflicts": [], "segments": []},
        {"conflicts": [], "segments": [[0, 3, 3]]},
    ]


def test_settlement_never_spends_incoming_credit_at_the_same_tick():
    from benchmark.frontier.instruction_following import _settle

    def order(name, tick, src, dst, priority, requires=()):
        return {"id": name, "tick": tick, "src": src, "dst": dst, "priority": priority,
                "requires": requires, "revision": 1, "state": "posted", "amount": 5,
                "fee": 0, "mutex": "", "hold": ""}

    data = {"accounts": {"A": {"opening": 10, "floor": 0}, "B": {"opening": 0, "floor": 0},
                         "C": {"opening": 0, "floor": 0}},
            "ticks": [1, 2], "holds": [],
            "orders": [order("a", 1, "A", "B", 3), order("b", 1, "B", "C", 100), order("c", 2, "B", "C", 5, ("a",))]}
    result = _settle(data)
    assert [row["accepted"] for row in result["ticks"]] == [["a"], ["c"]]
    assert result["ticks"][-1]["balances"] == {"A": 5, "B": 0, "C": 5}


def test_archive_uses_issue_day_authority_and_cutoff_review_separately():
    from benchmark.frontier.long_context import _accounts

    rows = [
        {"kind": "grant", "scope": "A", "issuer": "S", "day": 0, "seq": 0, "authority": 1, "status": "active"},
        {"kind": "grant", "scope": "A", "issuer": "S", "day": 10, "seq": 0, "authority": 5, "status": "withdrawn"},
        {"kind": "entry", "scope": "A", "issuer": "S", "day": 9, "entry": "E", "receipt": "R1",
         "revision": 1, "source": "a", "target": "b", "amount": 3},
        {"kind": "review", "scope": "A", "receipt": "R1", "day": 11, "seq": 0, "status": "accept"},
        {"kind": "entry", "scope": "A", "issuer": "S", "day": 11, "entry": "E", "receipt": "R2",
         "revision": 7, "source": "a", "target": "b", "amount": 9},
        {"kind": "review", "scope": "A", "receipt": "R2", "day": 12, "seq": 0, "status": "accept"},
        {"kind": "review", "scope": "B", "receipt": "R1", "day": 12, "seq": 0, "status": "reject"},
    ]
    assert _accounts(rows, "A", 10, {"a": 10, "b": 0}) == ({"a": 10, "b": 0}, {})
    assert _accounts(rows, "A", 12, {"a": 10, "b": 0}) == ({"a": 7, "b": 3}, {"E": "R1"})


def test_native_tool_loop_dispatches_frontier_agentic_case():
    import asyncio
    from backend.core.runner_runtime import BenchmarkRunner
    from backend.providers.openai import Completion
    from benchmark.frontier import agentic

    case, = agentic.generate(100)

    class ScriptedProvider:
        def __init__(self):
            self.calls = iter(agentic.reference_plan(case))

        async def complete(self, **options):
            move = next(self.calls)
            assert any(row["function"]["name"] == move["name"] for row in options["tools"])
            return Completion(finish_reason="tool_calls", streamed=True, tool_calls=[
                {"id": "test", "function": {"name": move["name"], "arguments": json.dumps(move["arguments"])}}
            ])

    async def verify():
        runner = BenchmarkRunner(None)
        manifest = {"tool_protocol": "native", "temperature": 0, "seed": 100, "auto_compact": False}
        sample = await runner._agentic(case, ScriptedProvider(), manifest, asyncio.Event(), 0, 15000, 30)
        assert sample.grade["score"] == 1
        assert sample.metrics["effective_tool_protocol"] == "native"

    asyncio.run(verify())
