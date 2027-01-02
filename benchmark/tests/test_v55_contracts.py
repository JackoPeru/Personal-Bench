"""Small independent checks on the scalable v5.5 oracles."""

from itertools import product
import json

import pytest

from benchmark.v55 import agentic, debugging, programming, reliability
from benchmark.v55.common import compact
from benchmark.v55.decisions import solve_chain


def test_ranked_chain_agrees_with_exhaustive_enumeration():
    data = {
        "prices": [[2, 0], [1, 4], [0, -1], [0, 2], [1, 0], [4, 2]],
        "width": 3,
        "mark": 1,
        "rules": [
            [[[0, 1, 1], [2, 1, 1]], 1, 1, None],
            [[[1, 0, 1], [3, 1, 2], [4, 1, -1]], 0, 1, 4],
            [[[2, 1, 2], [5, 1, 1]], 0, 2, 6],
        ],
    }
    query = {"marked": [2, 4], "pins": [[3, 1]], "waive": [2], "ranks": [1, 2, 5, 500]}
    results = []
    for ordinal in product(range(2), repeat=6):
        if ordinal[3] != 1 or not 2 <= sum(ordinal) <= 4 or ordinal[0] + ordinal[2] != 1:
            continue
        base = sum(data["prices"][i][bit] for i, bit in enumerate(ordinal))
        total = (ordinal[1] == 0) + 2 * ordinal[3] - ordinal[4]
        fee = base + (4 if not 0 <= total <= 1 else 0)
        results.append((fee, "".join(map(str, ordinal))))
    best = min(fee for fee, _ in results)
    words = sorted(word for fee, word in results if fee == best)
    assert solve_chain(data, query) == [
        best,
        len(words),
        [words[r - 1] if r <= len(words) else None for r in query["ranks"]],
    ]


def test_walk_interval_sums_match_literal_steps_including_the_origin():
    data = {
        "n": 2,
        "period": 2,
        "edges": [
            [0, 0, 0, 1, 2],
            [0, 1, 0, 0, 1],
            [1, 0, 0, 1, 3],
            [1, 1, 0, 0, 2],
            [0, 1, 1, 0, 3],
            [1, 0, 1, 1, 2],
            [1, 1, 1, 0, 1],
            [0, 0, 1, 0, 1],
        ],
        "queries": [[0, 0, 1, 1, -1, 0, 7], [1, 1, 0, 1, 0, 2, 6], [1, 0, 1, 0, 0, 0, 0], [0, 0, 1, 0, -1, 0, 0]],
    }

    def brute(phase, origin, bit, dest, barred, lo, hi):
        counts = {} if barred == origin else {(origin, bit): 1}
        total = [0, 0]
        for k in range(hi + 1):
            if k >= lo:
                for final in (0, 1):
                    total[final] += counts.get((dest, final), 0)
            nxt = {}
            for (u, held), editions in counts.items():
                for source, target, clock, flip, weight in data["edges"]:
                    if source == u and clock == (phase + k) % 2 and target != barred:
                        state = target, held ^ flip
                        nxt[state] = nxt.get(state, 0) + editions * weight
            counts = nxt
        return [v % 1_000_000_007 for v in total]

    assert programming._walk_ranges(data) == [brute(*query) for query in data["queries"]]


def test_both_banks_and_the_dropout_must_be_accounted_for():
    data = {
        "worlds": [[[a] * 4 + [b] * 4, [2 * a + b]] for a, b in product((0, 1), repeat=2)],
        "probes": [[1, 0, True, i // 4] for i in range(8)],
        "remedies": [[2, 0]] * 4,
        "budget": 10,
        "stock": 1,
        "regret": False,
        "wear_price": 0,
        "retry_fee": 1,
    }
    initial, optimize, check = agentic._engine(data)
    optimum, policy = optimize(*initial)
    assert optimum == check(*initial, policy) == 10
    assert policy[0] == "probe" and "?" in policy[2]
    incomplete = [policy[0], policy[1], {key: branch for key, branch in policy[2].items() if key != "?"}]
    assert check(*initial, incomplete) is None
    case = {
        "_data": data,
        "_optimum": optimum,
        "_policy": policy,
        "_actual": 3,
        "_flips": [1, 4],
        "_dropout": 0,
        "metadata": {"max_operations": 15},
    }
    assert agentic.grade(case, agentic.reference(case))["score"] == 1


def test_three_cohort_overlaps_and_quota_match_literal_counting():
    groups = [
        [(0, 0, 0, 1, 0), (1, 0, 1, 0, 1)],
        [(0, 1, 1, 2, 1), (1, 1, 0, 1, 0)],
        [(1, 0, 1, 0, 1), (1, 1, 0, 0, 0)],
    ]
    first = [1, 0, 0, 0, 0]
    outside = [0, 1, 0, 0, 0]
    query = [[0, 0, 1, 0, 0]] * 3
    audits = [[1, [first, outside], 1, 2], [2, [first, first, outside], 1, 2]]
    values = [
        a[2] + b[2] + c[2]
        for a, b, c in product(*groups)
        if 1 <= a[0] + b[1] <= 2
        and 1 <= a[0] + b[0] + c[1] <= 2
        and sum(row[2] > row[3] for row in (a, b, c)) == 1
    ]
    result = reliability._oracle(groups, audits, query, 1)
    assert result["evidence"] == {"worlds": len(values), "q_min": min(values), "q_max": max(values)}


@pytest.mark.parametrize("seed", [100, 2027])
def test_hidden_batches_expose_each_bundle_regression(seed):
    for case in debugging.generate(seed):
        encoded = compact({"tests": case["_hidden_tests"]})
        for mutant in case["_negative_mutants"]:
            author_code = {}
            exec(mutant, author_code)
            assert json.loads(author_code["solve"](encoded)) != case["_hidden_expected"], case["id"]
