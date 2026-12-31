"""Inverse program identification and robust network design for the pilot."""

from functools import lru_cache
from itertools import combinations
import json
import random

from benchmark import reasoning as schema
from benchmark.v51.programming import _transport

_HEIGHT, _WIDTH = 4, 5
_CELLS = tuple(range(_HEIGHT * _WIDTH))
_NEIGHBORS = tuple(tuple(v for v in _CELLS if abs(p // _WIDTH - v // _WIDTH)
                         + abs(p % _WIDTH - v % _WIDTH) == 1) for p in _CELLS)
_COMMANDS = (
    "Mirror left to right.",
    "Mirror top to bottom.",
    "Shift each row one cell to the left, wrapping.",
    "Shift each column one cell down, wrapping.",
    "Cycle the nonzero colors 1→2→3→1.",
    "Replace every 1 with 0.",
    "Replace every 2 with 1.",
    "Cycle a nonzero color only if an orthogonal neighbor has that same color.",
    "Turn a zero into 1 if it has at least two nonzero orthogonal neighbors.",
    "Turn a zero into the color of its sole nonzero orthogonal neighbor if it has exactly one.",
    "Turn a nonzero cell into 0 if it has at least two nonzero orthogonal neighbors.",
    "In each row, replace each zero with the first nonzero color to its left when scanning left to right.",
    "Turn an interior zero into 3 if it has both a nonzero vertical neighbor and a nonzero horizontal neighbor.",
    "At a nonzero cell with a different nonzero color immediately to the right, take the smaller of the two colors.",
)


def _transform(command, board):
    if command in (0, 1, 2, 3):
        indices = (
            ((p // _WIDTH) * _WIDTH + _WIDTH - 1 - p % _WIDTH for p in _CELLS),
            ((_HEIGHT - 1 - p // _WIDTH) * _WIDTH + p % _WIDTH for p in _CELLS),
            ((p // _WIDTH) * _WIDTH + (p + 1) % _WIDTH for p in _CELLS),
            ((p - _WIDTH) % len(_CELLS) for p in _CELLS),
        )
        return tuple(board[p] for p in indices[command])
    if command == 4:
        return tuple((value % 3 + 1) if value else 0 for value in board)
    if command == 5:
        return tuple(0 if value == 1 else value for value in board)
    if command == 6:
        return tuple(1 if value == 2 else value for value in board)
    if command == 11:
        result = []
        first = 0
        for p, value in enumerate(board):
            if p % _WIDTH == 0:
                first = 0
            first = first or value
            result.append(value or first)
        return tuple(result)
    result = []
    for p, value in enumerate(board):
        colored = [board[neighbor] for neighbor in _NEIGHBORS[p] if board[neighbor]]
        if command == 7 and value and value in colored:
            value = value % 3 + 1
        elif command == 8 and not value and len(colored) >= 2:
            value = 1
        elif command == 9 and not value and len(colored) == 1:
            value = colored[0]
        elif command == 10 and value and len(colored) >= 2:
            value = 0
        elif (command == 12 and not value and p // _WIDTH in (1, 2)
              and 0 < p % _WIDTH < _WIDTH - 1
              and (board[p - _WIDTH] or board[p + _WIDTH]) and (board[p - 1] or board[p + 1])):
            value = 3
        elif command == 13 and value and p % _WIDTH < _WIDTH - 1 and board[p + 1]:
            value = min(value, board[p + 1])
        result.append(value)
    return tuple(result)


_INDUCTION_RULES = """Recover a program from imperfect observations. Each board
has four rows and five columns. Its string lists cells row by row. Indices
start at 0. The same ordered program of FOUR DISTINCT commands was applied
to every example. No command may appear twice. Apply commands one at a time.
Each command reads its input board simultaneously. The special row scan in
command 11 fills zeros using the first original nonzero to their left.
Orthogonal neighbors stay within the board except for the explicit shifts.
A command that leaves a board unchanged still occupies its step.

Each observed pair [cell_index,color] records one output cell. Exactly one
recorded color across ALL examples is wrong, with no restriction on which
example contains it. A candidate program is consistent if it disagrees with
exactly one recorded color. Count distinct ordered programs even if some
programs produce the same boards.

Apply every consistent program to query_board. Pick two distinct cells from
probe_cells. Partition programs by the ordered pair of colors at the two
cells. Minimize the largest bucket size, then the sum of squared bucket
sizes, then the sorted pair of indices lexicographically. Return an object
with count (number of consistent programs), first (lexicographically first
list of command IDs), mismatch (example index and cell index where first
disagrees), probes (selected sorted pair of cell indices), and buckets
(16 joint counts in order of color pairs 00,01,02,03,10,...,33)."""


def _apply(program, board):
    for command in program:
        board = _transform(command, board)
    return board


def _programs(examples):
    """Enumerate feasible sequences using shared immutable board transitions."""
    step = lru_cache(maxsize=90000)(_transform)
    starts = [tuple(map(int, row["board"])) for row in examples]
    records = [row["observed"] for row in examples]

    def enumerate_prefix(prefix, unused, states):
        if len(prefix) == 4:
            wrong = None
            for sample, (state, known) in enumerate(zip(states, records)):
                for cell, color in known:
                    if state[cell] != color:
                        if wrong is not None:
                            return
                        wrong = [sample, cell]
            if wrong is not None:
                yield prefix, wrong
            return
        for command in unused:
            yield from enumerate_prefix(prefix + (command,),
                                        tuple(value for value in unused if value != command),
                                        [step(command, row) for row in states])

    return list(enumerate_prefix((), tuple(range(len(_COMMANDS))), starts))


def _induction(seed, variant):
    rng = random.Random(f"NOEMA/v5.2/induction/{seed}/{variant}")
    for _ in range(24):
        program = rng.sample(range(len(_COMMANDS)), 4)
        if sum(command >= 7 for command in program) < 2:
            continue
        examples = []
        for sample in range(3):
            board = tuple(rng.choices(range(4), weights=[5 + sample, 3, 3, 2], k=len(_CELLS)))
            transformed = _apply(program, board)
            observed = [[cell, transformed[cell]] for cell in sorted(rng.sample(_CELLS, 3 + variant % 2))]
            examples.append({"board": "".join(map(str, board)), "observed": observed})
        cell = rng.choice(rng.choice(examples)["observed"])
        cell[1] = rng.choice([color for color in range(4) if color != cell[1]])
        feasible = _programs(examples)
        if not 6 <= len(feasible) <= 180:
            continue
        new_board = tuple(rng.choices(range(4), weights=[4, 3, 3, 2], k=len(_CELLS)))
        probes = sorted(rng.sample(_CELLS, 8))
        outcomes = [_apply(sequence, new_board) for sequence, _ in feasible]
        ranked = []
        for a, b in combinations(probes, 2):
            buckets = [0] * 16
            for outcome in outcomes:
                buckets[4*outcome[a] + outcome[b]] += 1
            ranked.append((max(buckets), sum(n*n for n in buckets), [a, b], buckets))
        worst, _, chosen, buckets = min(ranked)
        if worst == len(feasible):
            continue
        first, mismatch = feasible[0]
        return ({"examples": examples, "query_board": "".join(map(str, new_board)), "probe_cells": probes},
                {"count": len(feasible), "first": list(first), "mismatch": mismatch,
                 "probes": chosen, "buckets": buckets})
    raise ValueError(f"No nontrivial induction instance for seed {seed}, variant {variant}")


_DESIGN_RULES = """Choose a single set of upgrades before learning which scenario occurs.
stations are numbered from 0 to n-1, source 0 and destination n-1. Each
directed arc is [source,destination,base_capacity,fee_per_unit]. Flow is
integer and conserved at intermediate stations. Each upgrade is
[arc_index, extra_capacity, fee_delta, purchase_price, prerequisite_ids].
Arc indices and upgrade IDs are zero based. Buy at most max_upgrades upgrades
within budget. All prerequisites of every purchased upgrade must be purchased.
No pair in conflicts can both be purchased. Upgrades to the same arc add
their capacity and fee effects. Purchase prices are paid once.

Each scenario is [demand, disabled_arc_indices, fee_overrides], where each
fee_overrides row [arc_index,added_fee] adds that fee per unit in this scenario.
Disable its listed arcs completely even if upgraded. In each scenario send
as many units as possible up to demand, then minimize shipping cost among
flows sending that many units. Negative shipping fees are allowed. A scenario
shortfall is demand less the units sent. Its expense is purchase price plus
shipping cost plus penalty times shortfall.

Rank upgrade sets by the five integers
[worst_shortfall, sum_shortfalls, worst_expense, sum_expenses, purchase_price]
in ascending lexicographic order. Ties use the lexicographically smallest
sorted list of selected upgrade IDs. Return plan (the selected list), objective
(the five numbers), scenarios (rows [units_sent,shipping_cost] for the chosen
plan in scenario order), count (number of sets tied on all five numbers), and
fallback (an object with plan and objective after the named barred_upgrade
is made unavailable). Scenarios remain unchanged in the fallback."""


def _design(seed, variant):
    rng = random.Random(f"NOEMA/v5.2/design/{seed}/{variant}")
    n = 7 + variant % 2
    arcs = [[u, v, rng.randrange(1, 6), rng.randrange(-4, 9)]
            for u in range(n-1) for v in range(u+1, n)
            if v == u+1 or rng.random() < .62]
    rng.shuffle(arcs)
    upgrades = []
    for i in range(11 + variant):
        arc = rng.choice([index for index, row in enumerate(arcs)
                          if row[0] == 0 or row[1] == n-1]) if i < 5 else rng.randrange(len(arcs))
        upgrades.append([arc, rng.randrange(1, 5), rng.randrange(-4, 3), rng.randrange(1, 6),
                         [rng.randrange(i)] if i and rng.random() < .22 else []])
    conflicts = [list(pair) for pair in rng.sample(list(combinations(range(len(upgrades)), 2)), 5)]
    scenarios = [[rng.randrange(8, 15), rng.sample(range(len(arcs)), 2+i % 2),
                  [[index, rng.randrange(-3, 7)] for index in rng.sample(range(len(arcs)), 3)]]
                 for i in range(4+variant % 2)]
    limit, budget, penalty = 4, 10 + variant, 12 + variant
    candidates = []
    for count in range(limit+1):
        for chosen in combinations(range(len(upgrades)), count):
            keys = set(chosen)
            if any(set(upgrades[i][4]) - keys for i in keys) or any(set(pair) <= keys for pair in conflicts):
                continue
            cost = sum(upgrades[i][3] for i in chosen)
            if cost > budget:
                continue
            configured = [row[:] for row in arcs]
            for i in chosen:
                arc, extra, fee, _, _ = upgrades[i]
                configured[arc][2] += extra
                configured[arc][3] += fee
            results, gaps, expenses = [], [], []
            for demand, blocked, fees in scenarios:
                graph = [row[:] for row in configured]
                for i in blocked:
                    graph[i][2] = 0
                for i, delta in fees:
                    graph[i][3] += delta
                (sent, shipping), = _transport({"n": n, "arcs": graph, "queries": [[demand, -1, 0]]}, 0)
                gap = demand - sent
                gaps.append(gap)
                expenses.append(cost + shipping + penalty * gap)
                results.append([sent, shipping])
            objective = (max(gaps), sum(gaps), max(expenses), sum(expenses), cost)
            candidates.append((objective, chosen, results))
    rank, plan, outcome = min(candidates)
    barred = rng.choice(plan) if plan else rng.randrange(len(upgrades))
    alt, alternate, _ = min(row for row in candidates if barred not in row[1])
    return ({"n": n, "arcs": arcs, "upgrades": upgrades, "conflicts": conflicts,
             "max_upgrades": limit, "budget": budget, "penalty": penalty, "scenarios": scenarios,
             "barred_upgrade": barred},
            {"plan": list(plan), "objective": list(rank), "scenarios": outcome,
             "count": sum(row[0] == rank for row in candidates),
             "fallback": {"plan": list(alternate), "objective": list(alt)}})


def generate(seed):
    cases = []
    commands = "\n".join(f"{i}. {rule}" for i, rule in enumerate(_COMMANDS))
    for index in range(8):
        if index < 4:
            instance, answer = _induction(seed, index)
            title, instruction = "Identify a corrupted program", _INDUCTION_RULES + "\n\nCommands\n" + commands
        else:
            instance, answer = _design(seed, index - 4)
            title, instruction = "Robust upgrades with network recourse", _DESIGN_RULES
        prompt = (f"{title}\n\n{instruction}\n\nInput (JSON)\n"
                  + json.dumps(instance, separators=(",", ":"), ensure_ascii=False)
                  + '\n\nReturn only one JSON object with the key "answer", containing the requested fields.')
        identifiers = ("R01", "R02", "R03", "R04", "R05", "R09", "R10", "R11")
        cases.append({"id": identifiers[index], "category": "reasoning", "title": title,
                      "difficulty": "expert", "version": "5.2-pilot2", "seed": seed, "prompt": prompt,
                      "max_tokens": 12000, "timeout": 360,
                      "metadata": {"task_type": "private_frontier_pilot",
                                   "family": "inverse_grid_program" if index < 4 else "robust_network_design"},
                      "_answer": answer})
    return cases


reference = schema.reference
grade = schema.grade
