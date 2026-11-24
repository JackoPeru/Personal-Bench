"""NOEMA-100 v1.3: deterministic, adversarial compositional reasoning R01-R20.

Every private oracle is recomputed from the complete generated instance by an
exhaustive search, shortest-path algorithm, or exact integer/rational arithmetic.
Neither planted witnesses nor solver annotations are exported in public_case().
Expected model response: one valid JSON object with the sole key "answer".
"""
from __future__ import annotations

from collections import deque
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
import heapq
import json
import math
import random
from typing import Any

_CATEGORY = "reasoning"
_LETTERS = "ABCDEFGHIJKL"


def _rng(seed: int, index: int) -> random.Random:
    return random.Random(((seed & ((1 << 64) - 1)) * 0x9E3779B185EBCA87
                         + index * 0xD1B54A32D192ED03) & ((1 << 128) - 1))


def _make(index: int, seed: int, title: str, prompt: str, answer: Any,
          *, max_tokens: int = 1800, timeout: int = 120,
          complexity: dict | None = None) -> dict:
    return {
        "id": f"R{index:02d}", "title": title, "category": _CATEGORY,
        "difficulty": "hard", "version": "1.3", "seed": seed,
        "prompt": prompt + '\nReturn only valid JSON with the key "answer"; do not include explanation.',
        "max_tokens": max_tokens, "timeout": timeout,
        "metadata": {"domain": "reasoning", "requires_external_data": False,
                     "output_format": "json"},
        "_answer": answer,
        "_complexity": complexity or {},
    }


def _r01(seed: int) -> dict:
    rng = _rng(seed, 1)
    planted = (0, 1, 3, 5, 8)
    forced = {(planted[i], planted[i + 1]): (rng.randint(2, 6), int(i in (0, 2)), rng.randint(0, 2))
              for i in range(4)}
    edges = dict(forced)
    for a in range(9):
        for b in range(a + 1, 9):
            if (a, b) not in edges and rng.random() < .62:
                edges[a, b] = (rng.randint(1, 9), rng.randint(0, 1), rng.randint(0, 3))
    budget = sum(forced[e][0] + forced[e][2] for e in forced) + rng.randint(3, 9)
    total = 0
    explored = 0

    def walk(node: int, spent: int, red: int, via: bool) -> None:
        nonlocal total, explored
        explored += 1
        if node == 8:
            total += int(red == 2 and via and spent <= budget)
            return
        for (u, v), (price, marked, toll) in edges.items():
            if u == node and spent + price + toll <= budget and red + marked <= 2:
                walk(v, spent + price + toll, red + marked, via or v in (3, 4))

    walk(0, 0, 0, False)
    assert total >= 1
    lines = [f"{_LETTERS[a]}->{_LETTERS[b]}: base={p}, red={r}, toll={t}"
             for (a, b), (p, r, t) in sorted(edges.items())]
    prompt = (
        "There are nine nodes A through I in a directed acyclic transport network. "
        "A path starts at A and ends at I; its expense is the sum of BOTH base "
        "and toll of every traversed edge. Count paths that have total expense "
        f"at most {budget}, use EXACTLY two red edges, and visit at least one "
        "of D or E (visiting both is allowed). The endpoints A/I do not count "
        "as visiting D/E. All arcs are below, and paths may follow only listed arcs:\n"
        + "\n".join(lines) + "\nAnswer with the integer count."
    )
    return _make(1, seed, "Budgeted routes with compulsory waypoints", prompt, total,
                 complexity={"nodes": 9, "edges": len(edges), "constraints": 3, "dfs_nodes": explored})


def _r02(seed: int) -> dict:
    rng = _rng(seed, 2)
    people = "ABCDEFG"
    planted = tuple(rng.sample(people, 7))
    allowed = []
    for i in range(7):
        allowed.append(tuple(sorted(p for p in people
                                    if p == planted[i] or rng.random() < .54)))
    order = []
    for _ in range(4):
        a, b = sorted(rng.sample(people, 2), key=planted.index)
        if (a, b) not in order:
            order.append((a, b))
    # Generate a nonadjacent rivalry without excluding the planted witness.
    nonadjacent_pairs = [(planted[i], planted[j]) for i in range(7)
                         for j in range(i + 2, 7)]
    rivals = sorted(rng.sample(nonadjacent_pairs, 2))
    trained = set(rng.sample(people, 3)) | {planted[2], planted[5]}
    valid = []
    for arrangement in permutations(people):
        pos = {person: arrangement.index(person) for person in people}
        if not all(arrangement[i] in allowed[i] for i in range(7)):
            continue
        if any(pos[a] >= pos[b] for a, b in order):
            continue
        if any(abs(pos[a] - pos[b]) == 1 for a, b in rivals):
            continue
        if not all(arrangement[j] in trained for j in (2, 5)):
            continue
        valid.append("".join(arrangement))
    assert valid
    prompt = (
        "Assign seven distinct workers A-G to seven ordered shifts 1..7, "
        "one worker per shift and every worker used exactly once. Eligibility:\n"
        + "\n".join(f"Shift {i + 1}: {''.join(row)}" for i, row in enumerate(allowed))
        + "\nPrecedence rules: " + "; ".join(f"{a} before {b}" for a, b in order)
        + "\nRival pairs (cannot occupy consecutive shifts): "
        + ", ".join("".join(pair) for pair in rivals)
        + f"\nShifts 3 AND 6 must each be staffed by a trained worker; "
        f"the trained set is {''.join(sorted(trained))}. "
        "Count all complete valid schedules and return the lexicographically "
        "smallest seven-letter schedule read from shift 1 to 7. "
        'Answer as {"answer":{"count":integer,"first":"ABCDEFG"}}.'
    )
    return _make(2, seed, "Constrained staffing with rivalries", prompt,
                 {"count": len(valid), "first": min(valid)},
                 complexity={"candidates": math.factorial(7), "constraints": 4,
                             "precedences": len(order), "rivalries": len(rivals)})


def _r03(seed: int) -> dict:
    rng = _rng(seed, 3)
    vertices = "ABCDEFGHIJ"
    planted = set(rng.sample("AB", 1) + rng.sample("CD", 1) + rng.sample("EFGHIJ", 3))
    choices = [(u, v) for u in range(10) for v in range(u + 1, 10)
               if vertices[u] in planted or vertices[v] in planted]
    edges = sorted(rng.sample(choices, 20))
    weights = [rng.randint(1, 9) for _ in vertices]
    feasible = []
    for bits in range(1 << 10):
        chosen = "".join(vertices[i] for i in range(10) if bits >> i & 1)
        if sum(v in chosen for v in "AB") != 1:
            continue
        if sum(v in chosen for v in "EFGHIJ") > 3:
            continue
        if all(bits >> u & 1 or bits >> v & 1 for u, v in edges):
            feasible.append((sum(weights[i] for i in range(10) if bits >> i & 1),
                             len(chosen), chosen))
    assert feasible
    best = min(feasible)
    prompt = (
        "Each undirected edge AB means its two endpoints must be monitored: "
        "an edge is covered whenever AT LEAST one endpoint has a sensor. "
        "Place sensors on vertices A-J subject to ALL constraints: cover every "
        "edge; place exactly one sensor among A and B; place at most three "
        "sensors among E,F,G,H,I,J. Sensors have different installation costs "
        f"(A..J): {', '.join(map(str, weights))}. "
        "Minimize TOTAL cost, then number of sensors, then the alphabetical "
        "string of selected vertices. Edges:\n"
        + ", ".join(vertices[a] + vertices[b] for a, b in edges)
        + "\nAnswer with the alphabetically ordered chosen vertex string."
    )
    return _make(3, seed, "Cost-optimal vertex monitoring with quotas", prompt, best[2],
                 complexity={"candidates": 1 << 10, "edges": len(edges), "constraints": 4})


def _r04(seed: int) -> dict:
    rng = _rng(seed, 4)
    times = sorted(rng.sample(range(2, 28), 6))
    friction = rng.randint(2, 5)
    forbidden = (0, 3)  # The two hikers can cross individually, not together.
    # State: left-mask, flashlight side, number of returns so far.
    initial = ((1 << 6) - 1, 0, 0)
    frontier = [(0, initial)]
    dist = {initial: 0}
    goal = None
    relaxed = 0
    while frontier:
        cost, (mask, side, returns) = heapq.heappop(frontier)
        if dist[(mask, side, returns)] != cost:
            continue
        if mask == 0 and side == 1:
            goal = cost
            break
        available = [i for i in range(6) if bool(mask >> i & 1) == (side == 0)]
        for size in (1, 2):
            for group in combinations(available, size):
                if all(x in group for x in forbidden):
                    continue
                new_returns = returns + (side == 1)
                if new_returns > 5:
                    continue
                new_mask = mask
                for i in group:
                    new_mask ^= 1 << i
                step = max(times[i] for i in group) + (friction if side == 1 else 0)
                target = (new_mask, 1 - side, new_returns)
                if cost + step < dist.get(target, 10**12):
                    dist[target] = cost + step
                    relaxed += 1
                    heapq.heappush(frontier, (cost + step, target))
    assert goal is not None
    prompt = (
        "Six hikers A-F must all cross from the left to the right bank. "
        "One flashlight must accompany every crossing (one or two people, "
        "never zero); its holder can bring it back. All crossing times are "
        "the MAX of the group's individual times. Every RIGHT-to-LEFT trip "
        f"has an ADDITIONAL penalty of {friction} minutes. A and D cannot "
        "cross together as a two-person group, in either direction; each "
        "may travel alone or with someone else. There may be no more than "
        "five RIGHT-to-LEFT trips in total. Hiker times A-F: "
        + ", ".join(map(str, times))
        + ". Initially all six and the flashlight are left, and they must "
        "all finish right with the flashlight. Find the minimum total minutes."
    )
    return _make(4, seed, "Penalized bridge crossing with prohibited pair", prompt, goal,
                 complexity={"people": 6, "state_bound": 64 * 2 * 6,
                             "relaxations": relaxed, "constraints": 3})


def _r05(seed: int) -> dict:
    rng = _rng(seed, 5)
    upper = 25000 + 1000 * rng.randint(0, 10)
    planted = rng.randint(300, upper)
    residues = {7: planted % 7, 11: planted % 11}
    digit_mod = sum(map(int, str(planted))) % 5
    # If the witness fails the (XOR) terminal-digit predicate, use another.
    def qualifies(x: int) -> bool:
        digits = str(x)
        ends = (x % 2 == 0) != (x % 5 == 0)
        return (all(x % m == r for m, r in residues.items())
                and sum(map(int, digits)) % 5 == digit_mod
                and all(a != b for a, b in zip(digits, digits[1:]))
                and ends)
    hits = [x for x in range(upper + 1) if qualifies(x)]
    # The mod/digit filters are purposely selective; 0 is an exact valid count,
    # but require an informative positive set for every benchmark seed.
    if not hits:
        digit_mod = next(v for v in range(5)
                         if any(
                             all(x % m == r for m, r in residues.items())
                             and sum(map(int, str(x))) % 5 == v
                             and all(a != b for a, b in zip(str(x), str(x)[1:]))
                             and ((x % 2 == 0) != (x % 5 == 0))
                             for x in range(upper + 1)))
        hits = [x for x in range(upper + 1) if qualifies(x)]
    assert hits
    prompt = (
        f"Find integers x in the INCLUSIVE range 0..{upper} meeting ALL rules: "
        f"x mod 7 = {residues[7]}; x mod 11 = {residues[11]}; "
        f"sum of base-10 digits mod 5 = {digit_mod}; "
        "no two adjacent decimal digits are equal; and EXACTLY ONE of "
        "'x is even' and 'x is divisible by 5' is true (exclusive OR). "
        "For x=0, the decimal expansion is the single digit '0'. "
        "Count the qualifying integers and provide the smallest. "
        'Answer with fields count (integer) and smallest (integer).'
    )
    return _make(5, seed, "Modular search with digit automata and XOR", prompt,
                 {"count": len(hits), "smallest": hits[0]},
                 complexity={"search_space": upper + 1, "constraints": 5})


def _causal(exogenous: dict[str, int], changes: dict[str, int]) -> dict[str, int]:
    v = dict(exogenous)
    v.update(changes)
    equations = (
        ("A", lambda s: s["U"] ^ s["V"]),
        ("B", lambda s: (s["A"] & s["W"]) ^ s["T"]),
        ("C", lambda s: s["B"] ^ s["V"] ^ s["U"]),
        ("D", lambda s: (s["C"] | (1 - s["U"])) & (s["W"] ^ s["T"])),
        ("E", lambda s: s["D"] ^ s["A"] ^ s["T"]),
        ("F", lambda s: (s["E"] & s["C"]) | (s["B"] & (1 - s["W"]))),
        ("G", lambda s: s["F"] ^ s["D"] ^ s["V"]),
        ("H", lambda s: (s["G"] & s["E"]) ^ s["B"]),
    )
    for variable, calculate in equations:
        if variable not in changes:
            v[variable] = calculate(v)
    return v


def _r06(seed: int) -> dict:
    rng = _rng(seed, 6)
    exogenous = {name: rng.randint(0, 1) for name in "UVWT"}
    b_override, f_override, d_override, c_override = [rng.randint(0, 1) for _ in range(4)]
    worlds = (
        ("factual", {}),
        ("do_b_f", {"B": b_override, "F": f_override}),
        ("do_a_d", {"A": 1 - exogenous["U"], "D": d_override}),
        ("do_c", {"C": c_override}),
    )
    answer = {}
    for world, replacements in worlds:
        value = _causal(exogenous, replacements)
        answer[world] = "".join(str(value[name]) for name in "EGH")
    prompt = (
        "Evaluate an ACYCLIC binary structural causal model. Every variable is "
        "0 or 1; XOR is exclusive OR, AND and OR are Boolean, NOT x=1-x. "
        "Equations evaluated in listed order: "
        "A=U XOR V; B=(A AND W) XOR T; C=B XOR V XOR U; "
        "D=(C OR (NOT U)) AND (W XOR T); E=D XOR A XOR T; "
        "F=(E AND C) OR (B AND (NOT W)); G=F XOR D XOR V; "
        "H=(G AND E) XOR B. Exogenous values: "
        + ", ".join(f"{k}={v}" for k, v in exogenous.items())
        + ". Evaluate four worlds: factual (no intervention), "
        f"do(B={b_override},F={f_override}), "
        f"do(A={1-exogenous['U']},D={d_override}), "
        f"and do(C={c_override}). "
        "In each intervention REPLACE exactly the named equations, keep "
        "all exogenous values, and recompute all other equations downstream "
        "in their given order. Report the FINAL E,G,H values as a three-character "
        "bit string EGH per world. "
        "Answer with fields factual, do_b_f, do_a_d, do_c."
    )
    return _make(6, seed, "Nested counterfactual interventions", prompt, answer,
                 complexity={"equations": 8, "worlds": 4, "evaluations": 32})


def _truth_value(kind: int, q: tuple[int, ...], bits: tuple[int, ...]) -> bool:
    a, b, c, d = (bool(bits[i]) for i in q)
    if kind == 0:
        return (a != b) and (c or not d)
    if kind == 1:
        return (a and not b) or (c != d)
    if kind == 2:
        return sum((a, b, c, d)) == 2
    if kind == 3:
        return (not a or b) and (c != d)
    return (a == b) != (c and not d)


def _truth_text(kind: int, values: list[str]) -> str:
    a, b, c, d = values
    return (
        f"(({a} XOR {b}) AND ({c} OR NOT {d}))",
        f"(({a} AND NOT {b}) OR ({c} XOR {d}))",
        f"(exactly two of {a},{b},{c},{d} are knights)",
        f"(({a} IMPLIES {b}) AND ({c} XOR {d}))",
        f"(({a} IFF {b}) XOR ({c} AND NOT {d}))",
    )[kind]


def _r07(seed: int) -> dict:
    rng = _rng(seed, 7)
    people = "PQRSTUV"
    planted = tuple(rng.randint(0, 1) for _ in people)
    rules = []
    for i in range(7):
        kind = rng.randrange(5)
        indices = tuple(rng.sample(range(7), 4))
        negated = _truth_value(kind, indices, planted) != bool(planted[i])
        rules.append((kind, indices, negated))
    solutions = []
    for bits in product((0, 1), repeat=7):
        if all((_truth_value(kind, indices, bits) != negated) == bool(bits[i])
               for i, (kind, indices, negated) in enumerate(rules)):
            solutions.append("".join(map(str, bits)))
    assert solutions
    lines = []
    for name, (kind, indices, negated) in zip(people, rules):
        expression = _truth_text(kind, [people[j] for j in indices])
        lines.append(f"{name} says: {'NOT ' if negated else ''}{expression}")
    prompt = (
        "Seven inhabitants P,Q,R,S,T,U,V are either knights (always tell "
        "the truth) or knaves (always lie). Every statement's atoms refer "
        "only to whether each named inhabitant is a knight. Logical operators: "
        "XOR=exactly one true, IFF=both sides equal, IMPLIES=(NOT left) OR right. "
        "Outer NOT negates the WHOLE enclosed expression. All seven statements "
        "must agree with the speaker's type:\n"
        + "\n".join(lines)
        + "\nCount all logically consistent seven-bit assignments in PQRSTUV "
        "order (1 knight, 0 knave), find the lexicographically smallest, and "
        "report the maximum number of knights in ANY valid assignment. "
        "Answer with fields count, first and max_knights."
    )
    return _make(7, seed, "Seven simultaneous nested truth claims", prompt,
                 {"count": len(solutions), "first": min(solutions),
                  "max_knights": max(s.count("1") for s in solutions)},
                 complexity={"assignments": 1 << 7, "statements": 7, "operator_depth": 3})



def _r08(seed: int) -> dict:
    rng = _rng(seed, 8)
    cells = [rng.randrange(5) for _ in range(15)]
    first = "".join(map(str, cells))
    rounds = rng.randint(12, 17)
    for t in range(1, rounds + 1):
        original = tuple(cells)
        nxt = []
        for i in range(15):
            if t % 2:
                val = (original[(i - 1) % 15] + 2 * original[i]
                       + original[(i + 1) % 15] + i % 3)
            else:
                val = (2 * original[(i - 2) % 15]
                       + original[i] * original[(i + 1) % 15]
                       + 3 * original[(i + 2) % 15] + (t % 5))
            nxt.append((val + int(i % 4 == t % 4)) % 5)
        cells = nxt
    outcome = {"ring": "".join(map(str, cells)),
               "checksum": sum((i + 1) * cell for i, cell in enumerate(cells)),
               "unequal_neighbors": sum(cells[i] != cells[(i + 1) % 15]
                                        for i in range(15))}
    prompt = (
        "A circular ring has 15 cells indexed 0..14, each taking a value 0..4. "
        "Indices wrap modulo 15. Every round updates ALL cells simultaneously "
        "from the OLD ring; t is the 1-based round number. For ODD t, "
        "candidate_i = old[i-1] + 2*old[i] + old[i+1] + (i mod 3). "
        "For EVEN t, candidate_i = 2*old[i-2] + old[i]*old[i+1] "
        "+ 3*old[i+2] + (t mod 5). In BOTH cases, "
        "new[i] = (candidate_i + bonus_i) mod 5, where bonus_i=1 exactly "
        "when (i mod 4)==(t mod 4), else 0. Initial 15-digit ring: "
        f"{first}. After exactly {rounds} rounds compute the final 15-digit "
        "ring, checksum=sum((i+1)*ring[i]) across i=0..14, and the number "
        "of adjacent circular pairs (i,(i+1) mod 15) with DIFFERENT values. "
        "Answer with fields ring, checksum, unequal_neighbors."
    )
    return _make(8, seed, "Alternating nonlinear cellular automaton", prompt,
                 outcome, complexity={"cells": 15, "rounds": rounds,
                                      "updates": 15 * rounds, "constraints": 3})


def _r09(seed: int) -> dict:
    rng = _rng(seed, 9)
    planted = (0, 1, 3, 5, 8)
    forced = {(u, v): (rng.randint(2, 6), int(i in (0, 2)))
              for i, (u, v) in enumerate(zip(planted, planted[1:]))}
    edges = dict(forced)
    for u in range(9):
        for v in range(9):
            if u == v or (u, v) in edges:
                continue
            probability = .49 if u < v else .11
            if rng.random() < probability:
                edges[u, v] = rng.randint(1, 10), rng.randint(0, 1)
    max_edges = 7
    options = []
    explored = 0

    def dfs(u: int, seen: int, path: str, cost: int, blues: int, via: bool) -> None:
        nonlocal explored
        explored += 1
        if u == 8:
            if blues == 2 and via:
                options.append((cost, path))
            return
        if len(path) - 1 >= max_edges:
            return
        for (a, b), (w, blue) in edges.items():
            if a == u and not (seen >> b & 1) and blues + blue <= 2:
                dfs(b, seen | (1 << b), path + _LETTERS[b], cost + w,
                    blues + blue, via or b in (3, 4))
    dfs(0, 1, "A", 0, 0, False)
    assert options
    minimum = min(cost for cost, _ in options)
    winners = sorted(path for cost, path in options if cost == minimum)
    prompt = (
        "In a directed network with vertices A-I, find SIMPLE paths from A to I "
        "(never visit a vertex twice). The path must use exactly TWO blue edges, "
        "visit at least one of D/E, and traverse no more than seven edges. "
        "A path is allowed to return to lower-letter vertices if an arrow "
        "explicitly permits it. All arcs below specify traversal cost and "
        "whether blue=1:\n"
        + "\n".join(f"{_LETTERS[u]}->{_LETTERS[v]} cost={w} blue={blue}"
                    for (u, v), (w, blue) in sorted(edges.items()))
        + "\nAmong all qualifying paths minimize total cost, count HOW MANY "
        "distinct qualifying paths attain that minimum, and return the "
        "lexicographically smallest path among minimum-cost paths. "
        "Answer with fields cost, count, path."
    )
    return _make(9, seed, "Cycle-safe cheapest routes with counted ties", prompt,
                 {"cost": minimum, "count": len(winners), "path": winners[0]},
                 complexity={"nodes": 9, "edges": len(edges), "constraints": 4,
                             "explored_states": explored})


def _r10(seed: int) -> dict:
    rng = _rng(seed, 10)
    codes = ["".join(p) for p in permutations("012345678", 5)]
    secret = rng.choice(codes)
    guesses = rng.sample([x for x in codes if x != secret], 6)

    def feedback(guess: str, code: str) -> tuple[int, int]:
        exact = sum(a == b for a, b in zip(guess, code))
        misplaced = len(set(guess) & set(code)) - exact
        return exact, misplaced

    forged = rng.randrange(6)
    clues = [(g, *feedback(g, secret)) for g in guesses]
    actual = clues[forged][1:]
    # Do not plant a syntactically impossible forged clue, such as four
    # exact plus one misplaced with distinct digits. It must remain plausible
    # for at least one different valid code.
    feasible_feedback = {feedback(guesses[forged], candidate)
                         for candidate in codes}
    alternative = rng.choice(sorted(feasible_feedback - {actual}))
    clues[forged] = (guesses[forged], *alternative)
    possible = [code for code in codes
                if sum(feedback(g, code) == (a, b) for g, a, b in clues) == 5]
    assert secret in possible
    prompt = (
        "A five-digit secret code uses FIVE DIFFERENT digits drawn from 0..8, "
        "and may begin with zero. For a guess, 'exact' is the number of digits "
        "at their correct positions; 'misplaced' is the number of other digits "
        "shared by guess and code, excluding exact matches. EXACTLY ONE of "
        "the following SIX feedback rows is corrupted; the other five rows "
        "are completely correct. The corrupted row need not be identified, "
        "and it could be any one of the six:\n"
        + "\n".join(f"{guess}: exact={a}, misplaced={b}" for guess, a, b in clues)
        + "\nHow many distinct codes satisfy exactly five of six feedback rows? "
        "Give that count and the lexicographically smallest five-character code "
        "(retain any leading zero). Answer with fields count and first."
    )
    return _make(10, seed, "Mastermind with one adversarial false clue", prompt,
                 {"count": len(possible), "first": min(possible)},
                 complexity={"candidate_codes": len(codes), "clues": 6,
                             "corrupted_clues": 1})


def _r11(seed: int) -> dict:
    rng = _rng(seed, 11)
    moves = {
        "P": (1, 0, 2, 1), "Q": (0, 1, 1, 2),
        "R": (2, 1, 0, 1), "S": (1, 2, 1, 0),
    }
    start = tuple(rng.randrange(5) for _ in range(4))

    def apply(state: tuple[int, ...], action: str) -> tuple[int, ...]:
        return tuple((x + dx) % 5 for x, dx in zip(state, moves[action]))

    for _ in range(100):
        seq = []
        state = start
        visited = {state}
        for _ in range(rng.randint(6, 9)):
            eligible = [x for x in moves if not seq or seq[-1] != x]
            action = rng.choice(eligible)
            seq.append(action)
            state = apply(state, action)
            visited.add(state)
        if state != start:
            break
    else:
        raise RuntimeError("Could not plant a reachable nontrivial lock target")
    target = state
    forbidden = set()
    while len(forbidden) < 16:
        candidate = tuple(rng.randrange(5) for _ in range(4))
        if candidate not in visited and candidate != start and candidate != target:
            forbidden.add(candidate)

    states = deque([(start, "", "")])
    seen = {(start, "")}
    best = None
    while states:
        state, last, seq = states.popleft()
        if state == target:
            best = seq
            break
        for action in "PQRS":
            if action == last:
                continue
            nxt = apply(state, action)
            key = nxt, action
            if nxt not in forbidden and key not in seen:
                seen.add(key)
                states.append((nxt, action, seq + action))
    assert best is not None
    prompt = (
        "A lock has four dials, each with residues 0..4. Pressing a button "
        "adds the specified four-component vector MODULO 5: "
        "P=(1,0,2,1), Q=(0,1,1,2), R=(2,1,0,1), S=(1,2,1,0). "
        "You may not press the SAME button on two CONSECUTIVE moves. "
        "The dials may not ENTER any forbidden state after a press; "
        "the start is allowed. "
        f"Start: {start}. Target: {target}. Forbidden states:\n"
        + "\n".join("(" + ",".join(map(str, row)) + ")" for row in sorted(forbidden))
        + "\nFind the minimum number of presses to the exact target. Among "
        "minimum-length valid sequences, choose the lexicographically smallest "
        "sequence using P<Q<R<S. Answer with fields presses and sequence."
    )
    return _make(11, seed, "Forbidden-state modular lock with move memory", prompt,
                 {"presses": len(best), "sequence": best},
                 complexity={"dial_states": 5 ** 4, "memory_states": 5,
                             "forbidden": len(forbidden), "search_states": len(seen)})


def _r12(seed: int) -> dict:
    rng = _rng(seed, 12)
    count = 13
    weights = [rng.randint(2, 20) for _ in range(count)]
    profits = [rng.randint(9, 48) for _ in range(count)]
    # Plant a feasible five-set without neighboring indices.
    planted = rng.choice([
        xs for xs in combinations(range(1, count + 1), 5)
        if all(b - a > 1 for a, b in zip(xs, xs[1:]))
    ])
    red = set(rng.sample(list(planted), 2))
    red |= set(rng.sample([i for i in range(1, count + 1) if i not in planted], 4))
    special = set(rng.sample(range(1, count + 1), 4)) | {planted[2]}
    forbidden_candidates = [
        (a, b) for a, b in combinations(range(1, count + 1), 2)
        if not (a in planted and b in planted)
    ]
    conflicts = sorted(rng.sample(forbidden_candidates, 3))
    target = sum(weights[i - 1] for i in planted)
    valid = []
    for chosen in combinations(range(1, count + 1), 5):
        if any(b == a + 1 for a, b in zip(chosen, chosen[1:])):
            continue
        if len(red.intersection(chosen)) != 2 or not special.intersection(chosen):
            continue
        if any(set(pair).issubset(chosen) for pair in conflicts):
            continue
        if sum(weights[i - 1] for i in chosen) == target:
            valid.append((sum(profits[i - 1] for i in chosen), chosen))
    assert valid
    maximum = max(profit for profit, _ in valid)
    best = min(ids for profit, ids in valid if profit == maximum)
    prompt = (
        "Select exactly FIVE of thirteen bins (numbers 1..13). "
        f"Their weights must sum to EXACTLY {target}. "
        "No two chosen bin numbers may be consecutive. Exactly TWO chosen "
        f"bins must be from the RED group {sorted(red)}, at least ONE "
        f"must be from special group {sorted(special)}, and for each "
        "forbidden pair you may select AT MOST one member: "
        + ", ".join(f"({a},{b})" for a, b in conflicts)
        + ". Weights for bins 1..13: " + ", ".join(map(str, weights))
        + ". Profits for bins 1..13: " + ", ".join(map(str, profits))
        + ". Maximize total profit, breaking ties by lexicographically "
        "smallest INCREASING list of five bin numbers. "
        "Answer with fields profit (integer) and bins (array of five integers)."
    )
    return _make(12, seed, "Exact knapsack under category and conflict quotas", prompt,
                 {"profit": maximum, "bins": list(best)},
                 complexity={"candidates": math.comb(13, 5), "constraints": 5})


def _r13(seed: int) -> dict:
    rng = _rng(seed, 13)
    candidates = "ABCDEF"
    ballots = [(rng.randint(1, 13), "".join(rng.sample(candidates, 6)))
               for _ in range(14)]
    active = set(candidates)
    eliminated = []
    final_tally = {}
    for round_no in range(1, 6):
        counts = {person: 0 for person in active}
        for weight, ranking in ballots:
            counts[next(person for person in ranking if person in active)] += weight
        if len(active) == 2:
            final_tally = dict(counts)
        minimum = min(counts.values())
        low = [name for name in active if counts[name] == minimum]
        loser = (max(low) if round_no % 2 == 1 else min(low))
        eliminated.append(loser)
        active.remove(loser)
    winner = next(iter(active))
    assert len(final_tally) == 2
    margin = final_tally[winner] - next(v for k, v in final_tally.items() if k != winner)
    prompt = (
        "A six-candidate A-F instant-runoff election contains the following "
        "weighted ballot groups. Each group represents the listed number of "
        "identical voters, each ranking ALL six candidates. In each round, "
        "allocate every ballot to its highest-ranked STILL-ACTIVE candidate, "
        "then eliminate exactly one candidate with the fewest votes. On ODD "
        "round numbers (1,3,5), eliminate the ALPHABETICALLY LAST tied loser; "
        "on EVEN rounds (2,4), eliminate the ALPHABETICALLY FIRST tied loser. "
        "Never stop early, even if someone already has a majority; stop only "
        "when one candidate remains. Ballot groups:\n"
        + "\n".join(f"{weight} voters: {ranking}" for weight, ranking in ballots)
        + "\nReturn the winner, the FIVE-letter elimination string in exact "
        "round order, and the winner's margin of votes in the TWO-CANDIDATE "
        "round before the final elimination (winner votes minus loser votes). "
        "Answer with fields winner, eliminated, final_margin."
    )
    return _make(13, seed, "Alternating tie-break instant-runoff election", prompt,
                 {"winner": winner, "eliminated": "".join(eliminated),
                  "final_margin": margin},
                 complexity={"candidates": 6, "ballot_groups": len(ballots), "rounds": 5})


def _r14(seed: int) -> dict:
    rng = _rng(seed, 14)
    colors = "RBG"
    bags = [[rng.randint(3, 8) for _ in colors] for _ in range(3)]
    priors = [rng.randint(1, 7) for _ in range(3)]
    observed = "RBGR"

    def likelihood(counts: list[int]) -> Fraction:
        total_prob = Fraction(0)
        # Sum over all 3^4 true-color sequences; sensor reports each intended
        # symbol correctly with probability 3/4, each other with 1/8.
        for actual in product(range(3), repeat=4):
            remaining = counts[:]
            chance = Fraction(1)
            for color_idx, seen in zip(actual, observed):
                amount = remaining[color_idx]
                if amount == 0:
                    chance = Fraction(0)
                    break
                chance *= Fraction(amount, sum(remaining))
                chance *= Fraction(3, 4) if colors[color_idx] == seen else Fraction(1, 8)
                remaining[color_idx] -= 1
            total_prob += chance
        return total_prob

    weighted = [prior * likelihood(counts)
                for prior, counts in zip(priors, bags)]
    denominator = sum(weighted)
    assert denominator > 0
    posterior = weighted[1] / denominator
    prompt = (
        "One of three bags X,Y,Z is chosen with PRIOR probabilities proportional "
        f"to weights X:Y:Z = {priors[0]}:{priors[1]}:{priors[2]}. "
        "Bag contents are given as counts (RED, BLUE, GREEN): "
        f"X={tuple(bags[0])}; Y={tuple(bags[1])}; Z={tuple(bags[2])}. "
        "Four objects are drawn sequentially WITHOUT replacement from the "
        "chosen bag. A noisy sensor reports the color of EACH draw independently: "
        "it reports the TRUE color with probability 3/4; for either of the "
        "OTHER TWO colors, the report probability is exactly 1/8 each. "
        "The four sensor reports, in order, are RED, BLUE, GREEN, RED. "
        "Compute the exact posterior probability that bag Y was selected. "
        "Answer as the fully reduced fraction string p/q (include /1)."
    )
    return _make(14, seed, "Bayesian noisy sequential evidence", prompt,
                 f"{posterior.numerator}/{posterior.denominator}",
                 complexity={"bags": 3, "observations": 4,
                             "latent_sequences": len(colors) ** 4, "exact_fraction": True})



def _r15(seed: int) -> dict:
    rng = _rng(seed, 15)
    modules = "ABCDEFGHIJ"
    suspects = set(rng.sample(list(modules), 3))
    healthy_candidates = [x for x in modules if x not in suspects]
    # Exclude only two safe modules, leaving a genuine hitting-set problem
    # over eight candidates instead of revealing almost every healthy one.
    unproblematic = rng.sample(healthy_candidates, 2)
    passed = [(unproblematic[0],), (unproblematic[1],),
              tuple(sorted(unproblematic))]
    failed = []
    for suspect in sorted(suspects):
        failed.append(tuple(sorted({suspect} |
                                   set(rng.sample(healthy_candidates, 2)))))
    for _ in range(9):
        required = rng.choice(sorted(suspects))
        others = rng.sample([x for x in modules if x != required],
                            rng.randint(2, 5))
        failed.append(tuple(sorted({required} | set(others))))
    forbidden = set().union(*(set(row) for row in passed))
    valid = []
    considered = 0
    for k in range(11):
        for chosen in combinations((x for x in modules if x not in forbidden), k):
            considered += 1
            chosen_set = set(chosen)
            if all(chosen_set.intersection(row) for row in failed):
                valid.append(chosen)
        if valid:
            break
    assert valid
    best = min(valid)
    prompt = (
        "In a system of ten modules A-J, a test PASSES if and only if NONE "
        "of the modules it uses is defective. A test FAILS if and only if "
        "AT LEAST ONE used module is defective. Tests are deterministic, "
        "and all ten modules may independently be defective or healthy. "
        "The FULL observed test list is:\n"
        + "\n".join(f"FAILED {i + 1}: {''.join(row)}"
                    for i, row in enumerate(failed))
        + "\n"
        + "\n".join(f"PASSED {i + 1}: {''.join(row)}"
                    for i, row in enumerate(passed))
        + "\nFind the minimum possible number of defective modules. "
        "Count EVERY distinct defective-module set of that minimum size "
        "consistent with ALL results, and return the alphabetically smallest "
        "increasing letter string among them. "
        "Answer with fields size, count and modules."
    )
    return _make(15, seed, "Minimal fault diagnosis with competing explanations", prompt,
                 {"size": len(best), "count": len(valid), "modules": "".join(best)},
                 complexity={"modules": 10, "failed": len(failed),
                             "passed": len(passed), "search_sets": considered})


def _r16(seed: int) -> dict:
    rng = _rng(seed, 16)
    vertices = "ABCDEFGHI"
    colors = "0123"
    planted = list("001112233")
    rng.shuffle(planted)
    possible_edges = [
        (a, b) for a in range(9) for b in range(a + 1, 9)
        if planted[a] != planted[b]
    ]
    edges = sorted(rng.sample(possible_edges, 18))
    forbidden = [rng.choice([x for x in colors if x != planted[i]])
                 for i in range(9)]
    valid = []
    considered = 0
    # Fixed global multiplicities reduce the candidate space, but local
    # edge constraints and vertex-specific forbidden colors still interact.
    for assignment in product(colors, repeat=9):
        considered += 1
        if assignment.count("0") != 2 or assignment.count("1") != 3:
            continue
        if any(assignment[i] == forbidden[i] for i in range(9)):
            continue
        if any(assignment[a] == assignment[b] for a, b in edges):
            continue
        valid.append("".join(assignment))
    assert "".join(planted) in valid
    prompt = (
        "Color vertices A-I of an UNDIRECTED graph using digits 0,1,2,3. "
        "Both endpoints of every edge must receive DIFFERENT digits. "
        "Each vertex has exactly one forbidden digit that it cannot take. "
        "Across the ENTIRE graph, color 0 must be used EXACTLY TWO times "
        "and color 1 EXACTLY THREE times. Colors 2 and 3 may appear any "
        "number of times consistent with nine total vertices. "
        "Edges (no other edges exist): "
        + ", ".join(vertices[a] + vertices[b] for a, b in edges)
        + "\nForbidden digit for vertices A-I in order: "
        + " ".join(forbidden)
        + "\nCount every valid complete coloring and report the "
        "lexicographically smallest nine-digit coloring in A-I order. "
        "Answer with fields count and first."
    )
    return _make(16, seed, "Global color quotas meet local graph constraints", prompt,
                 {"count": len(valid), "first": min(valid)},
                 complexity={"vertices": 9, "colors": 4, "edges": len(edges),
                             "naive_assignments": considered, "constraints": 4})


def _r17(seed: int) -> dict:
    rng = _rng(seed, 17)
    # Job = (ID, release, duration, deadline, reward, machine-mode).
    jobs = []
    for index in range(8):
        duration = rng.randint(2, 5)
        release = rng.randint(0, 8)
        deadline = rng.randint(release + duration + 2, 30)
        jobs.append((f"J{index+1}", release, duration, deadline,
                     rng.randint(7, 34), rng.choice("AB")))
    setup = rng.randint(2, 4)
    conflicts = sorted(rng.sample(list(combinations(range(8), 2)), 2))
    best = (0, 0, ())
    explored = 0

    def search(elapsed: int, mode: str, used: int,
               reward: int, order: tuple[str, ...]) -> None:
        nonlocal best, explored
        explored += 1
        candidate = (reward, elapsed, order)
        if (-candidate[0], candidate[1], candidate[2]) < (
                -best[0], best[1], best[2]):
            best = candidate
        for i, (name, release, duration, deadline, value, new_mode) in enumerate(jobs):
            if used >> i & 1:
                continue
            if any((i in pair and used >> (pair[0] if pair[1] == i else pair[1]) & 1)
                   for pair in conflicts):
                continue
            ready = elapsed + (setup if mode and mode != new_mode else 0)
            begin = max(ready, release)
            finish = begin + duration
            if finish <= deadline:
                search(finish, new_mode, used | (1 << i),
                       reward + value, order + (name,))

    search(0, "", 0, 0, ())
    prompt = (
        "One machine can execute at most one of eight OPTIONAL jobs at a "
        "time. Jobs have RELEASE times, DURATIONS, DEADLINES, REWARDS and "
        "required machine modes A/B. A job may not start before its release "
        "time, and earns its reward only if its finish time <= deadline. "
        "A mode switch between consecutive executed jobs requires "
        f"{setup} time units of setup AFTER the prior job finishes; "
        "the first job requires no setup. Waiting is allowed and setup "
        "may occur during waiting, so the next job's earliest start is "
        "max(previous_finish + setup_if_switch, its_release). "
        "Two conflicting jobs may NEVER both be selected, regardless "
        "of execution order. Conflicting ID pairs: "
        + ", ".join(f"(J{a+1},J{b+1})" for a, b in conflicts)
        + "\nJobs (ID: release, duration, deadline, reward, mode):\n"
        + "\n".join(f"{name}: {release}, {dur}, {deadline}, {value}, {mode}"
                    for name, release, dur, deadline, value, mode in jobs)
        + "\nChoose any subset and valid order to MAXIMIZE earned reward. "
        "Among maximum-reward schedules choose the one with EARLIEST "
        "final completion time, then the lexicographically smallest "
        "array of job-ID strings. An empty schedule has reward 0 and "
        "completion time 0. Answer with fields reward, finish_time, order."
    )
    return _make(17, seed, "Scheduling with releases, setups and mutual exclusion", prompt,
                 {"reward": best[0], "finish_time": best[1], "order": list(best[2])},
                 complexity={"jobs": 8, "constraints": 5, "explored_schedules": explored})


def _r18(seed: int) -> dict:
    rng = _rng(seed, 18)
    planted = tuple(rng.randint(0, 1) for _ in range(9))
    rows = []
    masks = set()
    while len(rows) < 9:
        mask = sum(1 << i for i in rng.sample(range(9), rng.randint(3, 6)))
        if mask in masks:
            continue
        masks.add(mask)
        rhs = sum(planted[i] for i in range(9) if mask >> i & 1) % 2
        rows.append((mask, rhs))
    clauses = []
    used = set()
    while len(clauses) < 4:
        indices = tuple(sorted(rng.sample(range(9), 4)))
        if indices in used:
            continue
        used.add(indices)
        clauses.append((indices, sum(planted[i] for i in indices)))
    solutions = []
    for bits in product((0, 1), repeat=9):
        if any(sum(bits[i] for i in range(9) if mask >> i & 1) % 2 != rhs
               for mask, rhs in rows):
            continue
        if any(sum(bits[i] for i in indices) != exact
               for indices, exact in clauses):
            continue
        solutions.append("".join(map(str, bits)))
    assert solutions
    xor_lines = [
        " XOR ".join(f"x{i+1}" for i in range(9) if mask >> i & 1) + f" = {rhs}"
        for mask, rhs in rows
    ]
    clause_lines = [
        f"exactly {exact} of " + ", ".join(f"x{i+1}" for i in indices) + " equal 1"
        for indices, exact in clauses
    ]
    prompt = (
        "Nine variables x1..x9 are each 0 or 1. XOR is addition modulo 2. "
        "Satisfy ALL of the following nine parity equations and four "
        "separate exact-cardinality restrictions simultaneously:\n"
        + "\n".join(xor_lines) + "\n"
        + "\n".join(clause_lines)
        + "\nCount all satisfying nine-bit strings (x1..x9 order), find the "
        "lexicographically smallest, and report the MAXIMUM number of 1-bits "
        "among satisfying strings. Answer with fields count, first, max_ones."
    )
    return _make(18, seed, "Parity algebra combined with cardinality constraints", prompt,
                 {"count": len(solutions), "first": min(solutions),
                  "max_ones": max(s.count("1") for s in solutions)},
                 complexity={"binary_assignments": 1 << 9, "xor_rows": len(rows),
                             "cardinality_clauses": len(clauses)})


def _r19(seed: int) -> dict:
    rng = _rng(seed, 19)
    tasks = "ABCDEFGHI"
    planted = "".join(rng.sample(list(tasks), 9))
    possible = [(planted[i], planted[j]) for i in range(9)
                for j in range(i + 1, 9)]
    order_edges = sorted(rng.sample(possible, 14))
    rivals = sorted(rng.sample(
        [(planted[i], planted[j]) for i in range(9)
         for j in range(i + 2, 9)], 3,
    ))
    qualified = set(rng.sample(list(tasks), 3)) | {planted[3]}
    prerequisites = {name: 0 for name in tasks}
    for a, b in order_edges:
        prerequisites[b] |= 1 << tasks.index(a)
    rival_ids = {frozenset((tasks.index(a), tasks.index(b)))
                 for a, b in rivals}

    @lru_cache(maxsize=None)
    def count_orders(mask: int, last: int) -> tuple[int, str | None]:
        if mask == (1 << 9) - 1:
            return 1, ""
        position = mask.bit_count()
        total = 0
        best = None
        for i, name in enumerate(tasks):
            if mask >> i & 1 or prerequisites[name] & mask != prerequisites[name]:
                continue
            if position == 3 and name not in qualified:
                continue
            if last >= 0 and frozenset((last, i)) in rival_ids:
                continue
            count, suffix = count_orders(mask | (1 << i), i)
            if count:
                total += count
                option = name + suffix
                if best is None or option < best:
                    best = option
        return total, best

    count, first = count_orders(0, -1)
    assert count >= 1 and first is not None
    prompt = (
        "Nine tasks A-I each occur exactly once in a total sequence. "
        "Precedence X<Y requires X before Y, including indirect/transitive "
        "effects. Three unordered RIVAL pairs may NOT occupy consecutive "
        "positions (in either order). The task in the FOURTH position must "
        "belong to the qualified group. "
        "Precedence edges: " + ", ".join(f"{a}<{b}" for a, b in order_edges)
        + "\nRival pairs: " + ", ".join("".join(p) for p in rivals)
        + f"\nQualified group: {''.join(sorted(qualified))}. "
        "Count all valid nine-letter orders and find the lexicographically "
        "smallest. Answer with fields count and first."
    )
    return _make(19, seed, "Linear extensions with adjacent conflicts and slot qualification",
                 prompt, {"count": count, "first": first},
                 complexity={"tasks": 9, "precedence": len(order_edges),
                             "rivalries": len(rivals),
                             "dynamic_states": count_orders.cache_info().currsize})


def _r20(seed: int) -> dict:
    rng = _rng(seed, 20)
    prime = 13

    def cobra(a: int, b: int) -> int:
        return (3 * a + 2 * b + 5 + a * b) % prime

    def mica(a: int, b: int) -> int:
        return (a + 4 * b + 2 * a * b + 7) % prime

    def nova(a: int, b: int) -> int:
        return (2 * a + b * b + 3) % prime

    planted = tuple(rng.randrange(prime) for _ in range(3))
    k1, k2, k3 = (rng.randrange(prime) for _ in range(3))
    px, py, pz = planted
    target1 = cobra(mica(px, k1), nova(py, pz))
    target2 = mica(nova(pz, k2), cobra(py, px))
    target3 = nova(cobra(px, pz), mica(py, k3))
    solutions = []
    for x in range(prime):
        for y in range(prime):
            for z in range(prime):
                if (cobra(mica(x, k1), nova(y, z)) == target1
                        and mica(nova(z, k2), cobra(y, x)) == target2
                        and nova(cobra(x, z), mica(y, k3)) == target3):
                    solutions.append((x, y, z))
    assert planted in solutions
    prompt = (
        "Work in the unfamiliar finite arithmetic system of residues 0..12. "
        "EVERY operator result is reduced modulo 13. Three binary operations "
        "are COBRA(a,b)=(3*a + 2*b + 5 + a*b) mod 13; "
        "MICA(a,b)=(a + 4*b + 2*a*b + 7) mod 13; "
        "NOVA(a,b)=(2*a + b*b + 3) mod 13. These are NOT associative "
        "or interchangeable. Evaluate each nested expression from its "
        "innermost parentheses outward. Unknown x,y,z lie independently "
        "in 0..12 and must simultaneously satisfy:\n"
        f"COBRA(MICA(x,{k1}),NOVA(y,z)) = {target1}\n"
        f"MICA(NOVA(z,{k2}),COBRA(y,x)) = {target2}\n"
        f"NOVA(COBRA(x,z),MICA(y,{k3})) = {target3}\n"
        "Count all ordered triples (x,y,z) meeting ALL three equations and "
        "report the lexicographically smallest triple (minimize x, then y, "
        "then z). Answer with fields count (integer), first (array [x,y,z])."
    )
    return _make(20, seed, "Solving three coupled nonlinear residue equations", prompt,
                 {"count": len(solutions), "first": list(min(solutions))},
                 complexity={"candidate_triples": prime ** 3,
                             "equations": 3, "operator_calls_per_candidate": 9})



_BUILDERS = (_r01, _r02, _r03, _r04, _r05, _r06, _r07, _r08, _r09, _r10,
             _r11, _r12, _r13, _r14, _r15, _r16, _r17, _r18, _r19, _r20)


def generate(seed: int) -> list[dict]:
    """Return exactly twenty R01-R20 cases, reproducible for the given seed."""
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    return [builder(seed) for builder in _BUILDERS]


def reference(case: dict) -> str:
    """Return a fully correct model response using the private computed oracle."""
    if case.get("category") != _CATEGORY or "_answer" not in case:
        raise ValueError("case is not a generated reasoning case")
    return json.dumps({"answer": case["_answer"]}, ensure_ascii=True,
                      separators=(",", ":"), sort_keys=True)


def _equal(a: Any, b: Any) -> bool:
    """Exact JSON type equality (booleans must not compare equal to integers)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    return a == b


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject ambiguous keys at every JSON object nesting level."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite(value: str) -> None:
    """JSON has no NaN, Infinity, or -Infinity number literals."""
    raise ValueError(f"Nonfinite JSON number: {value}")


def _finite_float(value: str) -> float:
    """Reject exponent overflow rather than accepting Python's infinity."""
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Nonfinite JSON floating-point number")
    return result


def grade(case: dict, response: str) -> dict:
    """Deterministically grade JSON answer content with no external judge."""
    if case.get("category") != _CATEGORY or "_answer" not in case:
        return {"score": 0.0, "status": "benchmark_error",
                "details": "Invalid or incomplete reasoning case"}
    if not isinstance(response, str):
        return {"score": 0.0, "status": "invalid", "details": "Response is not text"}
    raw = response.strip()
    try:
        parsed = json.loads(
            raw,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_nonfinite,
            parse_float=_finite_float,
        )
    except (ValueError, TypeError, RecursionError):
        return {"score": 0.0, "status": "invalid",
                "details": "Expected one valid JSON object"}
    if not isinstance(parsed, dict) or set(parsed) != {"answer"}:
        return {"score": 0.0, "status": "invalid",
                "details": "JSON must contain exactly one key: answer"}
    expected = case["_answer"]
    actual = parsed["answer"]
    if isinstance(expected, dict) and isinstance(actual, dict):
        # The answer schema is defined by the oracle. Missing required keys
        # retain field-level partial credit, but additional keys are invalid:
        # they are not part of the requested response contract.
        if set(actual) - set(expected):
            return {"score": 0.0, "status": "invalid",
                    "details": "Answer contains unexpected fields"}
        matched = sum(k in actual and _equal(actual[k], v)
                      for k, v in expected.items())
        score = matched / len(expected)
        details = f"{matched}/{len(expected)} answer fields correct"
    else:
        score = float(_equal(actual, expected))
        details = "Exact answer" if score == 1.0 else "Incorrect answer"
    return {"score": float(score), "status": "graded", "details": details}
