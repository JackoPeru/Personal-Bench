"""Independent public-prompt oracles, holdout seeds and anti-shortcut checks.

The solvers in this file read only exported prompt text. They do not import or
read the generation helpers, hidden witnesses, or private _answer oracles.
No model code is executed here.
"""

from __future__ import annotations

from collections import defaultdict, deque
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
import ast
import heapq
import json
import re

import pytest

from benchmark import reasoning
from backend.core.catalog import public_case


@lru_cache(maxsize=8)
def _seed_cases(seed: int) -> tuple[dict, ...]:
    """Reuse identical immutable-in-tests instances across expensive CPU checks."""
    return tuple(reasoning.generate(seed))


def match(pattern: str, text: str) -> str:
    found = re.search(pattern, text)
    assert found, pattern
    return found.group(1)


def _public_r01(p: str):
    budget = int(match(r"cost at most (\d+)", p))
    arcs = defaultdict(list)
    for a, b, base, toll, red, amber in re.findall(
            r"^([A-L])->([A-L]): (\d+),(\d+),(\d+),(\d+)$", p, re.M):
        arcs[a].append((b, int(base), int(toll), int(red), int(amber)))
    stack = [("A", 0, 0, 0, 0, 0, False)]
    count = 0
    while stack:
        node, cost, reds, yellows, mark, previous_red, seen_f = stack.pop()
        if node == "L":
            count += reds == 2 and yellows >= 2 and mark == 1
            continue
        for b, base, toll, red, yellow in arcs[node]:
            newcost = cost + base + toll + 2 * (red == previous_red == 1)
            newcost -= int(seen_f and bool(yellow))
            nr, nm = reds + red, mark + (b in "DG")
            if newcost <= budget and nr <= 2 and nm <= 1:
                stack.append((b, newcost, nr, yellows + yellow, nm,
                              red, seen_f or b == "F"))
    return count


def _public_r02(p: str):
    eligible = {int(i): set(chars) for i, chars in
                re.findall(r"^Shift (\d): ([A-I]+)$", p, re.M)}
    precedence = re.findall(r"([A-I])<([A-I])",
                            p.split("Precedence: ", 1)[1].split("\n", 1)[0])
    rivals = p.split("Rival pairs: ", 1)[1].split("\n", 1)[0].split(", ")
    trained = set(match(r"Trained: ([A-I]+)", p))
    junior = set(match(r"Junior: ([A-I]+)", p))
    teams = dict(zip("ABCDEFGHI", map(int, match(r"Teams .*?: ([01]{9})", p))))
    result = []
    for candidate in permutations("ABCDEFGHI"):
        if any(candidate[i] not in eligible[i+1] for i in range(9)):
            continue
        if candidate[2] not in trained or candidate[6] not in trained:
            continue
        if sum(c in junior for c in candidate[:5]) != 3:
            continue
        if teams[candidate[4]] == teams[candidate[5]]:
            continue
        indices = {c: i for i, c in enumerate(candidate)}
        if any(indices[a] >= indices[b] for a, b in precedence):
            continue
        if any(abs(indices[pair[0]] - indices[pair[1]]) == 1 for pair in rivals):
            continue
        result.append("".join(candidate))
    assert result
    return {"count": len(result), "first": min(result)}


def _public_r03(p: str):
    names = "ABCDEFGHIJKLM"
    weights = list(map(int, match(r"Cost for each vertex A-M: ([0-9, ]+)\. Edges", p).split(", ")))
    pairs = p.split("Edges:\n", 1)[1].split("\nMinimize", 1)[0].split(", ")
    edges = [(names.index(pair[0]), names.index(pair[1])) for pair in pairs]
    candidates = []
    for selected in product((0, 1), repeat=13):
        if sum(selected[:2]) != 1 or sum(selected[7:]) > 4 or sum(selected[2:7]) < 2:
            continue
        if any(not (selected[a] or selected[b]) for a, b in edges):
            continue
        active = {i for i in range(13) if selected[i]}
        reachable = {next(iter(active))}
        while True:
            expanded = reachable | {b for a, b in edges if a in reachable and b in active}
            expanded |= {a for a, b in edges if b in reachable and a in active}
            if expanded == reachable:
                break
            reachable = expanded
        if reachable == active:
            candidates.append((sum(w for w, flag in zip(weights, selected) if flag),
                               len(active), "".join(names[i] for i in sorted(active))))
    assert candidates
    return min(candidates)[-1]


def _public_r04(p: str):
    durations = list(map(int, match(r"times A-G: ([0-9, ]+)", p).split(", ")))
    friction = int(match(r"right-to-left trip adds (\d+) minutes", p))
    fatigue = int(match(r"additional (\d+) minutes ON THIS TRIP", p))
    start = (127, 0, 0, 0)
    priority = [(0, start)]
    best = {start: 0}
    while priority:
        spent, (left, side, returns, ever) = heapq.heappop(priority)
        if best[(left, side, returns, ever)] != spent:
            continue
        if left == 0 and side == 1:
            return spent
        side_people = [i for i in range(7) if bool(left & (1 << i)) == (side == 0)]
        for n in (1, 2):
            for group in combinations(side_people, n):
                if not set(group).intersection({0, 2, 4}) or (0 in group and 3 in group):
                    continue
                nr = returns + (side == 1)
                if nr > 6:
                    continue
                switched = sum(1 << i for i in group)
                newer = ever | switched
                moved = (left ^ switched, 1 - side, nr, newer)
                price = max(durations[i] for i in group)
                price += friction * (side == 1)
                price += fatigue * sum(bool(ever & (1 << i)) for i in group)
                nc = spent + price
                if nc < best.get(moved, float("inf")):
                    best[moved] = nc
                    heapq.heappush(priority, (nc, moved))
    raise AssertionError("No bridge path")


def _public_r05(p: str):
    r7, r11 = (int(match(fr"x mod {m} = (\d+)", p)) for m in (7, 11))
    digit_sum = int(match(r"sum of its ten digits mod 5 = (\d+)", p))
    alt = int(match(r"mod 3 = (\d+)", p))
    # Iterative finite-state counting differs from generator's recursive DP.
    # State = (previous digit, modulo 77, digit sum mod 5, alternating mod 3, n7).
    states = {(-1, 0, 0, 0, 0): (1, 0)}
    for position in range(10):
        next_states = {}
        for (prev, mod, ds, aa, n7), (count, smallest) in states.items():
            for digit in range(1 if position == 0 else 0, 10):
                if digit == prev or n7 + (digit == 7) > 2:
                    continue
                if position == 9 and ((digit % 2 == 0) == (digit in (0, 5))):
                    continue
                key = (digit, (10 * mod + digit) % 77, (ds + digit) % 5,
                       (aa + (digit if position % 2 == 0 else -digit)) % 3,
                       n7 + (digit == 7))
                newmin = smallest * 10 + digit
                oldcount, oldmin = next_states.get(key, (0, 10 ** 11))
                next_states[key] = (oldcount + count, min(oldmin, newmin))
        states = next_states
    matching = [(count, smallest) for (last, mod, ds, aa, n7), (count, smallest)
                in states.items() if mod % 7 == r7 and mod % 11 == r11
                and ds == digit_sum and aa == alt and n7 == 2]
    assert matching
    return {"count": sum(c for c, _ in matching), "smallest": min(s for _, s in matching)}


def _public_r06(p: str):
    obs = {key: int(value) for key, value in re.findall(
        r"([CDEGHI])=([01])",
        p.split("Factual observations: ", 1)[1].split(". Condition", 1)[0])}
    interventions = [{a: int(x), b: int(y)} for a, x, b, y in re.findall(
        r"do\(([ABCDEF])=([01]),([ABCDEF])=([01])\)", p)]
    assert len(interventions) == 3

    def model(exo, do):
        v = exo.copy()
        v.update(do)
        equations = [
            ("A", lambda d: d["U"] ^ d["V"]),
            ("B", lambda d: (d["A"] & d["W"]) ^ d["T"]),
            ("C", lambda d: d["B"] ^ d["V"] ^ d["S"]),
            ("D", lambda d: (d["C"] | (1 - d["U"])) & (d["W"] ^ d["T"])),
            ("E", lambda d: d["D"] ^ d["A"] ^ d["T"]),
            ("F", lambda d: (d["E"] & d["C"]) | (d["B"] & (1 - d["W"]))),
            ("G", lambda d: d["F"] ^ d["D"] ^ d["V"]),
            ("H", lambda d: (d["G"] & d["E"]) ^ d["B"]),
            ("I", lambda d: (d["H"] | d["S"]) ^ d["C"]),
            ("J", lambda d: (d["I"] & d["G"]) ^ (d["E"] & d["T"])),
            ("K", lambda d: d["J"] ^ d["I"] ^ d["U"]),
        ]
        for key, f in equations:
            if key not in do:
                v[key] = f(v)
        return v

    worlds = []
    for bits in product((0, 1), repeat=5):
        exo = dict(zip("UVWTS", bits))
        fact = model(exo, {})
        if all(fact[k] == a for k, a in obs.items()):
            worlds.append((exo, fact))
    assert worlds
    inter = [[model(exo, d) for d in interventions] for exo, _ in worlds]
    def format_prob(n):
        a = Fraction(n, len(worlds))
        return f"{a.numerator}/{a.denominator}"
    return {
        "worlds": len(worlds),
        "p_j_do_bf": format_prob(sum(w[0]["J"] for w in inter)),
        "p_k_do_ad": format_prob(sum(w[1]["K"] for w in inter)),
        "joint_switchers": sum(w[0]["J"] != fact["J"] and w[2]["K"] == 1
                               for w, (_, fact) in zip(inter, worlds)),
    }


def _public_r08(p: str):
    initial = match(r"row-major board: ([0-6]{25})", p)
    rounds = int(match(r"Execute exactly (\d+) rounds", p))
    cells = [[int(v) for v in initial[i:i+5]] for i in range(0, 25, 5)]
    checks = []
    for t in range(1, rounds + 1):
        old = cells
        even = sum(map(sum, old)) % 2 == 0
        def cell(r, c):
            return old[r % 5][c % 5]
        new = [[0] * 5 for _ in range(5)]
        for r in range(5):
            for c in range(5):
                if t % 3 == 1:
                    value = cell(r-1, c) + 2 * cell(r, c) + cell(r, c+1) * cell(r+1, c)
                elif t % 3 == 2:
                    value = 2 * cell(r-1, c-1) + cell(r+1, c+1) + cell(r, c-1) * cell(r, c+1)
                else:
                    value = cell(r-1, c+1) * cell(r+1, c-1) + 3 * cell(r, c) + cell(r+1, c)
                shock = even and (r + 2 * c + t) % 4 == 0
                new[r][c] = (value + shock + t % 7) % 7
        cells = new
        checks.append(sum((i+1) * cell for i, cell in enumerate(sum(cells, []))))
    return {"final": "".join(str(x) for row in cells for x in row),
            "checksum": checks[-1],
            "peak_round": checks.index(max(checks)) + 1}


def _public_r09(p: str):
    graph = defaultdict(list)
    for a, b, w, blue, amber, phase in re.findall(
            r"^([A-K])->([A-K]): (\d+),(\d+),(\d+),(\d+)$", p, re.M):
        graph[a].append((b, int(w), int(blue), int(amber), int(phase)))
    stack = [("A", "A", 0, 0, 0, 0)]
    complete = []
    while stack:
        node, route, cost, blues, ambers, previous_blue = stack.pop()
        if node == "K":
            if blues == 2 and ambers > 0 and sum(v in route for v in "CF") == 1:
                complete.append((cost, route))
            continue
        if len(route) == 9:
            continue
        for other, price, blue, amber, phase in graph[node]:
            if other in route or blues + blue > 2 or (other in "CF" and any(t in route for t in "CF")):
                continue
            increment = price + 2 * (cost % 2 == phase) + 3 * (blue == previous_blue == 1)
            stack.append((other, route + other, cost + increment,
                          blues + blue, ambers + amber, blue))
    cost = min(n for n, _ in complete)
    eligible = sorted(route for score, route in complete if score == cost)
    return {"cost": cost, "count": len(eligible), "path": eligible[0]}


def _public_r10(p: str):
    rows = [(g, int(a), int(b)) for g, a, b in re.findall(
        r"^Row [1-8]: ([0-8]{6}) exact=(\d) misplaced=(\d)$", p, re.M)]
    assert len(rows) == 8
    valid = []
    for digits in permutations("012345678", 6):
        code = "".join(digits)
        mismatches = []
        for i, (guess, exact, misplaced) in enumerate(rows):
            hit = sum(a == b for a, b in zip(guess, code))
            elsewhere = len(set(guess) & set(code)) - hit
            if (hit, elsewhere) != (exact, misplaced):
                mismatches.append(i)
        if len(mismatches) == 2 and sum(i < 4 for i in mismatches) == 1:
            valid.append(code)
    assert valid
    return {"count": len(valid), "first": min(valid)}


PUBLIC_ORACLES = {
    "R01": _public_r01, "R02": _public_r02, "R03": _public_r03,
    "R04": _public_r04, "R05": _public_r05, "R06": _public_r06,
    "R08": _public_r08, "R09": _public_r09, "R10": _public_r10,
}


def _public_r07(p: str):
    statements = re.findall(r"^([P-Z]) says: (.*)$", p, re.M)
    assert len(statements) == 11
    names = "PQRSTUVWXYZ"
    rank = {"OR": 1, "IMPLIES": 1, "XOR": 2, "IFF": 2, "AND": 3}

    def truth(expr: str, env: dict[str, bool]) -> bool:
        cardinal = re.search(r"(exactly two|at least FOUR|exactly THREE) of ([P-Z,]+) are knights", expr)
        if cardinal:
            total = sum(env[key] for key in cardinal.group(2).split(","))
            return {"exactly two": total == 2, "at least FOUR": total >= 4,
                    "exactly THREE": total == 3}[cardinal.group(1)]
        tokens = re.findall(r"IMPLIES|IFF|XOR|AND|OR|NOT|[P-Z]|\(|\)", expr)
        pointer = 0
        def primary():
            nonlocal pointer
            token = tokens[pointer]
            pointer += 1
            if token == "NOT":
                return not primary()
            if token == "(":
                result = parse(0)
                assert tokens[pointer] == ")"
                pointer += 1
                return result
            return env[token]
        def parse(min_priority):
            nonlocal pointer
            left = primary()
            while pointer < len(tokens) and tokens[pointer] in rank and rank[tokens[pointer]] >= min_priority:
                operation = tokens[pointer]
                pointer += 1
                right = parse(rank[operation] + 1)
                left = {"AND": lambda a, b: a and b,
                        "OR": lambda a, b: a or b,
                        "XOR": lambda a, b: a != b,
                        "IFF": lambda a, b: a == b,
                        "IMPLIES": lambda a, b: not a or b}[operation](left, right)
            return left
        result = parse(0)
        assert pointer == len(tokens)
        return result

    found, repairs = [], []
    for bits in product((0, 1), repeat=11):
        env = dict(zip(names, map(bool, bits)))
        errors = []
        for person, claim in statements:
            negative = claim.startswith("NOT (")
            inner = claim[5:-1] if negative else claim[1:-1]
            if (truth(inner, env) != negative) != env[person]:
                errors.append(person)
        if not errors:
            found.append("".join(map(str, bits)))
        elif len(errors) == 1:
            repairs.append(("".join(map(str, bits)), errors[0]))
    assert found
    return {"count": len(found), "first": min(found),
            "max_knights": max(x.count("1") for x in found),
            "repair_count": len(repairs), "suspects": "".join(sorted({s for _, s in repairs})),
            "repair_first": min(repairs)[0] if repairs else None}


def _public_r11(p: str):
    vectors = {key: tuple(map(int, parts.split(", "))) for key, parts
               in re.findall(r"([PQRST])=\(([^)]*)\)", p)}
    start = ast.literal_eval(match(r"Start=(\([^)]*\))", p))
    target = ast.literal_eval(match(r"target=(\([^)]*\))", p))
    forbidden = {ast.literal_eval(raw) for raw in re.findall(
        r"^\(\d,\d,\d,\d\)$", p, re.M)}
    queue = deque([(start, "", 0, "")])
    seen = {(start, "", 0)}
    while queue:
        state, last, mandatory, sequence = queue.popleft()
        if state == target and mandatory == 7:
            return {"presses": len(sequence), "sequence": sequence}
        for action in "PQRST":
            if action == last:
                continue
            next_state = tuple((a + b) % 7 for a, b in zip(state, vectors[action]))
            nextmandatory = mandatory | (1 << "PRT".index(action)) if action in "PRT" else mandatory
            key = (next_state, action, nextmandatory)
            if next_state not in forbidden and key not in seen:
                seen.add(key)
                queue.append((next_state, action, nextmandatory, sequence + action))
    raise AssertionError("Unreachable lock")


def _public_r12(p: str):
    tolerance = int(match(r"sum within (\d+) of", p))
    target = int(match(r"sum within \d+ of (\d+)", p))
    red = set(ast.literal_eval(match(r"RED (\[[^]]+\])", p)))
    special = set(ast.literal_eval(match(r"SPECIAL (\[[^]]+\])", p)))
    bad = [tuple(map(int, pair)) for pair in re.findall(
        r"\((\d+),(\d+)\)", p.split("incompatible pair may be chosen: ", 1)[1].split(". Weight", 1)[0])]
    weights = list(map(int, p.split("Weight by bin 1..22: ", 1)[1].split(". Base profit", 1)[0].split(", ")))
    values = list(map(int, p.split("Base profit by bin 1..22: ", 1)[1].split(". PAIR", 1)[0].split(", ")))
    pair_bonus = [tuple(map(int, triplet)) for triplet in re.findall(
        r"\((\d+),(\d+)\):([+-]\d+)",
        p.split("negative values are penalties): ", 1)[1].split(". Maximize", 1)[0])]
    top = None
    for selected in combinations(range(1, 23), 8):
        if any(b - a == 1 for a, b in zip(selected, selected[1:])):
            continue
        chosen = set(selected)
        if len(chosen & red) != 3 or len(chosen & special) < 2:
            continue
        if any(a in chosen and b in chosen for a, b in bad):
            continue
        if abs(sum(weights[i - 1] for i in chosen) - target) > tolerance:
            continue
        gain = sum(values[i - 1] for i in chosen)
        gain += sum(bonus for a, b, bonus in pair_bonus if a in chosen and b in chosen)
        proposal = (-gain, selected)
        if top is None or proposal < top:
            top = proposal
    assert top
    return {"profit": -top[0], "bins": list(top[1])}


def _public_r13(p: str):
    ballots = [(int(w), votes) for w, votes in re.findall(r"^(\d+): ([A-H]{4,8})$", p, re.M)]
    excluded = match(r"with ([A-H]) disqualified", p)
    assert len(ballots) == 23
    def vote(disqualified):
        active = set("ABCDEFGH") - set(disqualified)
        dropped = ""
        turn = 0
        finalist_counts = None
        while len(active) > 1:
            turn += 1
            counts = {key: 0 for key in active}
            for weight, ranking in ballots:
                for person in ranking:
                    if person in active:
                        counts[person] += weight
                        break
            if len(active) == 2:
                finalist_counts = dict(counts)
            minimum = min(counts.values())
            tied = [key for key, value in counts.items() if value == minimum]
            loser = max(tied) if turn % 2 else min(tied)
            dropped += loser
            active.remove(loser)
        victor = next(iter(active))
        return victor, dropped, finalist_counts[victor] - finalist_counts[dropped[-1]]
    winner, removed, margin = vote("")
    other, other_removed, _ = vote(excluded)
    return {"winner": winner, "eliminated": removed, "final_margin": margin,
            "alternative_winner": other, "alternative_eliminated": other_removed}


def _public_r14(p: str):
    prior = tuple(map(int, re.search(r"prior weights X:Y:Z=(\d+):(\d+):(\d+)", p).groups()))
    bags = [tuple(map(int, triple)) for triple in re.findall(
        r"[XYZ]=\((\d+), (\d+), (\d+)\)", p)]
    observations = match(r"reports in order: ([RBG,]+)", p).split(",")
    assert len(bags) == 3 and len(observations) == 6
    data = []
    for bag in bags:
        states = {(bag, "G"): Fraction(2, 3),
                  (bag, "B"): Fraction(1, 3)}
        for t, reported in enumerate(observations):
            new_states = defaultdict(Fraction)
            for (remaining, mode), likelihood in states.items():
                for color in range(3):
                    if not remaining[color]:
                        continue
                    draw = Fraction(remaining[color], sum(remaining))
                    sensor = (Fraction(3, 4) if "RBG"[color] == reported else Fraction(1, 8)) if mode == "G" else (
                        Fraction(1, 2) if "RBG"[color] == reported else Fraction(1, 4))
                    unused = tuple(amount - int(i == color) for i, amount in enumerate(remaining))
                    for next_mode in "GB":
                        chance = (Fraction(1) if next_mode == mode else Fraction(0)) if t == 5 else (
                            Fraction(3, 4) if next_mode == mode else Fraction(1, 4))
                        new_states[(unused, next_mode)] += likelihood * draw * sensor * chance
            states = new_states
        total = sum(states.values(), Fraction())
        bad = sum((mass for (_, mode), mass in states.items() if mode == "B"), Fraction())
        data.append((total, bad))
    denominator = sum((weight * total for weight, (total, _) in zip(prior, data)), Fraction())
    a = prior[1] * data[1][0] / denominator
    b = sum((weight * bad for weight, (_, bad) in zip(prior, data)), Fraction()) / denominator
    return {"bag_y": f"{a.numerator}/{a.denominator}",
            "final_bad": f"{b.numerator}/{b.denominator}"}


def _public_r15(p: str):
    logs = [(status, set(group)) for _, status, group in re.findall(
        r"^(\d+): (PASS|FAIL) ([A-N]+)$", p, re.M)]
    assert len(logs) == 23
    viable = []
    for mask in range(1 << 14):
        defective = {name for i, name in enumerate("ABCDEFGHIJKLMN") if mask & (1 << i)}
        mistakes = [i + 1 for i, (status, group) in enumerate(logs)
                    if (not defective.isdisjoint(group)) != (status == "FAIL")]
        if len(mistakes) == 1:
            viable.append((len(defective), "".join(sorted(defective)), mistakes[0]))
    assert viable
    minimum = min(s for s, _, _ in viable)
    winners = sorted(row for row in viable if row[0] == minimum)
    return {"size": minimum, "count": len(winners),
            "modules": winners[0][1], "wrong_test": winners[0][2]}


def _public_r16(p: str):
    names = "ABCDEFGHIJK"
    graph = p.split("Graph edges: ", 1)[1].split("\nAdditional", 1)[0].split(", ")
    distant = p.split("Additional unequal-color pairs: ", 1)[1].split("\nForbidden", 1)[0].split(", ")
    neighbors = defaultdict(set)
    for pair in graph + distant:
        a, b = names.index(pair[0]), names.index(pair[1])
        neighbors[a].add(b)
        neighbors[b].add(a)
    forbidden = p.split("Forbidden colors A-K: ", 1)[1].split("\nCount", 1)[0].split()
    checksum = int(match(r"mod 7 .*? equal (\d+)", p))
    color_count = [0] * 4
    limits = (2, 3, 3, 3)
    assignment = [-1] * 11
    all_solutions = []
    def search(index, total):
        if index == 11:
            if total % 7 == checksum:
                all_solutions.append("".join(map(str, assignment)))
            return
        for value in range(4):
            if str(value) == forbidden[index] or color_count[value] >= limits[value]:
                continue
            if any(assignment[j] == value for j in neighbors[index]):
                continue
            color_count[value] += 1
            assignment[index] = value
            search(index + 1, total + (index + 1) * value)
            assignment[index] = -1
            color_count[value] -= 1
    search(0, 0)
    assert all_solutions
    return {"count": len(all_solutions), "first": min(all_solutions)}


def _public_r17(p: str):
    cap = int(match(r"energy used may NOT exceed (\d+)", p))
    setup = int(match(r"Switching mode .*? adds (\d+) setup time", p))
    conflicts = [tuple(map(lambda x: int(x) - 1, pair)) for pair in re.findall(
        r"\(J(\d+),J(\d+)\)",
        p.split("Conflicts: ", 1)[1].split("\nPrerequisites", 1)[0])]
    parents = [tuple(map(lambda x: int(x) - 1, pair)) for pair in re.findall(
        r"J(\d+)->J(\d+)",
        p.split("Prerequisites: ", 1)[1].split("\nJobs", 1)[0])]
    jobs = []
    for identifier, r, duration, deadline, reward, mode, energy in re.findall(
            r"^J(\d+): (\d+), (\d+), (\d+), (\d+), ([ABC]), (\d+)$", p, re.M):
        jobs.append((int(r), int(duration), int(deadline), int(reward), mode, int(energy)))
    assert len(jobs) == 10
    best = (0, 0, ())
    def recurse(used, last, finish, energy, reward, order):
        nonlocal best
        if (-reward, finish, order) < (-best[0], best[1], best[2]):
            best = (reward, finish, order)
        for i, job in enumerate(jobs):
            if i in used or energy + job[5] > cap:
                continue
            if any(i == target and source not in used for source, target in parents):
                continue
            if any((i == a and b in used) or (i == b and a in used) for a, b in conflicts):
                continue
            start = max(job[0], finish + (setup if last is not None and jobs[last][4] != job[4] else 0))
            for begin, end in ((12, 16), (26, 29)):
                if start < end and start + job[1] > begin:
                    start = end
            ending = start + job[1]
            if ending <= job[2]:
                recurse(used | {i}, i, ending, energy + job[5],
                        reward + job[3], order + (f"J{i+1:02d}",))
    recurse(frozenset(), None, 0, 0, 0, ())
    return {"reward": best[0], "finish_time": best[1], "order": list(best[2])}


def _public_r18(p: str):
    parity = []
    for expression, result in re.findall(r"^((?:x\d+ XOR )+x\d+) = ([01])$", p, re.M):
        parity.append(([int(v) - 1 for v in re.findall(r"x(\d+)", expression)], int(result)))
    exact = [([int(i)-1 for i in re.findall(r"x(\d+)", names)], int(k))
             for k, names in re.findall(r"^exactly (\d+) of ([^\n]+) are 1$", p, re.M)]
    implies = [(int(a)-1, int(b)-1) for a, b in re.findall(r"^x(\d+) => x(\d+)$", p, re.M)]
    assert len(parity) == 15 and len(exact) == 7 and len(implies) == 5
    valid, repairs = [], []
    for bits in product((0, 1), repeat=16):
        if any(sum(bits[i] for i in ids) != rhs for ids, rhs in exact):
            continue
        if any(bits[a] and not bits[b] for a, b in implies):
            continue
        failed = [i + 1 for i, (ids, rhs) in enumerate(parity)
                  if sum(bits[j] for j in ids) % 2 != rhs]
        text = "".join(map(str, bits))
        if not failed:
            valid.append(text)
        elif len(failed) == 1:
            repairs.append((text, failed[0]))
    assert valid
    return {"count": len(valid), "first": min(valid),
            "max_ones": max(x.count("1") for x in valid),
            "repair_count": len(repairs), "repair_first": min(repairs)[0] if repairs else None,
            "fault_rows": sorted({row for _, row in repairs})}


def _public_r19(p: str):
    prereqs = re.findall(r"([A-L])<([A-L])",
                         p.split("Precedence: ", 1)[1].split("\n", 1)[0])
    rivals = p.split("Rivals: ", 1)[1].split("\n", 1)[0].split(", ")
    qualified = set(match(r"Qualified: ([A-L]+)", p))
    group = set(match(r"Group: ([A-L]+)", p))
    anchors = set(match(r"Anchors: ([A-L]{2})", p))
    predecessors = defaultdict(set)
    for a, b in prereqs:
        predecessors[b].add(a)
    answers = []
    def extend(prefix, used):
        n = len(prefix)
        if n == 12:
            answers.append(prefix)
            return
        if n == 6 and sum(c in group for c in prefix) != 3:
            return
        for task in "ABCDEFGHIJKL":
            if task in used or not predecessors[task] <= used:
                continue
            if prefix and any({prefix[-1], task} == set(pair) for pair in rivals):
                continue
            if n in (3, 8) and task not in qualified:
                continue
            if prefix and prefix[-1] in anchors and (anchors - {prefix[-1]}) - used:
                if task != next(iter(anchors - {prefix[-1]})):
                    continue
            if task in anchors and (anchors - {task}) & used:
                if not prefix or prefix[-1] not in anchors:
                    continue
            extend(prefix + task, used | {task})
    extend("", set())
    assert answers
    return {"count": len(answers), "first": min(answers)}


def _public_r20(p: str):
    checksum = int(match(r"mod7 = (\d+)", p))
    one = re.search(r"COBRA\(MICA\(x,(\d+)\),NOVA\(y,z\)\) = (\d+)", p)
    two = re.search(r"MICA\(NOVA\(z,(\d+)\),COBRA\(w,x\)\) = (\d+)", p)
    three = int(match(r"NOVA\(COBRA\(x,z\),MICA\(y,w\)\) = (\d+)", p))
    four = re.search(r"COBRA\(MICA\(w,(\d+)\),NOVA\(x,y\)\) = (\d+)", p)
    assert one and two and four
    k1, val1 = map(int, one.groups())
    k2, val2 = map(int, two.groups())
    k3, val4 = map(int, four.groups())
    def c(a, b):
        return (3*a+2*b+5+a*b) % 19
    def m(a, b):
        return (a+4*b+2*a*b+7) % 19
    def n(a, b):
        return (2*a+b*b+3) % 19
    solutions = []
    for x, y, z, w in product(range(19), repeat=4):
        if x == y or (x+2*y+3*z+4*w) % 7 != checksum:
            continue
        if c(m(x, k1), n(y, z)) != val1:
            continue
        if m(n(z, k2), c(w, x)) != val2:
            continue
        if n(c(x, z), m(y, w)) != three or c(m(w, k3), n(x, y)) != val4:
            continue
        solutions.append((x, y, z, w))
    assert solutions
    return {"count": len(solutions), "first": list(min(solutions))}


PUBLIC_ORACLES.update({
    "R07": _public_r07, "R11": _public_r11, "R12": _public_r12,
    "R13": _public_r13, "R14": _public_r14, "R15": _public_r15,
    "R16": _public_r16, "R17": _public_r17, "R18": _public_r18,
    "R19": _public_r19, "R20": _public_r20,
})


def _mutate(answer):
    if isinstance(answer, dict):
        updated = dict(answer)
        first = next(iter(updated))
        updated[first] = _mutate(updated[first])
        return updated
    if isinstance(answer, list):
        return [_mutate(answer[0]), *answer[1:]]
    if type(answer) is int:
        return answer + 1
    if isinstance(answer, str):
        return answer + "Z"
    raise TypeError(type(answer))


@pytest.mark.parametrize("seed", [0, 42, 100, 2027, 99173])
def test_v4_all_20_seed_contracts_and_negative_mutants(seed):
    first = _seed_cases(seed)
    assert len(first) == 20
    assert list(first) == reasoning.generate(seed)
    assert [c["id"] for c in first] == [f"R{i:02d}" for i in range(1, 21)]
    for case in first:
        assert case["version"] == "4.0"
        assert case["difficulty"] == "expert"
        assert case["_complexity"] and case["max_tokens"] >= 1800
        public = public_case(case)
        assert all(not k.startswith("_") for k in public)
        assert "_answer" not in public and "_complexity" not in public
        assert reasoning.reference(case) not in case["prompt"]
        assert reasoning.grade(case, reasoning.reference(case))["score"] == 1.0
        damaged = json.dumps({"answer": _mutate(case["_answer"])})
        assert reasoning.grade(case, damaged)["score"] < 1
        assert reasoning.grade(case, '{"answer":0}')["score"] < 1
        assert reasoning.grade(case, '{"answer":{"unused":"x"}}')["score"] == 0


@pytest.mark.parametrize("seed", [0, 42, 100, 2027, 99173])
def test_every_v4_public_prompt_has_independent_recomputed_base_oracle(seed):
    for case in _seed_cases(seed):
        assert case["id"] in PUBLIC_ORACLES
        public = public_case(case)
        assert "_answer" not in public
        actual = PUBLIC_ORACLES[case["id"]](public["prompt"])
        expected = json.loads(reasoning.reference(case))["answer"]
        if not isinstance(actual, dict):
            actual = {"base": actual}
        assert all(expected[key] == value for key, value in actual.items()), (
            seed, case["id"], actual, expected)
        # A changed public-only solution must be rejected without access to
        # any private seed, planted witness or grading data.
        mutated = _mutate(actual)
        assert mutated != actual
        assert reasoning.grade(case, json.dumps({"answer": mutated}))["score"] < 1.0


def test_v4_holdout_cross_seed_answer_reuse_is_not_a_solution():
    cases = {
        seed: {case["id"]: case for case in _seed_cases(seed)}
        for seed in (0, 42, 100, 2027, 99173)
    }
    rejected = 0
    for task in (f"R{i:02d}" for i in range(1, 21)):
        original = cases[0][task]
        holdout = cases[99173][task]
        # A repeated correct answer by coincidence is possible for some
        # outputs. Test cross-seed reuse only where the answers actually differ.
        if original["_answer"] == holdout["_answer"]:
            for seed in (42, 100, 2027):
                if cases[seed][task]["_answer"] != holdout["_answer"]:
                    original = cases[seed][task]
                    break
        assert original["_answer"] != holdout["_answer"], task
        forged = reasoning.reference(original)
        assert reasoning.grade(holdout, forged)["score"] < 1.0, task
        rejected += 1
    assert rejected == 20


def test_v4_complexity_growth_and_no_constant_shortcut():
    observed = defaultdict(set)
    for seed in (0, 42, 100, 2027, 99173):
        for case in _seed_cases(seed):
            observed[case["id"]].add(reasoning.reference(case))
    assert all(len(values) >= 4 for values in observed.values()), {
        name: len(values) for name, values in observed.items()
    }
    case = {c["id"]: c for c in _seed_cases(100)}
    work = {key: value["_complexity"] for key, value in case.items()}
    assert work["R01"]["nodes"] >= 12
    assert work["R02"]["candidates"] >= 360_000
    assert work["R03"]["subsets"] >= 8000 and work["R03"]["connectivity_required"]
    assert work["R04"]["history_mask"] >= 128
    assert work["R05"]["candidate_integers"] >= 1_000_000_000
    assert work["R06"]["exogenous_worlds"] == 32
    assert work["R07"]["assignments"] >= 2000
    assert work["R08"]["updates"] >= 675
    assert work["R09"]["history_constraints"] >= 7
    assert work["R10"]["candidate_codes"] >= 60_000
    assert work["R11"]["dial_states"] >= 2401
    assert work["R12"]["candidate_subsets"] >= 300_000
    assert work["R13"]["simulated_rounds"] >= 13
    assert work["R14"]["hidden_modes"] == 2
    assert work["R15"]["candidate_fault_sets"] >= 16_000
    assert work["R16"]["naive_assignments"] >= 4_000_000
    assert work["R17"]["jobs"] == 10 and work["R17"]["blackouts"] == 2
    assert work["R18"]["binary_assignments"] >= 16_000
    assert work["R19"]["tasks"] == 12
    assert work["R20"]["candidate_quadruples"] >= 130_000
