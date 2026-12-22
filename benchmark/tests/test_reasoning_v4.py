"""Recompute v4 coupled queries using only the public prompt."""

from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
import ast
import heapq
import json
import re

import pytest

from backend.core.catalog import public_case
from benchmark import reasoning


def _match(pattern, prompt):
    found = re.search(pattern, prompt)
    assert found, pattern
    return found.group(1)


def _audit_r01(p):
    budget = int(_match(r"cost at most (\d+)", p))
    edges = defaultdict(list)
    for a, b, base, toll, red, amber in re.findall(
            r"^([A-L])->([A-L]): (\d+),(\d+),(\d+),(\d+)$", p, re.M):
        edges[a].append((b, *map(int, (base, toll, red, amber))))
    paths = []
    def visit(path, cost, reds, ambers, delay, last_red):
        if path[-1] == "L":
            worst = cost + delay
            if reds == 2 and ambers >= 2 and sum(c in path for c in "DG") == 1 and worst <= budget:
                paths.append((worst, path))
            return
        for b, base, toll, red, amber in edges[path[-1]]:
            price = base + toll + 2 * (red and last_red) - int("F" in path and amber)
            visit(path + b, cost + price, reds + red, ambers + amber,
                  max(delay, 1 + toll + int(red and amber)), red)
    visit("A", 0, 0, 0, 0, 0)
    cost, path = min(paths)
    return dict(robust_count=len(paths), robust_cost=cost, robust_path=path)


def _audit_r02(p):
    eligible = {int(i): set(names) for i, names in re.findall(r"^Shift (\d): ([A-I]+)$", p, re.M)}
    before = re.findall(r"([A-I])<([A-I])", p.split("Precedence: ")[1].split("\n")[0])
    rivals = p.split("Rival pairs: ")[1].split("\n")[0].split(", ")
    trained = set(_match(r"Trained: ([A-I]+)", p))
    junior = set(_match(r"Junior: ([A-I]+)", p))
    team = dict(zip("ABCDEFGHI", _match(r"Teams .*?: ([01]{9})", p)))
    matrices = []
    for label in "AB":
        rows = p.split(f"Scenario {label} matrix:\n")[1].split("\n")[:9]
        matrices.append([list(map(int, row.split(","))) for row in rows])
    candidates = []
    for order in permutations("ABCDEFGHI"):
        if any(c not in eligible[i + 1] for i, c in enumerate(order)):
            continue
        if not {order[2], order[6]} <= trained or sum(c in junior for c in order[:5]) != 3:
            continue
        if team[order[4]] == team[order[5]]:
            continue
        pos = {c: i for i, c in enumerate(order)}
        if any(pos[a] >= pos[b] for a, b in before) or any(
                abs(pos[a] - pos[b]) == 1 for a, b in rivals):
            continue
        a, b = (sum(matrix[i][ord(c) - ord("A")] for i, c in enumerate(order))
                for matrix in matrices)
        b += 2 * sum(team[x] == team[y] for x, y in zip(order, order[1:]))
        candidates.append((a, b, "".join(order)))
    a0 = min(a for a, _, _ in candidates)
    b0 = min(b for _, b, _ in candidates)
    regret, _, order, a, b = min((max(a - a0, b - b0), a + b, order, a, b)
                                for a, b, order in candidates)
    return dict(robust_order=order, regret=regret, scenario_costs=[a, b])


def _audit_r03(p):
    names = "ABCDEFGHIJKLM"
    weights = list(map(int, _match(r"Cost for each vertex A-M: ([0-9, ]+)\. Edges", p).split(", ")))
    edges = p.split("Edges:\n")[1].split("\nMinimize")[0].split(", ")
    adjacent = [0] * len(names)
    for a, b in edges:
        i, j = names.index(a), names.index(b)
        adjacent[i] |= 1 << j
        adjacent[j] |= 1 << i
    costs = [0] * (1 << len(names))
    feasible = []
    for mask in range(1, len(costs)):
        low = mask & -mask
        costs[mask] = costs[mask ^ low] + weights[low.bit_length() - 1]
        if (mask & 3).bit_count() != 1 or (mask >> 7).bit_count() > 4 or (
                mask >> 2 & 31).bit_count() < 2:
            continue
        if any(not (mask & ((1 << names.index(a)) | (1 << names.index(b)))) for a, b in edges):
            continue
        reached, pending = low, low
        while pending:
            bit = pending & -pending
            pending ^= bit
            new = adjacent[bit.bit_length() - 1] & mask & ~reached
            reached |= new
            pending |= new
        if reached == mask:
            text = "".join(c for i, c in enumerate(names) if mask >> i & 1)
            feasible.append((mask, text))
    plans = []
    for initial, text in feasible:
        repairs = {}
        for i, failed in enumerate(names):
            if not (initial >> i & 1):
                continue
            choices = [(costs[other & ~initial], other.bit_count(), result)
                       for other, result in feasible if not (other >> i & 1)]
            if not choices:
                break
            repairs[failed] = min(choices)
        else:
            worst = costs[initial] + max(choice[0] for choice in repairs.values())
            plans.append((worst, costs[initial], initial.bit_count(), text,
                          {c: choice[2] for c, choice in repairs.items()}))
    if not plans:
        return dict(resilient_sensors=None, worst_total=None, repairs=None)
    worst, _, _, text, repairs = min(plans, key=lambda x: x[:4])
    return dict(resilient_sensors=text, worst_total=worst, repairs=repairs)


def _audit_r04(p):
    times = list(map(int, _match(r"times A-G: ([0-9, ]+)", p).split(", ")))
    friction = int(_match(r"right-to-left trip adds (\d+) minutes", p))
    fatigue = int(_match(r"additional (\d+) minutes ON THIS TRIP", p))
    # State includes all previous travelers so future fatigue is determined.
    start = (127, 0, 0, 0)
    distances, counts, routes = {start: 0}, {start: 1}, {start: ()}
    queue, goals = [(0, start)], []
    best = None
    while queue:
        cost, state = heapq.heappop(queue)
        if cost != distances[state] or (best is not None and cost > best):
            continue
        left, side, returns, crossed = state
        if left == 0 and side == 1:
            best = cost
            goals.append((counts[state], routes[state]))
            continue
        available = [i for i in range(7) if bool(left >> i & 1) == (side == 0)]
        for size in (1, 2):
            for group in combinations(available, size):
                if not set(group) & {0, 2, 4} or {0, 3} <= set(group):
                    continue
                nr = returns + side
                if nr > 6:
                    continue
                mask = sum(1 << i for i in group)
                target = (left ^ mask, 1 - side, nr, crossed | mask)
                price = max(times[i] for i in group) + side * friction
                price += fatigue * (crossed & mask).bit_count()
                proposal = cost + price
                route = routes[state] + ("".join("ABCDEFG"[i] for i in group),)
                if proposal < distances.get(target, float("inf")):
                    distances[target], counts[target], routes[target] = proposal, counts[state], route
                    heapq.heappush(queue, (proposal, target))
                elif proposal == distances.get(target):
                    counts[target] += counts[state]
                    routes[target] = min(routes[target], route)
    return dict(optimal_count=sum(n for n, _ in goals),
                first_route=list(min(route for _, route in goals)))


def _audit_r05(p):
    r7, r11 = (int(_match(fr"x mod {m} = (\d+)", p)) for m in (7, 11))
    ds = int(_match(r"sum of its ten digits mod 5 = (\d+)", p))
    alt = int(_match(r"mod 3 = (\d+)", p))
    rank = int(_match(r"rank (\d+)", p))

    @lru_cache(None)
    def count(pos, last, mod, digit_sum, alternating, sevens):
        if pos == 10:
            return int(mod % 7 == r7 and mod % 11 == r11 and digit_sum == ds
                       and alternating == alt and sevens == 2)
        total = 0
        for digit in range(1 if pos == 0 else 0, 10):
            if digit == last or sevens + (digit == 7) > 2:
                continue
            if pos == 9 and (digit % 2 == 0) == (digit in (0, 5)):
                continue
            total += count(pos + 1, digit, (10 * mod + digit) % 77,
                           (digit_sum + digit) % 5,
                           (alternating + (-1) ** pos * digit) % 3, sevens + (digit == 7))
        return total

    state, text = (0, -1, 0, 0, 0, 0), ""
    assert 1 <= rank <= count(*state)
    for pos in range(10):
        _, last, mod, digit_sum, alternating, sevens = state
        for digit in range(1 if pos == 0 else 0, 10):
            if digit == last or sevens + (digit == 7) > 2:
                continue
            if pos == 9 and (digit % 2 == 0) == (digit in (0, 5)):
                continue
            candidate = (pos + 1, digit, (10 * mod + digit) % 77,
                         (digit_sum + digit) % 5, (alternating + (-1) ** pos * digit) % 3,
                         sevens + (digit == 7))
            n = count(*candidate)
            if rank > n:
                rank -= n
            else:
                state, text = candidate, text + str(digit)
                break
        else:
            raise AssertionError("Rank outside qualifying integers")
    count.cache_clear()
    return dict(ranked=int(text))


def _causal(exo, intervention):
    v = dict(exo)
    def put(name, value):
        v[name] = intervention.get(name, value)
    put("A", v["U"] ^ v["V"])
    put("B", (v["A"] & v["W"]) ^ v["T"])
    put("C", v["B"] ^ v["V"] ^ v["S"])
    put("D", (v["C"] | (1 - v["U"])) & (v["W"] ^ v["T"]))
    put("E", v["D"] ^ v["A"] ^ v["T"])
    put("F", (v["E"] & v["C"]) | (v["B"] & (1 - v["W"])))
    put("G", v["F"] ^ v["D"] ^ v["V"])
    put("H", (v["G"] & v["E"]) ^ v["B"])
    put("I", (v["H"] | v["S"]) ^ v["C"])
    put("J", (v["I"] & v["G"]) ^ (v["E"] & v["T"]))
    put("K", v["J"] ^ v["I"] ^ v["U"])
    return v


def _audit_r06(p):
    observed = {k: int(v) for k, v in re.findall(
        r"([CDEGHI])=([01])", p.split("Factual observations: ")[1].split(". Condition")[0])}
    worlds = [dict(zip("UVWTS", bits)) for bits in product(range(2), repeat=5)
              if all(_causal(dict(zip("UVWTS", bits)), {})[k] == v for k, v in observed.items())]
    prices = {k: int(v) for k, v in re.findall(
        r"([CFGH]):(\d+)", p.split("Costs per replaced equation are ")[1].split(". Find")[0])}
    target = int(_match(r"forcing I=([01])", p))
    plans = []
    for settings in product((None, 0, 1), repeat=len(prices)):
        intervention = {k: v for k, v in zip(prices, settings) if v is not None}
        if all(_causal(world, intervention)["I"] == target for world in worlds):
            plans.append((sum(prices[k] for k in intervention),
                          tuple(f"{k}={v}" for k, v in intervention.items())))
    cost, plan = min(plans)
    return dict(control_cost=cost, control_plan=list(plan),
                control_count=sum(c == cost for c, _ in plans))


def _board(p, injection=None):
    initial = _match(r"row-major board: ([0-6]{25})", p)
    rounds = int(_match(r"Execute exactly (\d+) rounds", p))
    old = tuple(map(int, initial))
    for t in range(1, rounds + 1):
        if injection and t == injection[0]:
            cell = 5 * injection[1] + injection[2]
            old = tuple((v + (i == cell)) % 7 for i, v in enumerate(old))
        even = sum(old) % 2 == 0
        def at(r, c):
            return old[(r % 5) * 5 + c % 5]
        new = []
        for r, c in product(range(5), repeat=2):
            if t % 3 == 1:
                v = at(r-1, c) + 2 * at(r, c) + at(r, c+1) * at(r+1, c)
            elif t % 3 == 2:
                v = 2 * at(r-1, c-1) + at(r+1, c+1) + at(r, c-1) * at(r, c+1)
            else:
                v = at(r-1, c+1) * at(r+1, c-1) + 3 * at(r, c) + at(r+1, c)
            new.append((v + (even and (r + 2*c + t) % 4 == 0) + t % 7) % 7)
        old = tuple(new)
    return old


def _audit_r08(p):
    normal = _board(p)
    times = list(map(int, _match(r"BEFORE round (\d+, \d+, or \d+)", p).replace(" or", "").split(", ")))
    cells = [tuple(map(int, pair)) for pair in re.findall(r"\((\d),(\d)\)", p)]
    outcomes = []
    for t, (r, c) in product(times, cells):
        final = _board(p, (t, r, c))
        distance = sum(a != b for a, b in zip(normal, final))
        outcomes.append((-distance, t, r, c, final))
    neg, t, r, c, final = min(outcomes)
    return dict(injection=[t, r, c], distance=-neg, altered_final="".join(map(str, final)))


def _audit_r09(p):
    graph = defaultdict(list)
    for a, b, base, blue, amber, phase in re.findall(
            r"^([A-K])->([A-K]): (\d+),(\d+),(\d+),(\d+)$", p, re.M):
        graph[a].append((b, *map(int, (base, blue, amber, phase))))
    paths = []
    def walk(path, a, b, blues, amber, previous):
        if path[-1] == "K":
            if blues == 2 and amber and sum(c in path for c in "CF") == 1:
                paths.append((a, b, path))
            return
        if len(path) == 9:
            return
        for dest, base, blue, yellow, phase in graph[path[-1]]:
            if dest in path or blues + blue > 2:
                continue
            first = base + 2 * (a % 2 == phase) + 3 * (previous and blue)
            second = base + 2 * (b % 2 != phase) + 2 * (previous and blue) + yellow
            walk(path + dest, a + first, b + second, blues + blue, amber + yellow, blue)
    walk("A", 0, 0, 0, 0, 0)
    a0, b0 = min(a for a, _, _ in paths), min(b for _, b, _ in paths)
    regret, _, route, a, b = min((max(a-a0, b-b0), a+b, path, a, b) for a, b, path in paths)
    return dict(robust_path=route, regret=regret, regime_costs=[a, b])


def _audit_r10(p):
    rows = [(guess, int(a), int(b)) for guess, a, b in re.findall(
        r"^Row [1-8]: ([0-8]{6}) exact=(\d) misplaced=(\d)$", p, re.M)]
    probes = p.split("from these probes: ")[1].split(". Partition")[0].split(", ")
    def feedback(guess, code):
        exact = sum(a == b for a, b in zip(guess, code))
        return exact, len(set(guess) & set(code)) - exact
    valid = []
    for digits in permutations("012345678", 6):
        code = "".join(digits)
        bad = [i for i, (guess, a, b) in enumerate(rows) if feedback(guess, code) != (a, b)]
        if len(bad) == 2 and (bad[0] < 4) != (bad[1] < 4):
            valid.append(code)
    scores = []
    for probe in probes:
        buckets = Counter(feedback(probe, code) for code in valid).values()
        scores.append((max(buckets), sum(n*n for n in buckets), probe))
    largest, squared, probe = min(scores)
    return dict(probe=probe, largest_bucket=largest, squared_buckets=squared)


def _audit_r11(p):
    vectors = {key: tuple(map(int, values.split(", "))) for key, values in
               re.findall(r"([PQRST])=\(([^)]*)\)", p)}
    start = ast.literal_eval(_match(r"Start=(\([^)]*\))", p))
    target = ast.literal_eval(_match(r"target=(\([^)]*\))", p))
    forbidden = {ast.literal_eval(raw) for raw in re.findall(r"^\(\d,\d,\d,\d\)$", p, re.M)}
    prices = {c: int(n) for c, n in re.findall(r"([PQRST]):(\d+)",
                                               p.split("Button prices: ")[1].split(". All")[0])}
    initial = (start, "", 0)
    best = {initial: (0, 0, "")}
    heap = [(0, 0, "", initial)]
    while heap:
        power, length, path, state = heapq.heappop(heap)
        if best[state] != (power, length, path):
            continue
        dials, last, used = state
        if dials == target and used == 7:
            return dict(power=power, power_presses=length, power_sequence=path)
        for button, vector in vectors.items():
            if button == last:
                continue
            raw = tuple(a+b for a, b in zip(dials, vector))
            next_dials = tuple(n % 7 for n in raw)
            if next_dials in forbidden:
                continue
            flags = used | (1 << "PRT".index(button) if button in "PRT" else 0)
            key = next_dials, button, flags
            proposal = power + prices[button] + 2 * sum(n >= 7 for n in raw), length + 1, path + button
            if proposal < best.get(key, (float("inf"), 0, "")):
                best[key] = proposal
                heapq.heappush(heap, (*proposal, key))
    raise AssertionError("Unreachable powered lock")


def _audit_r12(p):
    target = int(_match(r"sum within \d+ of (\d+)", p))
    tolerance = int(_match(r"sum within (\d+) of", p))
    red = set(ast.literal_eval(_match(r"RED (\[[^]]+\])", p)))
    special = set(ast.literal_eval(_match(r"SPECIAL (\[[^]]+\])", p)))
    pairs = lambda text: [tuple(map(int, m)) for m in re.findall(r"\((\d+),(\d+)\)", text)]
    bad = pairs(p.split("incompatible pair may be chosen: ")[1].split(". Weight")[0])
    weights = list(map(int, p.split("Weight by bin 1..22: ")[1].split(". Base profit")[0].split(", ")))
    values = list(map(int, p.split("Base profit by bin 1..22: ")[1].split(". PAIR")[0].split(", ")))
    other = list(map(int, p.split("base profits for bins 1..22 are ")[1].split(". Second-market")[0].split(",")))
    def bonuses(text):
        return [tuple(map(int, m)) for m in re.findall(r"\((\d+),(\d+)\):([+-]\d+)", text)]
    first_pairs = bonuses(p.split("negative values are penalties): ")[1].split(". Maximize")[0])
    second_pairs = bonuses(p.split("Second-market pair synergies: ")[1].split(". Using")[0])
    feasible = []
    for row in combinations(range(1, 23), 8):
        if any(b-a == 1 for a, b in zip(row, row[1:])):
            continue
        chosen = set(row)
        if len(chosen & red) != 3 or len(chosen & special) < 2:
            continue
        if any(a in chosen and b in chosen for a, b in bad):
            continue
        if abs(sum(weights[i-1] for i in row) - target) > tolerance:
            continue
        a = sum(values[i-1] for i in row) + sum(v for x, y, v in first_pairs if x in chosen and y in chosen)
        b = sum(other[i-1] for i in row) + sum(v for x, y, v in second_pairs if x in chosen and y in chosen)
        feasible.append((a, b, row))
    a0, b0 = max(a for a, _, _ in feasible), max(b for _, b, _ in feasible)
    regret, _, bins, a, b = min((max(a0-a, b0-b), -a-b, row, a, b) for a, b, row in feasible)
    return dict(robust_bins=list(bins), regret=regret, market_profits=[a, b])


def _election(ballots):
    active, eliminated, margin = set("ABCDEFGH"), "", 0
    while len(active) > 1:
        votes = {c: 0 for c in active}
        for weight, ranking in ballots:
            top = next((c for c in ranking if c in active), None)
            if top is not None:
                votes[top] += weight
        if len(active) == 2:
            margin = max(votes.values()) - min(votes.values())
        low = min(votes.values())
        tied = sorted(c for c in active if votes[c] == low)
        loser = tied[-1] if len(eliminated) % 2 == 0 else tied[0]
        eliminated += loser
        active.remove(loser)
    return next(iter(active)), eliminated, margin


def _audit_r13(p):
    ballots = [(int(w), rank) for w, rank in re.findall(r"^(\d+): ([A-H]{4,8})$", p, re.M)]
    fees = list(map(int, _match(r"Group exchange fees in displayed row order: ([\d,]+)", p).split(",")))
    target = _match(r"Target candidate=([A-H])", p)
    options = []
    for i, (weight, rank) in enumerate(ballots):
        for j in range(len(rank)-1):
            trial = ballots[:]
            trial[i] = weight, rank[:j] + rank[j+1] + rank[j] + rank[j+2:]
            winner, eliminated, _ = _election(trial)
            if winner == target:
                options.append((fees[i], i+1, j+1, eliminated))
    cost, row, position, eliminated = min(options)
    return dict(campaign_cost=cost, swap=[row, position], campaign_eliminated=eliminated)


def _audit_r14(p):
    priors = list(map(int, _match(r"prior weights X:Y:Z=(\d+:\d+:\d+)", p).split(":")))
    bags = [tuple(map(int, values)) for values in re.findall(r"[XYZ]=\((\d+), (\d+), (\d+)\)", p)]
    reports = _match(r"reports in order: ([RBG,]+)", p).split(",")
    service = int(_match(r"service costs (\d+)", p))
    fee = Fraction(_match(r"extra (\d+/\d+)", p))
    costs = list(map(int, re.findall(r"(\d+) for [XYZ]", p)))
    penalty = int(_match(r"plus (\d+) if the sensor mode", p))
    # Keep joint probability mass for bag, remaining inventory and the last mode.
    states = {(i, bag, mode): Fraction(priors[i]) * (Fraction(2, 3) if mode == "G" else Fraction(1, 3))
              for i, bag in enumerate(bags) for mode in "GB"}
    def advance(states, report, first=False):
        after = defaultdict(Fraction)
        for (i, remaining, old_mode), mass in states.items():
            for mode in "GB":
                transition = (Fraction(1) if mode == old_mode else Fraction(0)) if first else (
                    Fraction(3, 4) if mode == old_mode else Fraction(1, 4))
                for color, available in enumerate(remaining):
                    if not available:
                        continue
                    emit = ((Fraction(3, 4) if mode == "G" else Fraction(1, 2)) if "RBG"[color] == report
                            else (Fraction(1, 8) if mode == "G" else Fraction(1, 4)))
                    rest = tuple(n - (j == color) for j, n in enumerate(remaining))
                    after[i, rest, mode] += mass * transition * Fraction(available, sum(remaining)) * emit
        return after
    for t, report in enumerate(reports):
        states = advance(states, report, first=(t == 0))
    total = sum(states.values())
    def frac(value):
        return f"{value.numerator}/{value.denominator}"
    def action_mass(distribution):
        mass = sum(distribution.values()) / total
        defer = sum(value * (costs[i] + penalty * (mode == "B"))
                    for (i, _, mode), value in distribution.items()) / total
        return mass, defer
    predictions = {c: action_mass(advance(states, c)) for c in "RBG"}
    defer = sum(loss for _, loss in predictions.values())
    without = "service" if service <= defer else "defer"
    policy = {c: "service" if service * mass <= loss else "defer"
              for c, (mass, loss) in predictions.items()}
    no_test = min(Fraction(service), defer)
    test = fee + sum(min(service * mass, loss) for mass, loss in predictions.values())
    return dict(no_test_loss=frac(no_test), test_loss=frac(test), without_test=without,
                policy=policy, decision="test" if test < no_test else without)


def _audit_r15(p):
    logs = [(status, sum(1 << (ord(c)-65) for c in group)) for status, group in re.findall(
        r"^\d+: (PASS|FAIL) ([A-N]+)$", p, re.M)]
    choices = [(group, int(cost)) for group, cost in re.findall(
        r"([A-N]+):(\d+)", p.split("group:cost options: ")[1].split(". Consider")[0])]
    valid = [mask for mask in range(1 << 14)
             if sum(bool(mask & group) != (status == "FAIL") for status, group in logs) == 1]
    scores = []
    for group, cost in choices:
        group_mask = sum(1 << (ord(c)-65) for c in group)
        failed = sum(bool(mask & group_mask) for mask in valid)
        scores.append((max(failed, len(valid)-failed), cost, group, failed))
    worst, _, group, failed = min(scores)
    return dict(next_test=group, worst_remaining=worst, fail_remaining=failed, pass_remaining=len(valid)-failed)


def _audit_r16(p):
    names = "ABCDEFGHIJK"
    edges = p.split("Graph edges: ")[1].split("\n")[0].split(", ")
    edges += p.split("Additional unequal-color pairs: ")[1].split("\n")[0].split(", ")
    forbidden = p.split("Forbidden colors A-K: ")[1].split("\n")[0].split()
    checksum = int(_match(r"mod 7 .*? equal (\d+)", p))
    new = _match(r"constraint is added between ([A-K]{2})", p)
    prices = list(map(int, _match(r"Prices A-K: ([\d,]+)", p).split(",")))
    valid = []
    for zeros in combinations(range(11), 2):
        remaining = set(range(11)) - set(zeros)
        for ones in combinations(sorted(remaining), 3):
            left = remaining - set(ones)
            for twos in combinations(sorted(left), 3):
                digits = ["3"] * 11
                for digit, places in (("0", zeros), ("1", ones), ("2", twos)):
                    for i in places:
                        digits[i] = digit
                if any(a == b for a, b in zip(digits, forbidden)):
                    continue
                if any(digits[names.index(a)] == digits[names.index(b)] for a, b in edges):
                    continue
                if sum((i+1)*int(c) for i, c in enumerate(digits)) % 7 == checksum:
                    valid.append("".join(digits))
    initial = min(valid)
    repairs = [(sum(price for price, a, b in zip(prices, initial, text) if a != b), text)
               for text in valid if text[names.index(new[0])] != text[names.index(new[1])]]
    cost, repaired = min(repairs) if repairs else (None, None)
    return dict(repair_cost=cost, repaired=repaired)


def _audit_r17(p):
    cap = int(_match(r"energy used may NOT exceed (\d+)", p))
    setup = int(_match(r"Switching mode .*? adds (\d+) setup time", p))
    conflicts = [tuple(map(int, pair)) for pair in re.findall(
        r"\(J(\d+),J(\d+)\)", p.split("Conflicts: ")[1].split("\nPrerequisites")[0])]
    parents = [tuple(map(int, pair)) for pair in re.findall(
        r"J(\d+)->J(\d+)", p.split("Prerequisites: ")[1].split("\nJobs")[0])]
    jobs = [(int(i), int(r), int(d), int(deadline), int(reward), mode, int(energy))
            for i, r, d, deadline, reward, mode, energy in re.findall(
                r"^J(\d+): (\d+), (\d+), (\d+), (\d+), ([ABC]), (\d+)$", p, re.M)]
    alternate = list(map(int, _match(r"durations for J01\.\.J10 to ([\d,]+)", p).split(",")))
    blackouts = [(int(a), int(b)) for a, b in re.findall(r"\[(\d+),(\d+)\)", p)]
    assert len(jobs) == len(alternate) == 10 and len(blackouts) == 2
    def finish(now, previous, job, duration):
        _, release, _, _, _, mode, _ = job
        start = max(release, now + (setup if previous and previous != mode else 0))
        for a, b in blackouts:
            if start < b and start + duration > a:
                start = b
        return start + duration
    best = (0, 0, 0, ())
    def visit(used, mode, time_a, time_b, energy, reward, order):
        nonlocal best
        best = min(best, (-reward, max(time_a, time_b), time_a, order))
        for job in jobs:
            i, _, duration, deadline, value, next_mode, need = job
            if i in used or energy + need > cap:
                continue
            if any(i == a and b in used or i == b and a in used for a, b in conflicts):
                continue
            if any(i == b and a not in used for a, b in parents):
                continue
            a = finish(time_a, mode, job, duration)
            b = finish(time_b, mode, job, alternate[i-1])
            if max(a, b) <= deadline:
                visit(used | {i}, next_mode, a, b, energy + need, reward + value,
                      order + (f"J{i:02d}",))
    visit(set(), None, 0, 0, 0, 0, ())
    neg, worst, original, order = best
    return dict(robust_reward=-neg, robust_order=list(order), finish_worst=worst, finish_original=original)


def _audit_r19(p):
    before = re.findall(r"([A-L])<([A-L])", p.split("Precedence: ")[1].split("\n")[0])
    rivals = [set(pair) for pair in p.split("Rivals: ")[1].split("\n")[0].split(", ")]
    qualified = set(_match(r"Qualified: ([A-L]+)", p))
    group = set(_match(r"Group: ([A-L]+)", p))
    anchors = set(_match(r"Anchors: ([A-L]+)", p))
    proposed = _match(r"proposed order is ([A-L]{12})", p)
    position = {c: i for i, c in enumerate(proposed)}
    prerequisites = {c: {a for a, b in before if b == c} for c in "ABCDEFGHIJKL"}
    best, count, first = float("inf"), 0, None
    def visit(prefix, used, distance):
        nonlocal best, count, first
        if distance > best:
            return
        n = len(prefix)
        if n == 12:
            if distance < best:
                best, count, first = distance, 1, prefix
            else:
                count += 1
                first = min(first, prefix)
            return
        if n == 6 and len(used & group) != 3:
            return
        for task in "ABCDEFGHIJKL":
            if task in used or not prerequisites[task] <= used:
                continue
            if n in (3, 8) and task not in qualified:
                continue
            if prefix and {prefix[-1], task} in rivals:
                continue
            if task in anchors and (anchors - {task}) & used and prefix[-1] not in anchors:
                continue
            if prefix and prefix[-1] in anchors and not (anchors - {prefix[-1]}) & used and task not in anchors:
                continue
            inversions = sum(position[earlier] > position[task] for earlier in prefix)
            visit(prefix + task, used | {task}, distance + inversions)
    visit("", set(), 0)
    assert first is not None
    return dict(swaps=best, repair_count=count, repaired_order=first)


def _audit_r20(p):
    rows = [(int(i), int(value)) for i, value in re.findall(r"^(\d)\. .* = (\d+)$", p, re.M)]
    assert [i for i, _ in rows] == list(range(1, 7))
    k1 = int(_match(r"COBRA\(MICA\(x,(\d+)\),NOVA\(y,z\)\)", p))
    k2 = int(_match(r"MICA\(NOVA\(z,(\d+)\),COBRA\(w,x\)\)", p))
    k3 = int(_match(r"COBRA\(MICA\(w,(\d+)\),NOVA\(x,y\)\)", p))
    def c(a, b):
        return (3*a + 2*b + 5 + a*b) % 19
    def m(a, b):
        return (a + 4*b + 2*a*b + 7) % 19
    def n(a, b):
        return (2*a + b*b + 3) % 19
    count, first, faults = 0, None, set()
    targets = [value for _, value in rows]
    for x, y, z, w in product(range(19), repeat=4):
        if x == y:
            continue
        values = (c(m(x, k1), n(y, z)), m(n(z, k2), c(w, x)), n(c(x, z), m(y, w)),
                  c(m(w, k3), n(x, y)), c(n(x, w), m(z, y)), m(c(y, z), n(w, x)))
        wrong = [i+1 for i, (actual, target) in enumerate(zip(values, targets)) if actual != target]
        if len(wrong) == 1:
            count += 1
            faults.add(wrong[0])
            if first is None:
                first = [x, y, z, w]
    return dict(audit_count=count, audit_first=first, audit_rows=sorted(faults))


AUDITS = {
    "R01": _audit_r01, "R02": _audit_r02, "R03": _audit_r03, "R04": _audit_r04,
    "R05": _audit_r05, "R06": _audit_r06, "R08": _audit_r08, "R09": _audit_r09,
    "R10": _audit_r10, "R11": _audit_r11, "R12": _audit_r12, "R13": _audit_r13,
    "R14": _audit_r14, "R15": _audit_r15, "R16": _audit_r16, "R17": _audit_r17,
    "R19": _audit_r19, "R20": _audit_r20,
}


@pytest.mark.parametrize("seed", [0, 2027, 99173])
def test_v4_full_answers_from_public_prompts(seed):
    # R07 and R18 include their audits in the original public solvers.
    from benchmark.tests.test_reasoning_hard_v3 import PUBLIC_ORACLES

    for case in reasoning.generate(seed):
        prompt = public_case(case)["prompt"]
        base = PUBLIC_ORACLES[case["id"]](prompt)
        result = base if isinstance(base, dict) else {"base": base}
        if case["id"] in AUDITS:
            result = {**result, **AUDITS[case["id"]](prompt)}
        expected = json.loads(reasoning.reference(case))["answer"]
        assert result == expected, (seed, case["id"], result, expected)
