"""Weighted exact cover and constrained sequence synthesis for the pilot."""

import inspect
import json
import random

from benchmark import programming as standard


def _cover(data, allow_omissions):
    placements = data["placements"]
    full = (1 << data["cells"]) - 1
    masks = [sum(1 << cell for cell in row[0]) for row in placements]
    bit_rows = [1 << i for i in range(len(placements))]
    by_cell = [[] for _ in range(data["cells"])]
    conflicts = [0] * len(placements)
    fees = {}
    for i, placement in enumerate(placements):
        for cell in placement[0]:
            by_cell[cell].append(i)
    for i, j in data["conflicts"]:
        conflicts[i] |= bit_rows[j]
        conflicts[j] |= bit_rows[i]
    for i, j, fee in data["interactions"]:
        fees[min(i, j), max(i, j)] = fee

    def optimize(query):
        disabled = sum(bit_rows[i] for i in query["disabled"])
        adjustments = dict(query["price_delta"])
        best = None
        ways = 0
        witness = None
        quotas = data["quotas"]

        def visit(covered, blocked, chosen, used, omissions, price):
            nonlocal best, ways, witness
            if covered == full:
                if any(used[i] < minimum for i, (minimum, _) in enumerate(quotas)):
                    return
                rank = (price, len(omissions))
                proposal = (sorted(chosen), sorted(omissions))
                if best is None or rank < best:
                    best, ways, witness = rank, 1, proposal
                elif rank == best:
                    ways += 1
                    witness = min(witness, proposal)
                return

            room = None
            rows = None
            for cell, candidates in enumerate(by_cell):
                if covered >> cell & 1:
                    continue
                available = [i for i in candidates if not bit_rows[i] & blocked and not masks[i] & covered
                             and used[placements[i][2]] < quotas[placements[i][2]][1]]
                if rows is None or len(available) < len(rows):
                    room, rows = cell, available
                    if not rows:
                        break
            for i in rows:
                _, fee, channel = placements[i]
                counts = used[:]
                counts[channel] += 1
                interaction = sum(fees.get((min(i, j), max(i, j)), 0) for j in chosen)
                visit(covered | masks[i], blocked | conflicts[i], chosen + [i], counts, omissions,
                      price + fee + adjustments.get(i, 0) + interaction)
            if allow_omissions and len(omissions) < query["max_omissions"]:
                visit(covered | (1 << room), blocked, chosen, used, omissions + [room],
                      price + data["omission_price"][room])

        visit(0, disabled, [], [0] * len(quotas), [], 0)
        return None if best is None else [best[0], best[1], ways, *witness]

    return [optimize(query) for query in data["queries"]]


def _draw_cover(rng, level):
    cells = (8, 12, 16, 20)[level]
    order = rng.sample(range(cells), cells)
    placements = [[sorted(order[i:i+2]), rng.randrange(-4, 9), (i//2) % 3]
                  for i in range(0, cells, 2)]
    keys = {(tuple(tile), channel) for tile, _, channel in placements}
    for _ in range(cells * 4):
        tile = sorted(rng.sample(range(cells), rng.choice((2, 2, 3, 4))))
        channel = rng.randrange(3)
        if (tuple(tile), channel) not in keys:
            keys.add((tuple(tile), channel))
            placements.append([tile, rng.randrange(-6, 12), channel])
    n = len(placements)
    conflicts, interactions = [], []
    for i in range(n):
        for j in range(i+1, n):
            if set(placements[i][0]) & set(placements[j][0]):
                continue
            if j >= cells // 2 and rng.random() < .045:
                conflicts.append([i, j])
            if rng.random() < .12:
                interactions.append([i, j, rng.randrange(-6, 8)])
    queries = [{"disabled": [], "price_delta": [], "max_omissions": 0}]
    for _ in range(2):
        queries.append({"disabled": sorted(rng.sample(range(n), rng.randrange(1, 5))),
                        "price_delta": [[i, rng.randrange(-5, 6)] for i in sorted(rng.sample(range(n), 4))],
                        "max_omissions": rng.randrange(1, 3)})
    return {"cells": cells, "placements": placements, "conflicts": conflicts,
            "interactions": interactions, "quotas": [[1, cells // 4 + 1]] * 3,
            "omission_price": rng.choices(range(-1, 10), k=cells), "queries": queries}


_COVER = """Choose indexed placements. Each row [cells,price,channel] is a
possible placement covering that exact set of cell IDs. A cell can be
covered once. For each channel, the number of placements chosen must be
between the inclusive limits in quotas[channel]. Never choose both IDs
from a conflicts pair. Each interactions row [i,j,fee] adds that fee once
if both IDs are chosen. Negative fees are allowed.

Each query is an independent problem. Ignore its disabled placement IDs
and add each [placement_id,price_delta] to the price of that placement.
The price of an omitted cell is omission_price[cell]. A cell must be
either covered once or omitted, subject to the variant below. Minimize
total price, then minimize number of omitted cells. Count every solution
tied on both values exactly. Distinct placement ID sets count separately.
Among ties choose the lexicographically smallest pair (sorted chosen IDs,
sorted omitted cells). Return rows [minimum_price,number_omitted,count,
chosen_ids,omitted_cells] in query order. A query with no feasible solution
returns null. There are at most 20 cells and 90 placements. Arrays use
zero-based IDs."""


def _sequence(data, switch_costs):
    from functools import lru_cache

    slots = data["slots"]
    n = len(slots)
    width = data["history_width"]
    tail = (1 << width) - 1
    delayed = [[] for _ in slots]
    for terms, low, high, fee in data["rules"]:
        last = max(i for i, _ in terms)
        delayed[last].append(([(last-i, weight) for i, weight in terms], low, high, fee))

    def solve_query(query):
        pins = dict(query["pins"])

        def options(i, recent, balance):
            lo, hi, zero_delta, one_delta, zero_fee, one_fee, even_fee, odd_fee = slots[i]
            for bit in (0, 1) if i not in pins else (pins[i],):
                after = balance + (one_delta if bit else zero_delta)
                if not lo <= after <= hi:
                    continue
                current = (recent << 1) | bit
                cost = one_fee if bit else zero_fee
                if switch_costs and i and bit != (recent & 1):
                    cost += odd_fee if balance % 2 else even_fee
                for terms, low, high, fee in delayed[i]:
                    value = sum(weight for offset, weight in terms if current >> offset & 1)
                    if low <= value <= high:
                        continue
                    if fee is None:
                        break
                    cost += fee
                else:
                    yield bit, current & tail, after, cost

        @lru_cache(None)
        def best(i, recent, balance):
            if i == n:
                return (0, 1) if data["final"][0] <= balance <= data["final"][1] else (None, 0)
            least, count = None, 0
            for _, nxt, after, fee in options(i, recent, balance):
                price, ways = best(i+1, nxt, after)
                if price is None:
                    continue
                price += fee
                if least is None or price < least:
                    least, count = price, ways
                elif price == least:
                    count += ways
            return least, count

        opening = data["opening"]
        price, count = best(0, 0, opening)
        output = []
        for rank in query["ranks"]:
            if rank > count:
                output.append(None)
                continue
            recent, balance, word = 0, opening, []
            for i in range(n):
                fee, _ = best(i, recent, balance)
                for bit, nxt, after, charge in options(i, recent, balance):
                    future, ways = best(i+1, nxt, after)
                    if future is None or charge + future != fee:
                        continue
                    if rank > ways:
                        rank -= ways
                    else:
                        word.append(str(bit))
                        recent, balance = nxt, after
                        break
            output.append("".join(word))
        return [price, count, output]

    return [solve_query(query) for query in data["queries"]]


def _draw_sequence(rng, level):
    n = (8, 16, 25, 38)[level]
    width = (3, 4, 5, 6)[level]
    fixed = rng.choices((0, 1), k=n)
    opening = balance = rng.randrange(2, 6)
    slots = []
    for bit in fixed:
        changes = rng.choices(range(-2, 3), k=2)
        changes[bit] = min(9-balance, max(-balance, changes[bit]))
        balance += changes[bit]
        slots.append([max(0, balance-rng.randrange(2, 7)), min(10, balance+rng.randrange(2, 7)),
                      *changes, *rng.choices(range(-4, 8), k=4)])
    end = [max(0, balance-1), min(10, balance+1)]
    rules = []
    for start in range(n-1):
        pool = list(range(start, min(start+width+1, n)))
        ids = sorted(rng.sample(pool, rng.randrange(2, len(pool)+1)))
        terms = [[i, rng.choice((-3, -2, 1, 2, 3))] for i in ids]
        planted = sum(w*fixed[i] for i, w in terms)
        fee = rng.choice((None, None, 0, 3, 4, 5, 7))
        shift = 0 if fee is None else rng.randrange(-2, 3)
        rules.append([terms, planted + shift - 1, planted + shift + 1, fee])
    orders = [1, rng.randrange(2, 5), 10**7]
    queries = [{"pins": [], "ranks": orders}]
    for _ in range(2):
        pins = sorted(rng.sample(range(n), 3 + level))
        queries.append({"pins": [[i, fixed[i] if rng.random() < .66 else 1-fixed[i]] for i in pins],
                        "ranks": orders})
    return {"opening": opening, "final": end, "history_width": width,
            "slots": slots, "rules": rules, "queries": queries}


_SEQUENCE = """Synthesize a minimum-cost binary string, one bit per slot.
A slots row is [min_balance,max_balance,delta0,delta1,fee0,fee1,even_switch,odd_switch].
Start with opening. For bit b pay its fee and apply its balance delta.
The resulting balance must be inside the slot's inclusive interval. The
ending balance must be inside final. Additional transition fees are defined
by the variant below.

Each rule is [terms,minimum,maximum,penalty], with terms given as pairs
[slot_index,integer_coefficient]. Compute the sum of coefficient times bit.
If this is outside the inclusive interval, add penalty, or forbid the
assignment if penalty is null. A slot can affect multiple rules. The
largest and smallest slot indices of a rule differ by at most history_width.
Fees and coefficients can be negative, and rule penalties apply once per
violated rule. Each query independently requires all of its pins, given
as [slot_index, required_bit]. Minimize the total of slot, transition and
rule fees exactly. Count minimum-cost strings exactly. For each positive
one-based ranks entry, give the string at that rank among minimum-cost
strings in lexicographic order, or null if out of range. The result per
query is [minimum_cost, count, ranked_strings]. If no solution is feasible,
use null minimum_cost, count 0, and a null entry for every rank. There
are at most 38 slots and six steps of rule history."""


_FAMILIES = (
    ("Coupled weighted exact cover", _COVER,
     ("No omissions are permitted. Ignore max_omissions.",
      "Each query permits up to its max_omissions omitted cells."),
     _cover, _draw_cover),
    ("Constrained weighted sequence synthesis", _SEQUENCE,
     ("Transition fees are disabled.",
      "When the current bit differs from the previous bit, add the current slot's even_switch or odd_switch fee according to the balance BEFORE applying this slot's delta. The first slot has no transition fee."),
     _sequence, _draw_sequence),
)


def generate(seed):
    cases = []
    for group, (title, problem, variants, solver, draw) in enumerate(_FAMILIES):
        for variant in range(2):
            identifier = f"P{group*2+variant+1:02d}"
            rng = random.Random(f"NOEMA/v5.2/{identifier}/{seed}")

            def batch(levels, generator):
                instances = [draw(generator, level) for level in levels]
                encoded = json.dumps({"instances": instances}, separators=(",", ":"))
                expected = json.dumps([solver(data, variant) for data in instances], separators=(",", ":"))
                if max(len(encoded), len(expected)) > 60000:
                    raise ValueError(f"{identifier} input exceeds sandbox capacity")
                return {"input": encoded, "expected": expected}

            sample = batch((0,), random.Random(f"NOEMA/v5.2/{identifier}/public"))
            hidden = [batch((1+i%3, 2+i%2), rng) for i in range(8)]
            prompt = (f"{title}\n\nReturn Python 3.12 source defining solve(data: str) -> str. "
                      "The input is one JSON object with an instances array. Treat every instance independently. "
                      "Return JSON with one outer array entry per instance, preserving order. "
                      f"Use the standard library only.\n\n{problem}\n\n{variants[variant]}\n\n"
                      f"Public input: {sample['input']}\nPublic output: {sample['expected']}")
            cases.append({"id": identifier, "category": "programming", "title": title, "version": "5.2-pilot2", "seed": seed,
                          "difficulty": "expert", "prompt": prompt, "max_tokens": 15000, "timeout": 720,
                          "metadata": {"task_type": "private_frontier_pilot", "family": solver.__name__[1:],
                                       "hidden_test_count": len(hidden), "instances_per_test": 2, "needs_docker": True},
                          "_tests": hidden, "_group": group, "_variant": variant, "_memory_mb": 192})
    return cases


def reference(case):
    solver = _FAMILIES[case["_group"]][3]
    return (inspect.getsource(solver) + "\n\nimport json\n\n"
            "def solve(data: str) -> str:\n"
            f"    return json.dumps([{solver.__name__}(instance, {case['_variant']}) "
            "for instance in json.loads(data)['instances']], separators=(',', ':'))\n")


def grade(case, response):
    return standard.grade(case, response)
