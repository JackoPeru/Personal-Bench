"""Twenty executable problems with coupled state and quantitative witnesses."""

from dataclasses import dataclass
import inspect
import json

from benchmark import programming as standard
from benchmark.frontier.programming import _cover, _draw_cover, _sequence, _draw_sequence, _COVER, _SEQUENCE
from benchmark.v52.common import compact, seeded


def _version_routes(x, risk_adjusted):
    import heapq

    index = {i: row for i, row in enumerate(x["roads"])}
    states = {0: frozenset(range(x["enabled"]))}
    for version, parent, enable, disable in sorted(x["versions"]):
        states[version] = (states[parent] | set(enable)) - set(disable)
    sizes = x["n"]
    result = []
    for version, origin, destination, supply, required_tone in x["queries"]:
        edges = [[] for _ in range(sizes)]
        for row_id in sorted(states[version]):
            a, b, cost, drain, tone, fee = index[row_id]
            edges[a].append((row_id, b, cost, drain, tone, fee))
        start = (origin, supply, -1, 0)
        distances = {start: 0}
        ties = {start: 1}
        witnesses = {start: ()}
        pending = [(0, start)]
        opt = None
        finals = []
        while pending:
            cost, state = heapq.heappop(pending)
            if cost != distances[state]:
                continue
            if opt is not None and cost > opt:
                break
            station, power, last_tone, used = state
            if station == destination and used:
                opt = cost
                finals.append(state)
                continue
            for row, b, fee, drain, tone, adjustment in edges[station]:
                if tone == last_tone:
                    continue
                choices = [(drain, fee, used, 0)]
                if not used and tone == required_tone:
                    choices.append((max(0, drain - 2), fee + (adjustment if risk_adjusted else 0), 1, 1))
                for spent, weight, new_used, flag in choices:
                    if spent > power:
                        continue
                    target = (b, power - spent, tone, new_used)
                    value = cost + weight
                    witness = witnesses[state] + ((row, flag),)
                    if target not in distances or value < distances[target]:
                        distances[target] = value
                        ties[target] = ties[state]
                        witnesses[target] = witness
                        heapq.heappush(pending, (value, target))
                    elif value == distances[target]:
                        ties[target] += ties[state]
                        witnesses[target] = min(witnesses[target], witness)
        result.append(
            None
            if opt is None
            else [
                opt,
                sum(ties[node] for node in finals),
                [list(row) for row in min(witnesses[node] for node in finals)],
            ]
        )
    return result


def _draw_routes(rng, level):
    n = (5, 9, 15, 20)[level]
    roads = [[i, i + 1, 2, 1, i % 3, rng.randrange(-1, 3)] for i in range(n - 1)]
    for _ in range(n * 4):
        a, b = rng.sample(range(n), 2)
        roads.append([a, b, rng.randrange(2, 9), rng.randrange(0, 5), rng.randrange(3), rng.randrange(-1, 4)])
    slots = sorted(rng.sample(range(3, 500), 4 + level * 4))
    versions = []
    for at, v in enumerate(slots):
        variants = rng.sample(range(len(roads)), 6)
        versions.append([v, rng.choice([0, *slots[:at]]), variants[:3], variants[3:]])
    rng.shuffle(versions)
    queries = [[0, 0, n - 1, n, 0]] + [
        [rng.choice(slots), rng.randrange(n), rng.randrange(n), rng.randrange(3, 15), rng.randrange(3)]
        for _ in range(7 + 3 * level)
    ]
    return {"n": n, "roads": roads, "enabled": len(roads) - n, "versions": versions, "queries": queries}


def _weave(x, penalty_home):
    from functools import lru_cache

    words = x["words"]
    sizes = tuple(map(len, words))
    opening, continuing, wrong, mismatch_all, switch = x["fees"]
    moves = tuple(range(1, 8))
    need = x["triple_columns"]

    @lru_cache(None)
    def solve(pos, last, triples):
        if pos == sizes:
            return (0, 1, ()) if triples == need else None
        if triples + min(a - b for a, b in zip(sizes, pos)) < need:
            return None
        best = None
        for mask in moves:
            consumed = tuple(int(bool(mask >> i & 1)) for i in range(3))
            if any(flag and j >= size for flag, j, size in zip(consumed, pos, sizes)):
                continue
            next_pos = tuple(j + flag for j, flag in zip(pos, consumed))
            complete = mask == 7
            now = triples + complete
            if now > need:
                continue
            chars = [words[i][pos[i]] for i, flag in enumerate(consumed) if flag]
            different = len(set(chars)) > 1
            if complete and different and len(set(chars)) == 3:
                fee = mismatch_all
            else:
                fee = wrong * different
            for i, flag in enumerate(consumed):
                if not flag:
                    fee += continuing if last and not (last >> i & 1) else opening
            if penalty_home and last and not (last & mask):
                fee += switch
            future = solve(next_pos, mask, now)
            if future is None:
                continue
            cost, count, path = future
            candidate = (cost + fee, count, (mask,) + path)
            if best is None or candidate[0] < best[0]:
                best = candidate
            elif candidate[0] == best[0]:
                best = (best[0], best[1] + count, min(best[2], candidate[2]))
        return best

    best = solve((0, 0, 0), 0, 0)
    return None if best is None else [best[0], best[1], list(best[2])]


def _draw_weave(rng, level):
    n = (4, 7, 9, 12)[level]
    words = ["".join(rng.choices("ABCD", k=n + rng.randrange(-1, 2))) for _ in range(3)]
    return {
        "words": words,
        "fees": [
            rng.randrange(2, 7),
            rng.randrange(0, 3),
            rng.randrange(1, 7),
            rng.randrange(4, 11),
            rng.randrange(2, 7),
        ],
        "triple_columns": rng.randrange(1, n),
    }


def _calendar(x, report_holes):
    from collections import deque

    points = x["rectangles"]
    xs = sorted({a for row in points for a in (row[0], row[2])})
    ys = sorted({a for row in points for a in (row[1], row[3])})
    w = [b - a for a, b in zip(xs, xs[1:])]
    h = [b - a for a, b in zip(ys, ys[1:])]
    width, height = len(w), len(h)
    all_cells = {(i, j) for i in range(width) for j in range(height)}

    def adj(i, j):
        return ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))

    def measure(when, limit):
        active = [row for row in points if row[4] <= when < row[5]]
        grid = set()
        for i, j in all_cells:
            ranks = {}
            for left, bottom, right, top, start, stop, layer, rank, value in active:
                if left <= xs[i] < right and bottom <= ys[j] < top:
                    key = (rank, value)
                    ranks[layer] = max(ranks.get(layer, key), key)
            if ranks and sum(row[1] for row in ranks.values()) >= limit:
                grid.add((i, j))
        area = sum(w[i] * h[j] for i, j in grid)
        outline = 0
        for i, j in grid:
            for k, cell in enumerate(adj(i, j)):
                if cell not in grid:
                    outline += h[j] if k < 2 else w[i]
        pending = (all_cells - grid) if report_holes else set(grid)
        count = 0
        while pending:
            origin = pending.pop()
            q = deque([origin])
            boundary = False
            while q:
                i, j = q.popleft()
                boundary |= i in (0, width - 1) or j in (0, height - 1)
                for cell in adj(i, j):
                    if cell in pending:
                        pending.remove(cell)
                        q.append(cell)
            count += int(not report_holes or not boundary)
        return area, outline, count

    results = []
    for start, stop, limit in x["queries"]:
        cuts = sorted({start, stop} | {e for row in points for e in row[4:6] if start < e < stop})
        area_sum, outline_sum, peak = 0, 0, 0
        for a, b in zip(cuts, cuts[1:]):
            area, outline, count = measure(a, limit)
            area_sum += (b - a) * area
            outline_sum += (b - a) * outline
            peak = max(peak, count)
        results.append([area_sum, outline_sum, peak])
    return results


def _draw_calendar(rng, level):
    a, b = rng.randrange(-20, 20), rng.randrange(-20, 20)
    rectangles = [
        [a, b, a + 7, b + 2, 0, 6, 0, 3, 4],
        [a, b + 5, a + 7, b + 7, 0, 6, 0, 3, 4],
        [a, b + 2, a + 2, b + 5, 0, 6, 0, 3, 4],
        [a + 5, b + 2, a + 7, b + 5, 0, 6, 0, 3, 4],
    ]
    for i in range((5, 11, 18, 24)[level]):
        u, v = a + rng.randrange(-4, 12), b + rng.randrange(-4, 12)
        tick = rng.randrange(7)
        rectangles.append(
            [
                u,
                v,
                u + rng.randrange(1, 8),
                v + rng.randrange(1, 8),
                tick,
                tick + rng.randrange(1, 6),
                rng.randrange(3),
                rng.randrange(1, 9),
                rng.randrange(-4, 8),
            ]
        )
    return {
        "rectangles": rectangles,
        "queries": [[0, 6, 4], [0, 9, rng.randrange(1, 8)], [2, 12, rng.randrange(1, 8)]],
    }


def _grammar(x, rotations):
    from functools import lru_cache

    seq = x["symbols"]
    colors = x["rules"]
    size = len(seq)
    target = x["goal"]
    required = x["marked"]

    def solve_rotation(offset):
        order = list(range(offset, size)) + list(range(offset))

        @lru_cache(None)
        def interval(left, right):
            if right == left + 1:
                return {(seq[order[left]], 0): (0, 1, str(order[left]))}
            values = {}
            for cut in range(left + 1, right):
                for (a, used_a), (a_cost, a_ways, a_tree) in interval(left, cut).items():
                    for (b, used_b), (b_cost, b_ways, b_tree) in interval(cut, right).items():
                        for ordinal, (final, fee, marked) in enumerate(colors[a][b]):
                            used = used_a + used_b + marked
                            if used > required:
                                continue
                            cost = a_cost + b_cost + fee + x["split"][order[cut]]
                            count = a_ways * b_ways
                            tree = f"({ordinal},{a_tree},{b_tree})"
                            key = (final, used)
                            saved = values.get(key)
                            if saved is None or cost < saved[0]:
                                values[key] = (cost, count, tree)
                            elif cost == saved[0]:
                                values[key] = (cost, count + saved[1], min(tree, saved[2]))
            return values

        return interval(0, size).get((target, required))

    possible = []
    for offset in x["rotations"] if rotations else [0]:
        answer = solve_rotation(offset)
        if answer is not None:
            cost, count, tree = answer
            possible.append((cost, offset, tree, count))
    if not possible:
        return None
    cost, offset, tree, _ = min(possible)
    return [cost, sum(row[3] for row in possible if row[0] == cost), offset, tree]


def _draw_grammar(rng, level):
    n = (5, 7, 9, 11)[level]
    return {
        "symbols": rng.choices(range(3), k=n),
        "split": rng.choices(range(-3, 4), k=n),
        "rules": [
            [[[rng.randrange(3), rng.randrange(-4, 7), rng.randrange(2)] for _ in range(2)] for _ in range(3)]
            for _ in range(3)
        ],
        "goal": rng.randrange(3),
        "marked": rng.randrange(1, 4),
        "rotations": sorted(rng.sample(range(n), 3)),
    }


def _exchange(x, bilateral_change):
    from functools import lru_cache
    from itertools import combinations

    n = len(x["prices"])
    if n > 20:
        raise ValueError("Too many options")
    conflicts = [sum(1 << j for a, b in x["conflicts"] for i, j in ((a, b), (b, a)) if i == k) for k in range(n)]

    @lru_cache(None)
    def pay(mask):
        return sum(x["prices"][i] for i in range(n) if mask >> i & 1)

    possible = []
    for size in range(2, x["maximum"] + 1):
        for chosen in combinations(range(n), size):
            mask = sum(1 << i for i in chosen)
            if any(conflicts[i] & mask for i in chosen) or pay(mask) > x["budget"]:
                continue
            if len({x["classes"][i] for i in chosen}) < 2:
                continue
            possible.append((mask, chosen, pay(mask)))

    scenarios = []
    for unavailable, rewards, bonuses in x["scenarios"]:
        forbidden = sum(1 << i for i in unavailable)
        eligible = []
        for mask, ids, fee in possible:
            if forbidden & mask:
                continue
            value = (
                sum(rewards[i] for i in ids)
                + sum(c for a, b, c in bonuses if mask >> a & 1 and mask >> b & 1)
                - fee
            )
            eligible.append((mask, ids, value))
        scenarios.append((forbidden, eligible))

    answer = []
    for withheld in x["queries"]:
        records = []
        for base, ids, fee in possible:
            if withheld >= 0 and base >> withheld & 1:
                continue
            outcomes = []
            for forbidden, eligible in scenarios:
                survivors = base & ~forbidden
                candidates = []
                for mask, keys, value in eligible:
                    additions = (mask & ~survivors).bit_count()
                    drops = (survivors & ~mask).bit_count()
                    if additions > x["replacements"] or drops > x["drops"]:
                        continue
                    value -= x["switch_cost"] * (additions + drops * bilateral_change)
                    candidates.append((-value, additions, keys))
                if not candidates:
                    break
                outcomes.append(min(candidates))
            else:
                objective = (max(v for v, _, _ in outcomes), sum(v for v, _, _ in outcomes), fee)
                records.append((objective, ids, outcomes))
        if not records:
            answer.append(None)
            continue
        rank, chosen, outcomes = min(records)
        answer.append(
            [
                list(chosen),
                -rank[0],
                -rank[1],
                rank[2],
                sum(r == rank for r, _, _ in records),
                [[-cost, list(keys)] for cost, _, keys in outcomes],
            ]
        )
    return answer


def _draw_exchange(rng, level):
    n = (7, 9, 11, 13)[level]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    return {
        "prices": rng.choices(range(1, 8), k=n),
        "classes": [i % 3 for i in range(n)],
        "conflicts": [list(row) for row in rng.sample(pairs, n // 2)],
        "scenarios": [
            [
                sorted(rng.sample(range(n), 2 + level // 2)),
                rng.choices(range(-5, 15), k=n),
                [[a, b, rng.randrange(-5, 8)] for a, b in rng.sample(pairs, n)],
            ]
            for _ in range(4)
        ],
        "queries": [-1, rng.randrange(n)],
        "budget": 10 + level * 2,
        "maximum": 3 + level // 2,
        "replacements": 2,
        "drops": 1,
        "switch_cost": rng.randrange(1, 4),
    }


def _game(x, loan):
    from functools import lru_cache

    cards = x["cards"]
    payouts = x["bonuses"]
    periods = x["turns"]

    @lru_cache(None)
    def opt(left, right, turn, cash_a, cash_b, flag_a, flag_b, last):
        if left > right or turn == len(periods):
            return 0, 1, ()
        actor = periods[turn]
        wallet, used = (cash_a, flag_a) if actor == "A" else (cash_b, flag_b)
        options = []
        for i in (left, right) if left != right else (left,):
            fee, reward, color = cards[i]
            fee += payouts[last][color] if last >= 0 else 0
            for borrow in (0, 1) if loan and not used else (0,):
                if borrow and wallet >= fee:
                    continue
                remaining = wallet + borrow * x["loan"] - fee
                if remaining < 0:
                    continue
                nxt = (
                    (remaining, cash_b, used or borrow, flag_b)
                    if actor == "A"
                    else (cash_a, remaining, flag_a, used or borrow)
                )
                v, n, p = opt(left + int(i == left), right - int(i == right), turn + 1, *nxt, color)
                contribution = reward - borrow * x["interest"]
                options.append((v + (contribution if actor == "A" else -contribution), n, ((i, borrow),) + p))
        if not options:
            v, n, p = opt(left, right, turn + 1, cash_a, cash_b, flag_a, flag_b, last)
            return v, n, ((-1, 0),) + p
        value = (max if actor == "A" else min)(row[0] for row in options)
        return value, sum(n for v, n, _ in options if v == value), min(p for v, _, p in options if v == value)

    value, ways, path = opt(0, len(cards) - 1, 0, *x["cash"], False, False, -1)
    return [value, ways, [list(move) for move in path]]


def _draw_game(rng, level):
    n = (6, 10, 14, 18)[level]
    turns = list("AB" * (n // 2))
    rng.shuffle(turns)
    return {
        "cards": [[rng.randrange(1, 7), rng.randrange(-4, 15), rng.randrange(3)] for _ in range(n)],
        "turns": "".join(turns),
        "bonuses": [rng.choices(range(-1, 4), k=3) for _ in range(3)],
        "cash": [n - 2, n - 1],
        "loan": rng.randrange(3, 8),
        "interest": rng.randrange(1, 5),
    }


def _walks(x, energy_bonus):
    # All matrices represent one phase's exact transition counts modulo MOD.
    mod = 1_000_000_007
    size = x["n"] * 2
    phases = x["period"]
    table = [[{} for _ in range(size)] for _ in range(phases)]
    for a, b, phase, toggle, weight, bonus in x["arcs"]:
        for bit in (0, 1):
            u, v = 2 * a + bit, 2 * b + (bit ^ toggle)
            row = table[phase][u]
            row[v] = (row.get(v, 0) + weight + (bonus if energy_bonus and bit else 0)) % mod

    def multiply(left, right):
        out = [{} for _ in range(size)]
        for i, row in enumerate(left):
            for m, first in row.items():
                for j, second in right[m].items():
                    out[i][j] = (out[i].get(j, 0) + first * second) % mod
        return out

    cycles = {}
    for start in range(phases):
        value = [{i: 1} for i in range(size)]
        for step in range(phases):
            value = multiply(value, table[(start + step) % phases])
        cycles[start] = [value]

    def advance(vector, matrix):
        out = [0] * size
        for i, n in enumerate(vector):
            for j, m in matrix[i].items():
                out[j] = (out[j] + n * m) % mod
        return out

    result = []
    for clock, origin, initial, destination, ticks in x["queries"]:
        start = clock % phases
        full, remaining = divmod(ticks, phases)
        bits = cycles[start]
        vector = [0] * size
        vector[2 * origin + initial] = 1
        power = 0
        while full:
            if len(bits) <= power:
                bits.append(multiply(bits[-1], bits[-1]))
            if full & 1:
                vector = advance(vector, bits[power])
            full //= 2
            power += 1
        for step in range(remaining):
            vector = advance(vector, table[(start + step) % phases])
        result.append(vector[2 * destination : 2 * destination + 2])
    return result


def _draw_walks(rng, level):
    n = (4, 6, 8, 11)[level]
    period = 2 + level
    arcs = []
    for phase in range(period):
        for i in range(n):
            for j in (i, (i + 1) % n, rng.randrange(n)):
                arcs.append([i, j, phase, rng.randrange(2), rng.randrange(1, 10), rng.randrange(1, 8)])
    rng.shuffle(arcs)
    queries = [
        [
            rng.randrange(20),
            rng.randrange(n),
            rng.randrange(2),
            rng.randrange(n),
            rng.randrange(10 ** (3 + level * 3), 10 ** (4 + level * 3)),
        ]
        for _ in range(5 + level)
    ]
    queries.append([period, 0, 1, 0, 0])
    return {"arcs": arcs, "n": n, "period": period, "queries": queries}


def _sequence_orders(x, capacity_fee):
    from functools import lru_cache

    n = len(x["events"])
    full = (1 << n) - 1
    data = x["events"]
    requirements = [sum(1 << i for i in row[4]) for row in data]
    ban = set(map(tuple, x["forbidden"]))

    @lru_cache(None)
    def opt(mask, last, level):
        if mask == full:
            return (0, 1, ()) if level == x["finish"] else None
        slot = mask.bit_count()
        moves = []
        for idx, (left, right, delta, price, _) in enumerate(data):
            if mask >> idx & 1 or requirements[idx] & ~mask or not left <= slot <= right or (last, idx) in ban:
                continue
            transition = x["transition"][last][idx] if last >= 0 else 0
            new_level = level + delta - (transition if capacity_fee else 0)
            if not 0 <= new_level <= x["capacity"]:
                continue
            tail = opt(mask | 1 << idx, idx, new_level)
            if tail is None:
                continue
            fee, ways, sequence = tail
            moves.append((fee + price + (0 if capacity_fee else transition), ways, (idx,) + sequence))
        if not moves:
            return None
        best = min(row[0] for row in moves)
        return (
            best,
            sum(count for fee, count, _ in moves if fee == best),
            min(order for fee, _, order in moves if fee == best),
        )

    result = opt(0, -1, x["opening"])
    return None if result is None else [result[0], result[1], list(result[2])]


def _draw_orders(rng, level):
    n = (5, 8, 10, 13)[level]
    order = rng.sample(range(n), n)
    opening = level + 3
    capacity = opening + 4
    level_now = opening
    events = [None] * n
    transition = [[rng.randrange(-1, 3) for _ in range(n)] for _ in range(n)]
    for j, i in enumerate(order):
        delta = rng.randrange(max(-2, -level_now), min(3, capacity - level_now + 1))
        level_now += delta
        events[i] = [
            max(0, j - rng.randrange(1, 6)),
            min(n - 1, j + rng.randrange(1, 6)),
            delta,
            rng.randrange(-3, 9),
            [rng.choice(order[:j])] if j and rng.random() < 0.25 else [],
        ]
    matches = set(zip(order, order[1:]))
    forbidden = [
        list(row)
        for row in ((i, j) for i in range(n) for j in range(n) if i != j and (i, j) not in matches)
        if rng.random() < 0.08
    ]
    return {
        "events": events,
        "transition": transition,
        "opening": opening,
        "capacity": capacity,
        "finish": level_now,
        "forbidden": forbidden,
    }


@dataclass(frozen=True)
class Problem:
    name: str
    contract: str
    variants: tuple[str, str]
    solve: object
    draw: object


_PROBLEMS = (
    Problem(
        "Coupled exact cover with competing placements",
        _COVER,
        ("No omissions are permitted.", "Allow up to max_omissions omitted cells per query."),
        _cover,
        _draw_cover,
    ),
    Problem(
        "Synthesis and unranking with local balance rules",
        _SEQUENCE,
        (
            "Transition fees are disabled.",
            "When the current bit differs from the previous bit, add the current slot's even_switch or odd_switch fee according to the pre-update balance parity. No fee on the first bit.",
        ),
        _sequence,
        _draw_sequence,
    ),
    Problem(
        "Versioned routes with a mandatory coupon",
        """Initially enable road indices [0,enabled). Each version row
[id,parent,enable,disable] copies the enabled set from an earlier parent
(version 0 is initial), enables the listed IDs and then disables the listed
IDs. The rows arrive out of order. Every directed road is
[from,to,fee,power_drain,tone,coupon_fee_change]. Each independent query
[version,source,destination,power,coupon_tone] uses that version. Start with
no previous tone and given power. A road requires remaining power and a
different tone from the preceding road. Take exactly one coupon and only
on a road of coupon_tone. It reduces that road's drain by two floored at
zero. Find the cheapest walk that arrives with the coupon used. Visiting
the destination before use is allowed. Stop on the first arrival after use.
All per-step fees are positive. Report [fee,count,first_walk] or null.
Count distinct walks including coupon positions. The walk is an array of
[road_id,used_coupon_on_this_step] (flag 0/1). Use lexicographic order.""",
        ("The coupon never changes fees.", "The coupon also adds coupon_fee_change to that road's fee."),
        _version_routes,
        _draw_routes,
    ),
    Problem(
        "Triple sequence alignment with restricted shared columns",
        """Align three words with columns. A column chooses a nonzero
three-bit mask (1 through 7) and consumes one next character from each
included word. The low bit refers to word zero. Out-of-bounds consumption
is forbidden. End after consuming all words. Exactly triple_columns columns
must have mask 7. fees is [open_gap,continue_gap,mismatch,three_distinct,switch].
For each absent word pay continue_gap if it was absent in the previous
column, otherwise open_gap. The first column has no previous gaps. If chosen
characters differ pay mismatch once, except a column of three different
characters costs three_distinct instead of mismatch. Count all distinct
minimum-cost mask sequences. Output [cost,count,first], with lexicographically
first array of mask integers, or null if infeasible.""",
        (
            "No additional switch charges.",
            "When consecutive columns have disjoint masks, also pay switch. No switch charge on the first column.",
        ),
        _weave,
        _draw_weave,
    ),
    Problem(
        "Time-integrated topology under competing layers",
        """Each rectangles row is [left,bottom,right,top,start,stop,layer,
rank,weight]. It applies on [left,right) × [bottom,top) at times [start,stop).
At a point and time, keep only the covering rectangle of highest (rank,weight)
per layer. Sum the kept weights; if at least one exists and the sum reaches
the threshold, that point is occupied. Adjacency requires a shared edge
segment of positive length. For query [start,stop,threshold], return
[time_integral_of_occupied_area,time_integral_of_total_boundary_length,peak].
Integrate on the half-open interval using exact integer coordinates and ticks.
Total boundary length includes interior holes. peak is the maximum of the
quantity in the variant among constant-state time segments of positive
duration. Dry regions touching infinity are unbounded.""",
        ("peak counts occupied components.", "peak counts bounded dry components."),
        _calendar,
        _draw_calendar,
    ),
    Problem(
        "Ambiguous grammar with operator alternatives and activation count",
        """A full binary tree parenthesizes the ordered input symbols.
Leaves have zero cost. For children yielding symbols a and b, rules[a][b]
lists alternatives [result,fee,marked], where marked is 0 or 1. Its
alternative index is local to this pair (starting at 0). Add subtree costs,
fee and split[k] where k is the original index of the first leaf on the
right. Exactly marked internal nodes must use marked alternatives as specified
by the input's marked field. The root must yield goal. Return
[minimum_cost,count,rotation,tree] across permitted rotations and trees, or
null. Count distinct (rotation,labeled_tree) pairs. A leaf is a decimal
original index and a node is (local_alternative,left,right) without spaces.
Break cost ties by smaller rotation, then lexicographic tree string.""",
        (
            "Use only the original order at rotation 0.",
            "Use exactly the offsets listed in rotations, reading from each offset then wrapping.",
        ),
        _grammar,
        _draw_grammar,
    ),
    Problem(
        "Two-stage exchange with coupled scenario restrictions",
        """A legal set has size 2 through maximum, includes at least two
classes, costs at most budget and contains neither forbidden pair together.
Each query is -1 or an index barred from the initial set ONLY. For each
legal initial set, face each scenario [unavailable,rewards,bonuses] separately.
The replacement set is legal, avoids unavailable IDs, drops at most drops
surviving initial members and introduces at most replacements new members
outside the survivors. Its value sums its rewards and bonuses [a,b,value]
when both endpoints are selected, subtracts its full price and the variant's
switching costs. Choose highest value per scenario, then fewest additions,
then lexicographically smallest sorted IDs. Discard an initial set with
any infeasible scenario. Rank initial sets by largest worst value, then
largest sum of values, then smallest initial price. Pick lexicographically
first initial set among these ties. Per query return [initial,worst,sum,
initial_price,tie_count,repairs], where repairs lists [value,IDs] for every
scenario in order. Return null if no feasible initial set.""",
        (
            "Pay switch_cost per introduction only.",
            "Pay switch_cost for each introduction and each deliberate drop among survivors.",
        ),
        _exchange,
        _draw_exchange,
    ),
    Problem(
        "End-picking game with directional charges and credit",
        """Each card is [price,points,color]. A player takes a card from
either end, following the given turns characters A or B. If there is one
card it is a single choice. Add bonuses[previous_card_color][color] to its
price except for the first pick. Each player pays from independent cash
and keeps their own points. A player must pick when they have any legal
option and otherwise passes. A pass leaves the cards and color unchanged.
Stop when all turns or cards are exhausted. A maximizes A minus B, and B
minimizes it. Return [difference,count,first] where count counts complete
play paths under optimal local choices at every turn. first is the
lexicographically first array of [original_card_index,borrow_flag] steps.
Use [-1,0] for a pass. Borrowing rules are specified separately.""",
        (
            "No borrowing. The borrow flag is always zero.",
            "Each player can once immediately add loan to their cash to afford a currently unaffordable card, losing interest points to do so. The loan is never repaid separately.",
        ),
        _game,
        _draw_game,
    ),
    Problem(
        "Long periodic transfer chains with a carried bit",
        """Each directed arcs row is [from,to,phase,toggle,weight,bonus].
At every tick take one arc of phase equal to current clock modulo period.
Parallel arcs are independent. Toggle is 0 or 1 and XORs the carried bit
after the move. A route's multiplicity multiplies the effective weights of
its arcs, then route multiplicities are summed modulo 1000000007.
For query [start_clock,origin,initial_bit,destination,ticks], report the
two totals at the destination after EXACTLY ticks moves, for final bits
0 and 1. A route of zero moves has multiplicity one. No waiting.
A query can have more than a trillion moves. There are at most 11 stations and 5 phases.""",
        (
            "Effective weight is weight.",
            "Effective weight is weight plus bonus exactly when the pre-move carried bit is 1.",
        ),
        _walks,
        _draw_walks,
    ),
    Problem(
        "Minimum-cost linearization with directional balance",
        """Every events row is [earliest_slot,latest_slot,balance_delta,
price,prerequisite_indices]. Arrange all distinct events in an order.
Each zero-based position must respect its inclusive window and all its
prerequisites must precede it. No directed adjacency in forbidden may
occur. Add each delta to the current balance, which starts at opening.
A transition charge from the previous event is transition[previous][current];
its effect is specified below. There is no charge on the first event.
Each resulting balance must be in [0,capacity] and the final balance must
be finish. Minimize total money paid, count all ties exactly and return
[price,count,lexicographically_first_event_order], or null. There
are at most 13 events. Charges and deltas can have either sign.""",
        (
            "A transition charge adds to price only, with no balance effect.",
            "Subtract each transition charge from balance at the same time as adding the event delta. Total money includes event prices only.",
        ),
        _sequence_orders,
        _draw_orders,
    ),
)


def generate(seed):
    cases = []
    for group, problem in enumerate(_PROBLEMS):
        for variant in range(2):
            identifier = f"P{group*2+variant+1:02d}"
            rng = seeded(seed, identifier)

            def batch(levels, random_source):
                items = [problem.draw(random_source, tier) for tier in levels]
                inputs = compact({"instances": items})
                output = compact([problem.solve(x, variant) for x in items])
                if max(len(inputs.encode()), len(output.encode())) > 60000:
                    raise ValueError(f"{identifier} exceeds sandbox case bounds")
                return {"input": inputs, "expected": output}

            example = batch((0,), seeded(0, identifier, "examples"))
            hidden = [batch((1 + i % 3, 2 + i % 2), rng) for i in range(8)]
            prompt = (
                f"{problem.name}\n\nReturn Python 3.12 source defining solve(data: str) -> str. "
                "The JSON input contains instances. Solve each independently and return a JSON array "
                "in that order. Use the standard library only. Indices start at 0 unless specified. "
                "\n\n"
                + problem.contract
                + "\n\n"
                + problem.variants[variant]
                + f"\n\nPublic input: {example['input']}\nPublic output: {example['expected']}"
            )
            cases.append(
                {
                    "id": identifier,
                    "category": "programming",
                    "version": "5.2",
                    "seed": seed,
                    "title": problem.name,
                    "difficulty": "expert",
                    "prompt": prompt,
                    "max_tokens": 18000,
                    "timeout": 900,
                    "metadata": {
                        "task_type": "full_frontier",
                        "family": problem.solve.__name__[1:],
                        "hidden_test_count": len(hidden),
                        "instances_per_test": 2,
                        "needs_docker": True,
                    },
                    "_tests": hidden,
                    "_group": group,
                    "_variant": variant,
                    "_memory_mb": 192,
                }
            )
    return cases


def reference(case):
    solver = _PROBLEMS[case["_group"]].solve
    return (
        inspect.getsource(solver) + "\n\nimport json\n\n"
        "def solve(data: str) -> str:\n"
        f"    return json.dumps([{solver.__name__}(instance, {case['_variant']}) "
        "for instance in json.loads(data)['instances']], separators=(',', ':'))\n"
    )


def grade(case, response):
    return standard.grade(case, response)
