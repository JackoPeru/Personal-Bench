"""Ten algorithm families, with two independently evaluated variants each."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
import inspect
import json
import random

from benchmark import programming as runtime


@dataclass(frozen=True)
class Family:
    title: str
    contract: str
    variants: tuple[str, str]
    solve: Callable[[dict[str, Any], int], Any]
    draw: Callable[[random.Random, int], dict[str, Any]]


def _temporal_signs(case, variant):
    answers = []
    for day, source, target, failed in case["queries"]:
        edges = [[] for _ in range(case["n"])]
        for u, v, parity, start, end, zone in case["links"]:
            if start <= day < end and (not variant or zone != failed):
                edges[u].append((v, parity))
                edges[v].append((u, parity))
        color = {}
        roots = {}
        sizes = {}
        contradictions = set()
        for root, _ in enumerate(edges):
            if root in color:
                continue
            color[root] = 0
            stack = [root]
            sizes[root] = 0
            while stack:
                node = stack.pop()
                roots[node] = root
                sizes[root] += 1
                for other, parity in edges[node]:
                    required = color[node] ^ parity
                    if other not in color:
                        color[other] = required
                        stack.append(other)
                    elif color[other] != required:
                        contradictions.add(root)
        root = roots[source]
        relation = ("disconnected" if root != roots[target] else
                    "contradiction" if root in contradictions else
                    "different" if color[source] != color[target] else "same")
        answers.append([relation, sizes[root], len(contradictions)])
    return answers


def _draw_signs(rng, level):
    n = (5, 12, 21, 40)[level]
    truth = rng.choices((0, 1), k=n)
    links = []
    for idx in range(n * 4):
        u, v = rng.sample(range(n), 2)
        start = rng.randrange(10)
        value = truth[u] ^ truth[v] ^ int(idx % 7 == 0)
        links.append([u, v, value, start, start + rng.randrange(1, 8), rng.randrange(4)])
    queries = [[rng.randrange(18), rng.randrange(n), rng.randrange(n), rng.randrange(4)]
               for _ in range(5 + level * 10)]
    queries.extend([[links[0][3], *links[0][:2], links[0][-1]],
                    [links[0][4], *links[0][:2], links[0][-1]], [17, 0, 0, 0]])
    return {"n": n, "links": links, "queries": queries}


def _parse_forest(case, variant):
    from functools import lru_cache

    symbols = case["symbols"]
    table = case["combine"]
    splits = case["split"]
    goal = case["target"]

    def solve_order(offset):
        order = list(range(offset, len(symbols))) + list(range(offset))
        n = len(order)

        @lru_cache(None)
        def interval(left, right):
            if right == left + 1:
                return {symbols[order[left]]: (0, 1, str(order[left]))}
            options = {}
            for cut in range(left + 1, right):
                for a, first in interval(left, cut).items():
                    for b, second in interval(cut, right).items():
                        new, fee = table[a][b]
                        cost = first[0] + second[0] + fee + splits[order[cut]]
                        ways = first[1] * second[1]
                        tree = "(" + first[2] + "," + second[2] + ")"
                        old = options.get(new)
                        if old is None or cost < old[0]:
                            options[new] = (cost, ways, tree)
                        elif cost == old[0]:
                            options[new] = (cost, old[1] + ways, min(old[2], tree))
            return options

        return interval(0, n).get(goal)

    rotations = case["rotations"] if variant else [0]
    good = [(offset, answer) for offset in rotations if (answer := solve_order(offset)) is not None]
    if not good:
        return None
    cost = min(answer[0] for _, answer in good)
    ties = [(offset, tree) for offset, (fee, _, tree) in good if fee == cost]
    ways = sum(count for _, (fee, count, _) in good if fee == cost)
    offset, tree = min(ties)
    return [cost, ways, offset, tree]


def _draw_forest(rng, level):
    n = (5, 9, 12, 16)[level]
    return {"symbols": rng.choices(range(4), k=n),
            "combine": [[[rng.randrange(4), rng.randint(-2, 4)] for _ in range(4)] for _ in range(4)],
            "split": rng.choices(range(-2, 4), k=n), "target": rng.randrange(4),
            "rotations": sorted(rng.sample(range(n), level + 2))}


def _transport(case, variant):
    n = case["n"]

    def ship(need, changed, limit):
        graph = [[] for _ in range(n)]

        def add(a, b, capacity, price):
            graph[a].append([b, capacity, price, len(graph[b])])
            graph[b].append([a, 0, -price, len(graph[a]) - 1])

        for i, (a, b, capacity, price) in enumerate(case["arcs"]):
            if i == changed:
                capacity = min(capacity, limit) if variant else 0
            add(a, b, capacity, price)
        sent = charge = 0
        while sent < need:
            distances = [float("inf")] * n
            parents = [None] * n
            distances[0] = 0
            for _ in range(n - 1):
                improved = False
                for a, edges in enumerate(graph):
                    for i, (b, units, price, _) in enumerate(edges):
                        if units and distances[a] + price < distances[b]:
                            distances[b] = distances[a] + price
                            parents[b] = (a, i)
                            improved = True
                if not improved:
                    break
            if parents[-1] is None:
                break
            units = need - sent
            node = n - 1
            while node:
                a, i = parents[node]
                units = min(units, graph[a][i][1])
                node = a
            node = n - 1
            while node:
                a, i = parents[node]
                edge = graph[a][i]
                edge[1] -= units
                graph[node][edge[3]][1] += units
                node = a
            sent += units
            charge += units * distances[-1]
        return [sent, charge]

    return [ship(need, changed, limit) for need, changed, limit in case["queries"]]


def _draw_transport(rng, level):
    n = (6, 12, 19, 28)[level]
    arcs = []
    for a in range(n - 1):
        for b in range(a + 1, n):
            if b == a + 1 or rng.random() < .18:
                arcs.append([a, b, rng.randrange(1, 12), rng.randrange(-8, 14)])
                if rng.random() < .08:
                    arcs.append([a, b, rng.randrange(1, 12), rng.randrange(-8, 14)])
    rng.shuffle(arcs)
    queries = [[rng.randrange(1, 25), rng.randrange(-1, len(arcs)), rng.randrange(7)]
               for _ in range(4 + level * 2)]
    queries.extend([[0, -1, 0], [8, 0, 3]])
    return {"n": n, "arcs": arcs, "queries": queries}


def _terrain(case, variant):
    xs = sorted({x for x1, _, x2, _, _ in case["rectangles"] for x in (x1, x2)})
    ys = sorted({y for _, y1, _, y2, _ in case["rectangles"] for y in (y1, y2)})
    widths = [b - a for a, b in zip(xs, xs[1:])]
    heights = [b - a for a, b in zip(ys, ys[1:])]
    nx, ny = len(widths), len(heights)
    answer = []
    for day, threshold in case["queries"]:
        grid = set()
        for i, x in enumerate(xs[:-1]):
            for j, y in enumerate(ys[:-1]):
                votes = [weight for x1, y1, x2, y2, weight in case["rectangles"][:day]
                         if x1 <= x < x2 and y1 <= y < y2]
                if votes and sum(votes) >= threshold:
                    grid.add((i, j))
        area = sum(widths[i] * heights[j] for i, j in grid)
        outline = 0
        seen = set()
        largest = 0
        parts = 0
        for start in grid:
            if start in seen:
                continue
            parts += 1
            group_area = 0
            pending = [start]
            seen.add(start)
            while pending:
                i, j = pending.pop()
                width, height = widths[i], heights[j]
                group_area += width * height
                sides = ((i - 1, j, height), (i + 1, j, height),
                         (i, j - 1, width), (i, j + 1, width))
                for u, v, length in sides:
                    if (u, v) not in grid:
                        outline += length
                    elif (u, v) not in seen:
                        seen.add((u, v))
                        pending.append((u, v))
            largest = max(largest, group_area)
        if not variant:
            answer.append([area, outline, parts])
            continue

        # An empty compressed cell on the bounding box connects to infinity.
        dry = {(i, j) for i in range(nx) for j in range(ny)} - grid
        holes = 0
        while dry:
            pending = [dry.pop()]
            boundary = False
            while pending:
                i, j = pending.pop()
                boundary |= i in (0, nx - 1) or j in (0, ny - 1)
                for cell in ((i-1, j), (i+1, j), (i, j-1), (i, j+1)):
                    if cell in dry:
                        dry.remove(cell)
                        pending.append(cell)
            holes += not boundary
        answer.append([area, holes, largest])
    return answer


def _draw_terrain(rng, level):
    x, y = rng.randrange(-20, 20), rng.randrange(-20, 20)
    # A rectangle frame gives an actual enclosed dry component.
    rectangles = [[x, y, x + 7, y + 2, 4], [x, y + 5, x + 7, y + 7, 4],
                  [x, y + 2, x + 2, y + 5, 4], [x + 5, y + 2, x + 7, y + 5, 4]]
    for _ in range((3, 10, 18, 30)[level]):
        a, b = x + rng.randrange(-5, 15), y + rng.randrange(-5, 15)
        rectangles.append([a, b, a + rng.randrange(1, 13), b + rng.randrange(1, 13),
                           rng.choice((-5, -2, 1, 3, 4))])
    queries = [[4, 4], [0, 1], [rng.randrange(1, len(rectangles) + 1), rng.randrange(1, 6)],
               [len(rectangles), rng.randrange(1, 6)]]
    return {"rectangles": rectangles, "queries": queries}


def _routes(case, variant):
    import heapq

    edges = [[] for _ in range(case["n"])]
    for i, (u, v, spend, travel, period, phase, tone) in enumerate(case["roads"]):
        edges[u].append((i, v, spend, travel, period, phase, tone))
    capacity, start, goal = case["capacity"], case["start"], case["goal"]
    recharge = case["recharge"]
    initial = (start, capacity, -1, False, 0)
    distances = {initial: 0}
    ways = {initial: 1}
    paths = {initial: ()}
    queue = [(0, initial)]
    best = None
    finals = []
    while queue:
        time, state = heapq.heappop(queue)
        if time != distances[state]:
            continue
        if best is not None and time > best:
            break
        node, energy, previous, used, _ = state
        if node == goal:
            best = time
            finals.append(state)
            continue
        for idx, target, spend, travel, period, phase, tone in edges[node]:
            if tone == previous:
                continue
            options = [(energy, used, 0)]
            if variant and not used and recharge[node] and energy < capacity:
                options.append((capacity, True, recharge[node]))
            for available, charged, delay in options:
                if spend > available:
                    continue
                now = time + delay
                finish = now + (phase - now) % period + travel
                nxt = (target, available - spend, tone, charged, finish % 12)
                step = (idx, int(charged and not used))
                candidate = paths[state] + (step,)
                old = distances.get(nxt)
                if old is None or finish < old:
                    distances[nxt], ways[nxt], paths[nxt] = finish, ways[state], candidate
                    heapq.heappush(queue, (finish, nxt))
                elif finish == old:
                    ways[nxt] += ways[state]
                    paths[nxt] = min(paths[nxt], candidate)
    if not finals:
        return None
    return [best, sum(ways[state] for state in finals), [list(step) for step in min(paths[s] for s in finals)]]


def _draw_routes(rng, level):
    n = (5, 10, 15, 23)[level]
    roads = [[i, i + 1, 1, 2, 2, i % 2, i % 2] for i in range(n - 1)]
    for _ in range(n * 3):
        a, b = rng.sample(range(n), 2)
        period = rng.choice((2, 3, 4, 6))
        roads.append([a, b, rng.randrange(0, 6), rng.randrange(1, 6), period,
                      rng.randrange(period), rng.randrange(3)])
    rng.shuffle(roads)
    return {"n": n, "roads": roads, "capacity": rng.randrange(4, 9), "start": 0, "goal": n - 1,
            "recharge": rng.choices((0, 1, 2, 3, 4), k=n)}


def _schedule(case, variant):
    from functools import lru_cache

    jobs = case["jobs"]
    transition = case["setup"]
    minimum = case["required"]
    size = len(jobs)
    prerequisites = [sum(1 << idx for idx in job[6]) for job in jobs]

    @lru_cache(None)
    def visit(selected, last, clock, fuel):
        present = {jobs[i][4] for i in range(size) if selected >> i & 1}
        best = (0, clock, 1, ()) if minimum in present else None
        for i, (release, due, duration, value, kind, draw, _) in enumerate(jobs):
            if selected >> i & 1 or prerequisites[i] & ~selected or draw > fuel:
                continue
            setup = transition[last][kind] if last != -1 else 0
            start = max(clock + setup, release)
            finish = start + duration
            if finish > due:
                continue
            gain = value - (start - release) if variant else value
            sub = visit(selected | (1 << i), kind, finish, fuel - draw)
            if sub is None:
                continue
            score, end, count, suffix = sub
            candidate = (gain + score, end, count, (i,) + suffix)
            if best is None or (-candidate[0], candidate[1]) < (-best[0], best[1]):
                best = candidate
            elif candidate[:2] == best[:2]:
                best = (best[0], best[1], best[2] + count, min(candidate[3], best[3]))
        return best

    best = visit(0, -1, 0, case["fuel"])
    return None if best is None else [*best[:3], list(best[3])]


def _draw_schedule(rng, level):
    n = (4, 8, 10, 12)[level]
    jobs = []
    for idx in range(n):
        release = rng.randrange(8)
        jobs.append([release, release + rng.randrange(2, 15), rng.randrange(1, 5),
                     rng.randrange(-2, 20), rng.randrange(3), rng.randrange(1, 5),
                     rng.sample(range(idx), 1) if idx > 0 and rng.random() < .3 else []])
    return {"jobs": jobs, "fuel": rng.randrange(n // 2, n + 4), "required": rng.randrange(3),
            "setup": [rng.choices(range(5), k=3) for _ in range(3)]}


def _edit_alignment(case, variant):
    first, second = case["a"], case["b"]
    n, m = len(first), len(second)
    open_cost, extend, edit, swap, limit = case["costs"]
    states = {(0, 0): {("match", 0): (0, 1, "")}}

    def update(i, j, last, count, cost, ways, path):
        bucket = states.setdefault((i, j), {})
        key = (last, count)
        old = bucket.get(key)
        if old is None or cost < old[0]:
            bucket[key] = (cost, ways, path)
        elif cost == old[0]:
            bucket[key] = (cost, old[1] + ways, min(old[2], path))

    for i in range(n + 1):
        for j in range(m + 1):
            for (last, count), (cost, ways, path) in states.get((i, j), {}).items():
                if i < n:
                    update(i+1, j, "delete", count, cost + (extend if last == "delete" else open_cost),
                           ways, path + "D")
                if j < m:
                    update(i, j+1, "insert", count, cost + (extend if last == "insert" else open_cost),
                           ways, path + "I")
                if i < n and j < m:
                    equal = first[i] == second[j]
                    update(i+1, j+1, "match", count, cost + (0 if equal else edit),
                           ways, path + ("M" if equal else "X"))
                if (count < limit and last not in ("delete", "insert") and i+1 < n and j+1 < m
                        and first[i] != first[i+1] and first[i:i+2] == second[j:j+2][::-1]):
                    update(i+2, j+2, "swap", count+1, cost + swap, ways, path + "T")
    possible = [value for (_, count), value in states[n, m].items() if not variant or count == limit]
    if not possible:
        return None
    cost = min(row[0] for row in possible)
    return [cost, sum(ways for total, ways, _ in possible if total == cost),
            min(path for total, _, path in possible if total == cost)]


def _draw_edit(rng, level):
    n = (4, 8, 12, 21)[level]
    a = rng.choices("ABCD", k=n)
    b = a[:]
    for _ in range(n // 3):
        i = rng.randrange(n - 1)
        b[i], b[i+1] = b[i+1], b[i]
    if rng.random() < .8:
        b.insert(rng.randrange(n + 1), rng.choice("ABCD"))
    if rng.random() < .6:
        b.pop(rng.randrange(len(b)))
    return {"a": "".join(a), "b": "".join(b),
            "costs": [rng.randrange(2, 8), rng.randrange(1, 4), rng.randrange(1, 7),
                      rng.randrange(0, 6), rng.randrange(1, min(n // 2, 4) + 1)]}


def _draft_game(case, variant):
    from functools import lru_cache

    items = case["items"]
    links = case["links"]
    turns = case["turns"]

    @lru_cache(None)
    def play(a, b, round_, money_a, money_b):
        if round_ == len(turns):
            return 0, 1, ()
        player = turns[round_]
        own = a if player == "A" else b
        money = money_a if player == "A" else money_b
        legal = []
        for i, (price, points, need) in enumerate(items):
            bit = 1 << i
            if not ((a | b) & bit) and price <= money and (need == -1 or own & (1 << need)):
                legal.append(i)
        if not legal:
            value, count, seq = play(a, b, round_ + 1, money_a, money_b)
            return value, count, (-1,) + seq
        options = []
        for i in legal:
            price, points, _ = items[i]
            bonus = sum(value for u, v, value in links
                        if (u == i and own & (1 << v)) or (v == i and own & (1 << u)))
            charge = min(price, max(0, bonus)) if variant else 0
            if player == "A":
                value, count, seq = play(a | (1 << i), b, round_ + 1, money_a - price + charge, money_b)
                options.append((value + points + bonus, count, (i,) + seq))
            else:
                value, count, seq = play(a, b | (1 << i), round_ + 1, money_a, money_b - price + charge)
                options.append((value - points - bonus, count, (i,) + seq))
        best = (max if player == "A" else min)(row[0] for row in options)
        return best, sum(count for score, count, _ in options if score == best), min(
            seq for score, _, seq in options if score == best)

    score, count, sequence = play(0, 0, 0, *case["funds"])
    return [score, count, list(sequence)]


def _draw_game(rng, level):
    n = (5, 7, 9, 11)[level]
    items = [[rng.randrange(1, 6), rng.randrange(-4, 13),
              rng.randrange(i) if i > 0 and rng.random() < .33 else -1] for i in range(n)]
    links = [[a, b, rng.randrange(-6, 9)] for a in range(n) for b in range(a + 1, n) if rng.random() < .36]
    turns = list("AB" * (2 + level // 2))
    rng.shuffle(turns)
    return {"items": items, "links": links, "turns": "".join(turns), "funds": rng.choices(range(5, 11), k=2)}


def _linearize(case, variant):
    from functools import lru_cache

    jobs = case["events"]
    count = len(jobs)
    all_done = (1 << count) - 1
    deps = [sum(1 << i for i in job[2]) for job in jobs]
    adjacency = set(tuple(p) for p in case["adjacencies"])

    @lru_cache(None)
    def ways(done, last, balance):
        if done == all_done:
            return int(balance == case["final"])
        slot = done.bit_count()
        total = 0
        for i, (start, end, _, delta, hue) in enumerate(jobs):
            if done >> i & 1 or deps[i] & ~done or not start <= slot <= end:
                continue
            if last >= 0 and ((last, i) in adjacency or (variant and jobs[last][4] == hue)):
                continue
            amount = balance + delta
            if 0 <= amount <= case["capacity"]:
                total += ways(done | (1 << i), i, amount)
        return total

    original = ways(0, -1, case["opening"])
    results = []
    for rank in case["ranks"]:
        if rank > original:
            results.append(None)
            continue
        done, last, balance = 0, -1, case["opening"]
        word = []
        while done != all_done:
            slot = done.bit_count()
            for i, (start, end, _, delta, hue) in enumerate(jobs):
                if done >> i & 1 or deps[i] & ~done or not start <= slot <= end:
                    continue
                if last >= 0 and ((last, i) in adjacency or (variant and jobs[last][4] == hue)):
                    continue
                nxt = balance + delta
                if not 0 <= nxt <= case["capacity"]:
                    continue
                suffix = ways(done | (1 << i), i, nxt)
                if rank > suffix:
                    rank -= suffix
                else:
                    word.append(i)
                    done, last, balance = done | (1 << i), i, nxt
                    break
        results.append(word)
    return [original, results]


def _draw_linearize(rng, level):
    n = (5, 9, 12, 15)[level]
    order = rng.sample(range(n), n)
    jobs = [None] * n
    opening = rng.randrange(2, 6)
    capacity = opening + rng.randrange(2, 5)
    balance = opening
    for pos, index in enumerate(order):
        delta = rng.randrange(max(-2, -balance), min(2, capacity-balance) + 1)
        balance += delta
        jobs[index] = [max(0, pos - rng.randrange(1, 7)), min(n-1, pos + rng.randrange(1, 7)),
                       rng.sample(order[:pos], 1) if pos > 0 and rng.random() < .35 else [],
                       delta, pos % 3]
    adj = [[a, b] for a, b in zip(order, order[2:]) if rng.random() < .6]
    return {"events": jobs, "adjacencies": adj, "capacity": capacity, "opening": opening,
            "final": balance, "ranks": [1, rng.randrange(2, 20), rng.randrange(20, 300), 10**9]}


def _reserves(case, variant):
    from functools import lru_cache

    demands, offers = case["demands"], case["offers"]
    n = len(demands)
    useful = [[] for _ in demands]
    for i, (start, end, supply, fee, activation, region) in enumerate(offers):
        useful[start].append((i, end, supply, fee, activation, region))

    @lru_cache(None)
    def allocate(tick, active):
        if tick == n:
            return (0, 1, ())
        next_active = tuple(row for row in active if row[1] > tick) + tuple(useful[tick])
        best = None

        def distribute(i, remaining, regional, active_out, price, decision):
            nonlocal best
            if i == len(next_active):
                if remaining:
                    return
                suffix = allocate(tick + 1, tuple(active_out))
                if suffix is None:
                    return
                total = price + suffix[0]
                witness = (tuple(sorted(decision)),) + suffix[2]
                if best is None or total < best[0]:
                    best = (total, suffix[1], witness)
                elif total == best[0]:
                    best = (total, best[1] + suffix[1], min(best[2], witness))
                return
            index, end, supply, fee, activation, region = next_active[i]
            for use in range(min(remaining, supply, regional[region]) + 1):
                caps = list(regional)
                caps[region] -= use
                new = use > 0 and supply == offers[index][2]
                row = (index, end, supply - use, fee, activation, region)
                carry = [row] if end > tick + 1 and supply > use else []
                distribute(i + 1, remaining - use, caps, active_out + carry,
                           price + use * fee + activation * new, decision + ([index] * use))

        caps = case["region_caps"][tick] if variant else [demands[tick]] * 2
        distribute(0, demands[tick], caps, [], 0, [])
        return best

    best = allocate(0, ())
    return None if best is None else [best[0], best[1], [list(row) for row in best[2]]]


def _draw_reserves(rng, level):
    n = (3, 4, 5, 6)[level]
    demands = rng.choices(range(1, 4), k=n)
    offers = [[t, t + 1, demands[t], rng.randrange(1, 8), rng.randrange(-2, 7), t % 2]
              for t in range(n)]
    for _ in range(n + 2):
        t = rng.randrange(n)
        offers.append([t, min(n, t + rng.randrange(1, 4)), rng.randrange(1, 6), rng.randrange(-3, 7),
                       rng.randrange(-3, 7), rng.randrange(2)])
    caps = [[rng.randrange(1, 4), rng.randrange(1, 4)] for _ in range(n)]
    return {"demands": demands, "offers": offers, "region_caps": caps}


_FAMILIES = (
    Family("Temporal signed constraints",
           """An instance has n numbered stations. Each undirected links row is
[u,v,parity,start,end,zone]. Its constraint is color[u] XOR color[v] = parity.
A row is active on [start,end). Parallel links are separate constraints.
Each query is [day,source,target,failed_zone]. Rebuild the graph of eligible
links for that query. A component is contradictory if no assignment of binary
colors satisfies all its links. Report [relation, size, contradictions], where
size is the number of stations in source's component and contradictions is the
number of contradictory components in the whole graph. For relation, return
"disconnected" if target is in a different component, "contradiction" if both
are in the same contradictory component, or "same"/"different" according to
the parity forced by links in the shared consistent component. An isolated
station is consistent and has size 1. Return rows in query order.""",
           ("Use all active links. Ignore failed_zone.",
            "Use active links outside failed_zone. Multiple links can disappear together."),
           _temporal_signs, _draw_signs),
    Family("Ranked weighted parse forest",
           """Parenthesize the symbols array as a full binary tree. A leaf has
its input symbol and zero charge. For left and right tree symbols a and b,
combine[a][b] gives [new_symbol, fee]. Charge both subtrees, fee and
split[k], where k is the ORIGINAL index of the first leaf of the right
subtree. Keep any tree evaluating to target. A witness is the tree expressed
as decimal original indices at leaves and strings of the form (left,right) at
internal nodes, with no spaces. Among all trees attaining the minimum charge
return [charge, count, rotation, tree], counting each distinct
(rotation, tree) once. Choose the smallest rotation first, then the
lexicographically smallest ASCII tree string. Return null if no tree qualifies.""",
           ("Use only the original order, rotation 0.",
            "Use exactly the offsets listed in rotations. Each order reads from that offset to the end then wraps."),
           _parse_forest, _draw_forest),
    Family("Capacity-constrained transfer with refunds",
           """There are n stations numbered 0 to n-1. Every arcs entry is
[u,v,capacity,fee] with u < v, and parallel arcs are independent. Send
integer units from station 0 to n-1. Each transfer uses flow conservation
at intermediate stations, capacity on each arc, and costs fee per unit.
Fees may be negative. Each query [demand, changed_arc, limit] specifies
an independent copy of the network. A changed_arc of -1 leaves all arcs
intact. Otherwise apply the modification below to the arc at that
zero-based index. Send as many units as possible up to demand, then minimize
the total fee among solutions sending that many units. Return [units, fee]
for every query in order. Demand 0 returns [0,0].""",
           ("The changed arc is removed. Ignore limit.",
            "The changed arc's new capacity is min(original capacity, limit)."),
           _transport, _draw_transport),
    Family("Signed terrain coverage and topology",
           """Each rectangles row is [x1,y1,x2,y2,weight] with x1 < x2 and
y1 < y2. Each query [prefix,threshold] activates the first prefix rectangles.
At a location covered by at least one active rectangle, sum the weights of
all covering active rectangles and mark the location wet if the sum reaches
threshold. Thresholds are positive. Use the exact planar subdivision induced
by rectangle edges and treat regions as edge-adjacent only when they share
a boundary segment of positive length. Point contact does not connect two
regions. Area and boundary lengths use the actual coordinates. All queries
are independent. Return the requested triple per query in order.""",
           ("Return [wet area, total wet boundary length including holes, number of wet components].",
            "Return [wet area, number of bounded dry components, area of the largest wet component or 0]."),
           _terrain, _draw_terrain),
    Family("Timed routing with battery and phase",
           """Each directed roads entry [u,v,spend,travel,period,phase,tone]
has a zero-based ID equal to its array index. Periods divide 12. Start at
time 0 at start with a full battery of capacity and no previous tone. A
road is usable if its tone differs from the previous road's tone and there
are spend units left. Leave at the first time at or after the current time
congruent to phase modulo period. Driving takes travel additional ticks
and deducts spend. There is no optional waiting. Stop at goal. Find the
earliest arrival and count all routes attaining it. A route is an array of
[road_id, recharged_before_this_road] steps, with the second field 0 or 1.
Return [arrival_time, number_of_optimal_routes, lexicographically_first_route]
or null if unreachable. Lexicographic order compares arrays of integers.""",
           ("Recharging is disabled. Every recharge flag is 0.",
            "At most once, just before a road, refill a non-full battery at a station whose recharge entry is positive. Add that entry's ticks to current time before computing departure."),
           _routes, _draw_routes),
    Family("Precedence scheduling with directional setup",
           """Each jobs row, indexed from zero, is
[release, deadline, duration, value, kind, fuel_draw, prerequisite_indices].
Start at time 0 with fuel units. Choose an ordered subset of jobs, each
at most once, with all prerequisites before the job and sufficient fuel.
After a job of kind a, the next job of kind b starts at
max(previous_finish + setup[a][b], release). The first has no setup.
Finish is start+duration and must be at most deadline. Unchosen jobs have
no effect. The subset must include at least one job of kind required.
Maximize total gain as defined below, then minimize final finish time.
Return [gain, finish, number of tied orders, lexicographically first order]
or null if infeasible. All times and costs are integers.""",
           ("Each job's gain is its value.",
            "Each job's gain is its value minus the number of ticks from its release to its actual start."),
           _schedule, _draw_schedule),
    Family("Affine edit alignment with restricted swaps",
           """Align strings a and b from left to right with operations M
(equal characters, consume one each), X (different characters, consume one
each), D (consume from a), I (consume from b) and T (consume two from each
when they are distinct and in opposite order). A T may start the alignment
or follow M, X or T. costs is [open, extend, edit, swap, limit].
M has cost zero, X costs edit, T costs swap. The first D in a run of
consecutive D operations costs open and each following D costs extend.
Apply the same rule to I with its own runs. Different operations end a run.
Use all characters of both strings. Return [minimum_cost, count, first]
with the number of optimal operation strings and the lexicographically
first ASCII operation string achieving it. Return null if infeasible.""",
           ("Use at most limit swaps.", "Use exactly limit swaps."),
           _edit_alignment, _draw_edit),
    Family("Sequential draft under opposing objectives",
           """The turns string specifies the player A or B at each round.
Players independently start with the listed funds in A,B order. An item
[price,points,prerequisite] is purchasable if unowned, affordable before
refunds and prerequisite is -1 or already owned by the buyer. A player must
buy exactly one legal item whenever possible and otherwise passes (ID -1).
For each link [i,j,synergy], a purchase earns synergy when its other endpoint
already belongs to the buyer. Add the item's points and all such synergies
to the buyer's total and deduct its price with any refund below. Links are
undirected. At the end A maximizes the score difference A minus B and B
minimizes it. Both choose optimally at every future turn. Return [difference,
count, first], where count is the number of complete move sequences reachable
when both choose optimal moves at every node and first is the
lexicographically first such array of item IDs.""",
           ("There are no refunds.",
            "The buyer immediately recovers min(price,max(0,total synergy earned by this purchase)). This cannot fund the purchase's own eligibility."),
           _draft_game, _draw_game),
    Family("Constrained event orders and unranking",
           """Each events row is [earliest,latest,predecessors,balance_delta,hue].
Order all events. An event's zero-based slot must be in [earliest,latest]
and all its predecessors must precede it. adjacencies lists directed pairs
that may not be consecutive in the listed order. Start with opening balance,
apply each delta, and require every resulting balance in [0,capacity].
The final balance must equal final. Count all valid orders exactly. For
each 1-based rank in ranks return the order in lexicographic order of
event index arrays, or null if the rank exceeds the count. Return
[count, ranked_orders].""",
           ("Hue imposes no extra constraint.",
            "Consecutive events must also have different hues."),
           _linearize, _draw_linearize),
    Family("Expiring stock allocation with activation fees",
           """At each tick t, meet demands[t] exactly using whole units.
Each offers row [first,last,supply,fee,activation,region] describes stock
available at ticks first <= t < last. Supply is shared across all ticks,
fee is paid per unit allocated, and activation is paid once on first use
of that offer. Fees can be negative, but unused offers never incur a charge
or earn a rebate. One allocation is specified by the multiset of offer
indices used at each tick. Return [minimum_cost, count, witness], counting
all minimum-cost allocations exactly. A witness lists in tick order the
sorted offer indices used at each tick, repeating the index for multiple
units. Select the lexicographically first witness by comparing these nested
arrays. Return null if every allocation is infeasible.""",
           ("Region does not impose a cap.",
            "At each tick region_caps[t][region] limits total units from that region, shared by all offers."),
           _reserves, _draw_reserves),
)

_LIMITS = (
    "At most 40 stations, 160 links and 38 queries.",
    "At most 16 leaves, four possible symbols and five distinct listed rotations.",
    "At most 28 stations and 12 queries. Every arc capacity is at most 11, and every demand is at most 24.",
    "At most 34 rectangles and four queries. Coordinates and weights are integers.",
    "At most 23 stations and 91 roads. Battery capacity is at most eight, and travel times are positive.",
    "At most 12 jobs and three kinds. All durations are positive.",
    "Each string has at most 22 characters. The swap limit is at most four.",
    "At most 11 items and six turns. Each initial budget is at most ten.",
    "At most 15 events and four positive ranks.",
    "At most six ticks, 14 offers, two regions and three units of demand in any one tick.",
)

_NOEMA_CONTRACT = """Return complete Python 3.12 source defining solve(data: str) -> str.
The runner gives one JSON object with an instances array. Treat every instance
independently and return a JSON array with one result per instance in input
order. Use the standard library only. Indices start at 0 unless stated.
Use exact arithmetic. Instances can be larger than the public example."""


def _compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _trial(family, variant, rng, levels):
    payload = {"instances": [family.draw(rng, level) for level in levels]}
    expected = [family.solve(instance, variant) for instance in payload["instances"]]
    return {"input": _compact(payload), "expected": _compact(expected)}


def generate(seed):
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    result = []
    for group, family in enumerate(_FAMILIES):
        for variant in range(2):
            identifier = f"P{2*group+variant+1:02d}"
            rng = random.Random(f"NOEMA/v5.1/{identifier}/private/{seed}")
            public = _trial(family, variant, random.Random(f"NOEMA/v5.1/{identifier}/public"), (0,))
            # Mix behavior at ordinary scales with two simultaneous boundary
            # regimes in every hidden test, so format-only shortcuts cannot
            # collect credit on the command or on one easy fixture.
            hidden = [_trial(family, variant, rng, (i % 3, 1 + (i + 1) % 3, 3))
                      for i in range(10)]
            if any(len(row[key].encode()) >= 60000 for row in hidden for key in ("input", "expected")):
                raise ValueError(f"{identifier} fixture exceeds capacity")
            prompt = (f"{family.title}\n\n{_NOEMA_CONTRACT}\n\n{family.contract}\n\n"
                      f"Variant rule: {family.variants[variant]}\n{_LIMITS[group]}\n\n"
                      f"Public input: {public['input']}\nPublic output: {public['expected']}")
            result.append({
                "id": identifier, "title": family.title, "category": "programming",
                "difficulty": "expert", "version": "5.1", "seed": seed, "prompt": prompt,
                "max_tokens": 10_000, "timeout": 600,
                "metadata": {"task_type": "algorithmic", "family": family.solve.__name__[1:],
                             "variant": variant + 1, "hidden_test_count": len(hidden), "instances_per_test": 3,
                             "language": "python3.12", "interface": "solve(data:str)->str",
                             "public_examples": [{"input": public["input"], "output": public["expected"]}],
                             "needs_docker": True},
                "_tests": hidden, "_variant": variant, "_family_index": group, "_memory_mb": 192,
            })
    return result


def reference(case):
    solver = _FAMILIES[case["_family_index"]].solve
    return (inspect.getsource(solver) + "\n\nimport json\n\n"
            "def solve(data: str) -> str:\n"
            f"    return json.dumps([{solver.__name__}(instance, {case['_variant']}) "
            "for instance in json.loads(data)['instances']], separators=(',', ':'))\n")


def grade(case, response):
    return runtime.grade(case, response)
