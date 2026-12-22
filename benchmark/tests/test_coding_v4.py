"""Independent small-instance checks of the checked-in v4 programming references."""

from collections import Counter, deque
from functools import lru_cache
from itertools import combinations, product
import json
import random

import pytest

from benchmark import programming as p


def run(id_, value):
    return p._SOLVERS[id_](json.dumps(value, ensure_ascii=False))


def check(id_, value, expected):
    assert json.loads(run(id_, value)) == expected, (id_, value)


@pytest.mark.parametrize("seed", [0, 42, 100, 2027, 99173])
def test_exported_references_match_every_hidden_case(seed):
    for case in p.generate(seed):
        source = p.reference(case)
        assert source == p.reference(case)
        # Only checked-in, trusted reference source is executed on the host.
        namespace = {}
        exec(compile(source, case["id"], "exec"), namespace)
        rows = case["metadata"]["public_examples"] + case["_tests"]
        for row in rows:
            assert namespace["solve"](row["input"]) == row.get("output", row.get("expected"))
            assert len(row["input"].encode()) <= 65536
            assert len(row.get("output", row.get("expected")).encode()) <= 65536
        assert max(Counter(row["expected"] for row in case["_tests"]).values()) <= 5


def test_circular_edits_against_literal_list():
    rng = random.Random(401)
    for _ in range(60):
        n = rng.randint(1, 15)
        a = [rng.randint(-50, 50) for _ in range(n)]
        live, ops, expected = a[:], [], []
        for _ in range(60):
            kind = rng.choice(("rotate", "reverse", "set", "swap", "query"))
            i, j = rng.randrange(n), rng.randrange(n)
            if kind == "rotate":
                k = rng.randint(-2*n, 2*n)
                ops.append([kind, k])
                k %= n
                live = live[-k:] + live[:-k] if k else live
            elif kind == "reverse":
                ops.append([kind])
                live.reverse()
            elif kind == "set":
                x = rng.randint(-50, 50)
                ops.append([kind, i, x])
                live[i] = x
            elif kind == "swap":
                ops.append([kind, i, j])
                live[i], live[j] = live[j], live[i]
            else:
                size = rng.randint(1, n)
                ops.append([kind, i, size])
                terms = [(-1)**k * abs(live[(i+k) % n]) for k in range(size)]
                expected.append([sum(terms) % 97, sum((k+1)*x for k, x in enumerate(terms)) % 97])
        check("P01", {"numbers": a, "operations": ops}, expected)


def test_threshold_union_against_integer_coverage():
    rng = random.Random(402)
    for _ in range(35):
        initial = [sorted(rng.sample(range(-8, 9), 2)) for _ in range(5)]
        active, events, probes, expected = initial[:], [], [], []
        for step in range(12):
            qs = [[rng.randint(-10, 10), rng.randint(-10, 10), rng.randint(1, 5),
                   rng.randint(-1, 15)] for _ in range(3)]
            probes.append(qs)
            answers = []
            for lo, hi, k, rank in qs:
                points = [x for x in range(lo, hi+1)
                          if sum(a <= x <= b for a, b in active) >= k]
                answers.append([len(points), points[rank] if 0 <= rank < len(points) else None])
            expected.append(answers)
            if step == 11:
                break
            if active and rng.random() < .5:
                pair = active.pop(rng.randrange(len(active)))
                events.append(["remove", *reversed(pair)])
            else:
                pair = sorted(rng.sample(range(-8, 9), 2))
                active.append(pair)
                events.append(["add", *pair])
        check("P02", {"segments": initial, "events": events, "probes": probes}, expected)
    check("P02", {"segments": [[-10**30, 10**30]], "events": [],
                  "probes": [[[-10**40, 10**40, 1, 10**30]]]}, [[[2*10**30+1, 0]]])


def test_frequency_podium_against_literal_slices():
    rng = random.Random(403)
    for _ in range(50):
        initial = rng.choices(["a", "b", "é", "e\u0301", "🙂", ""], k=rng.randrange(1, 15))
        live, operations, answers = initial[:], [], []
        for _ in range(40):
            l = rng.randrange(len(live)+1)
            r = rng.randrange(l, len(live)+1)
            kind = rng.choice(("set", "reverse", "rotate", "top", "top"))
            if kind == "set":
                i, value = rng.randrange(len(live)), rng.choice(("a", "b", "🙂", ""))
                operations.append([kind, i, value])
                live[i] = value
            elif kind == "reverse":
                operations.append([kind, l, r])
                live[l:r] = reversed(live[l:r])
            elif kind == "rotate":
                k = rng.randrange(-20, 21)
                operations.append([kind, l, r, k])
                old = live[l:r]
                for i, value in enumerate(old):
                    live[l+(i+k) % len(old)] = value
            else:
                k, minimum, side = rng.randrange(-2, 8), rng.randrange(1, 5), rng.choice(("first", "last"))
                operations.append([kind, l, r, k, minimum, side])
                part = live[l:r]
                records = []
                for value in set(part):
                    indices = [i for i, x in enumerate(part) if x == value]
                    if len(indices) >= minimum:
                        records.append([value, len(indices), indices[0], indices[-1]])
                records.sort(key=lambda x: (-x[1], x[2] if side == "first" else -x[3]))
                answers.append(records[:max(0, k)])
        check("P03", {"tokens": initial, "operations": operations}, answers)


@pytest.mark.parametrize(("grid", "start", "target", "capacity", "mask", "switch", "charge", "cost", "ways"), [
    (["..", ".."], [0, 0], [1, 1], 0, 0, -1, 0, 2, 2),
    ([".aA."], [0, 0], [0, 3], 0, 1, -1, 0, 3, 1),
    ([".A."], [0, 0], [0, 2], 0, 0, -1, 0, -1, 0),
    ([".!X."], [0, 0], [0, 3], 0, 0, 1, 0, 3, 1),
    (["!.X"], [0, 0], [0, 2], 0, 0, 1, 0, 2, 1),
    ([".~+~."], [0, 0], [0, 4], 1, 0, -1, 0, 4, 1),
    ([".~."], [0, 0], [0, 2], 0, 0, -1, 0, -1, 0),
    ([".E."], [0, 0], [0, 2], 0, 0, -1, 0, -1, 0),
    ([".OE."], [0, 0], [0, 3], 0, 0, -1, 0, 3, 1),
    ([".0.0."], [0, 0], [0, 4], 0, 0, -1, 0, 2, 1),
    (["~."], [0, 0], [0, 1], 0, 0, -1, 0, 1, 1),
    (["#"], [0, 0], [0, 0], 0, 0, -1, 0, -1, 0),
])
def test_route_gate_and_portal_fixtures(grid, start, target, capacity, mask, switch, charge, cost, ways):
    check("P04", {"grid": grid, "start": start, "target": target, "capacity": capacity,
                  "required_mask": mask, "end_switch": switch, "min_charge": charge},
          {"cost": cost, "ways": ways})


def test_affine_alignment_against_exhaustive_steps():
    rng = random.Random(405)
    for _ in range(70):
        a = "".join(rng.choices("ab🙂", k=rng.randrange(5)))
        b = "".join(rng.choices("ab🙂", k=rng.randrange(5)))
        costs = [rng.randint(1, 5) for _ in range(6)]
        io, ie, do, de, sub, swap = costs
        cap = rng.randrange(3)
        def all_costs(i, j, last, used):
            if i == len(a) and j == len(b):
                return [0]
            out = []
            if i < len(a):
                out += [x + (de if last == "D" else do) for x in all_costs(i+1, j, "D", used)]
            if j < len(b):
                out += [x + (ie if last == "I" else io) for x in all_costs(i, j+1, "I", used)]
            if i < len(a) and j < len(b):
                out += [x + (0 if a[i] == b[j] else sub) for x in all_costs(i+1, j+1, "M", used)]
            if used < cap and i+1 < len(a) and j+1 < len(b) and a[i] != a[i+1] and a[i:i+2] == b[j:j+2][::-1]:
                out += [x+swap for x in all_costs(i+2, j+2, "M", used+1)]
            return out
        scores = all_costs(0, 0, "M", 0)
        check("P05", {"a": a, "b": b, "costs": costs, "max_swaps": cap},
              [min(scores), scores.count(min(scores))])


@lru_cache(None)
def bracket_language(n):
    if not n:
        return ("",)
    return tuple(a + middle + b + tail for a, b in ("()", "[]", "{}")
                 for split in range(0, n, 2) for middle in bracket_language(split)
                 for tail in bracket_language(n-2-split))


def test_bracket_windows_against_generated_balanced_languages():
    rng = random.Random(406)
    alphabet = "()[]{}"
    for _ in range(50):
        s = "".join(rng.choices(alphabet + "??#", k=rng.randrange(1, 9)))
        locked = [i for i, x in enumerate(s) if x in alphabet and rng.random() < .25]
        budget, candidates = rng.randrange(6), []
        for l in range(len(s)):
            for r in range(l+2, len(s)+1, 2):
                costs = []
                for repaired in bracket_language(r-l):
                    cost = 0
                    for j, new in enumerate(repaired, l):
                        old = s[j]
                        if old == "?" or old == new:
                            continue
                        if old not in alphabet or j in locked:
                            break
                        x, y = alphabet.index(old), alphabet.index(new)
                        cost += int(x//2 != y//2) + 2*int(x%2 != y%2)
                    else:
                        costs.append(cost)
                if costs and min(costs) <= budget:
                    candidates.append((r-l, l, min(costs), costs.count(min(costs))))
        length = max((x[0] for x in candidates), default=0)
        check("P06", {"text": s, "locked": locked, "budget": budget},
              {"length": length, "windows": [[l, c, w] for n, l, c, w in candidates if n == length]})


def test_time_windows_against_permutation_enumeration():
    rng = random.Random(407)
    for _ in range(50):
        n = rng.randrange(0, 8)
        names = [str(x) for x in range(n)]
        edges = [[a, b] for a in names for b in names if rng.random() < .09]
        windows = {x: sorted([rng.randrange(n), rng.randrange(n)]) for x in names}
        orders, valid = [], []
        for order in __import__("itertools").permutations(names):
            pos = {v: i for i, v in enumerate(order)}
            if any(pos[a] >= pos[b] for a, b in edges):
                continue
            orders.append(order)
            if all(windows[x][0] <= pos[x] <= windows[x][1] for x in names):
                valid.append(order)
        result = ("CYCLE" if not orders else "IMPOSSIBLE" if not valid else
                  {"order": list(min(valid)), "count": len(valid),
                   "choices": [sorted({order[i] for order in valid}) for i in range(n)]})
        actual = run("P07", {"vertices": names, "edges": edges, "windows": windows})
        assert (json.loads(actual) if actual.startswith("{") else actual) == result


def test_mirror_repeat_tree_cost_and_multiplicity():
    @lru_cache(None)
    def all_costs(s, depth):
        result = Counter({len(s): 1})
        for i in range(1, len(s)):
            for a, x in all_costs(s[:i], depth).items():
                for b, y in all_costs(s[i:], depth).items():
                    result[a+b] += x*y
        if depth:
            for size in range(1, len(s)):
                if len(s) % size == 0 and s[:size] * (len(s)//size) == s:
                    for cost, count in all_costs(s[:size], depth-1).items():
                        result[cost + len(str(len(s)//size)) + 2] += count
            if len(s) % 2 == 0 and s[:len(s)//2] == s[len(s)//2:][::-1]:
                for cost, count in all_costs(s[:len(s)//2], depth-1).items():
                    result[cost+3] += count
        return result
    for s in ("a", "aaaa", "ababab", "abccba", "🙂a🙂a", "abc", "aaabaaab"):
        for depth in range(3):
            counts = all_costs(s, depth)
            check("P08", {"text": s, "depth": depth},
                  {"length": min(counts), "ways": counts[min(counts)] % 1000000007})


def test_signed_radix_profiles_against_digit_products():
    rng = random.Random(409)
    for _ in range(70):
        bases = [-rng.randint(2, 5) for _ in range(rng.randint(1, 3))]
        allowed = [sorted(rng.sample(range(1-abs(b), abs(b)), rng.randint(1, min(4, 2*abs(b)-1))))
                   for b in bases]
        n = rng.randint(-35, 35)
        reps = []
        for size in range(1, 5):
            found = []
            for digits in product(*(allowed[i % len(bases)] for i in range(size))):
                if digits[-1] == 0 and size > 1:
                    continue
                value, factor = 0, 1
                for i, d in enumerate(digits):
                    value += d*factor
                    factor *= bases[i % len(bases)]
                if value == n:
                    found.append(digits[::-1])
            if found:
                reps = [list(min(found)), len(found)]
                break
        check("P09", {"number": n, "max_digits": 4,
                      "profiles": [{"bases": bases, "allowed": allowed}]}, [reps or [None, 0]])


def test_exclusive_coins_against_count_vectors():
    rng = random.Random(410)
    for _ in range(70):
        coins = [[rng.randint(1, 7), rng.randint(0, 3), rng.randint(-4, 5),
                  rng.randint(-5, 5), rng.randrange(3)] for _ in range(rng.randint(1, 5))]
        amount, active = rng.randrange(22), rng.randrange(4)
        scores = []
        for counts in product(*(range(c[1]+1) for c in coins)):
            chosen = [i for i, k in enumerate(counts) if k]
            if (len(chosen) != active or len({coins[i][4] for i in chosen}) != active
                    or sum(k*c[0] for k, c in zip(counts, coins)) != amount):
                continue
            scores.append((sum(counts[i]*coins[i][2]+coins[i][3] for i in chosen), sum(counts)))
        best = min(scores) if scores else (None, None)
        check("P10", {"coins": coins, "amount": amount, "active": active},
              {"fee": best[0], "coins": best[1], "ways": scores.count(best)})


def test_matrix_transactions_against_coordinate_mapping():
    rng = random.Random(411)
    for _ in range(35):
        matrix = [[rng.randrange(-3, 4) for _ in range(5)] for _ in range(3)]
        live, saved, actions, answers = [row[:] for row in matrix], [], [], []
        for _ in range(65):
            h, w = len(live), len(live[0])
            kind = rng.choice(("cw", "ccw", "slide", "turn", "set", "add", "sum", "min",
                               "begin", "commit", "rollback") if saved else
                              ("cw", "ccw", "slide", "turn", "set", "add", "sum", "min", "begin"))
            if kind in ("cw", "ccw"):
                actions.append([kind])
                rotated = [[0] * h for _ in range(w)]
                for r in range(h):
                    for c in range(w):
                        rr, cc = (c, h-1-r) if kind == "cw" else (w-1-c, r)
                        rotated[rr][cc] = live[r][c]
                live = rotated
            elif kind == "begin":
                actions.append([kind])
                saved.append([row[:] for row in live])
            elif kind in ("commit", "rollback"):
                actions.append([kind])
                snapshot = saved.pop()
                if kind == "rollback":
                    live = snapshot
            elif kind == "slide":
                r, k = rng.randrange(h), rng.randrange(-12, 13)
                actions.append([kind, r, k])
                row = [0] * w
                for c in range(w):
                    row[(c+k) % w] = live[r][c]
                live[r] = row
            elif kind == "turn":
                size = rng.randint(1, min(h, w))
                r, c = rng.randrange(h-size+1), rng.randrange(w-size+1)
                actions.append([kind, r, c, size])
                old = [row[:] for row in live]
                for i in range(size):
                    for j in range(size):
                        live[r+j][c+size-1-i] = old[r+i][c+j]
            elif kind == "set":
                r, c, x = rng.randrange(h), rng.randrange(w), rng.randrange(-5, 6)
                actions.append([kind, r, c, x])
                live[r][c] = x
            else:
                r0, r1 = sorted(rng.choices(range(h), k=2))
                c0, c1 = sorted(rng.choices(range(w), k=2))
                actions.append([kind, r0, c0, r1, c1])
                cells = [(live[r][c], r, c) for r in range(r0, r1+1) for c in range(c0, c1+1)]
                if kind == "add":
                    x = rng.randrange(-4, 5)
                    actions[-1].append(x)
                    for _, r, c in cells:
                        live[r][c] += x
                elif kind == "sum":
                    answers.append(sum(x for x, _, _ in cells))
                else:
                    value, r, c = min(cells)
                    answers.append([value, sum(x == value for x, _, _ in cells), [r, c]])
        check("P11", {"matrix": matrix, "actions": actions}, {"matrix": live, "answers": answers})


def test_range_statistics_against_sorted_slices():
    from fractions import Fraction

    rng = random.Random(412)
    for _ in range(50):
        initial = [rng.randrange(-10, 11) for _ in range(rng.randint(1, 18))]
        live, operations, answers = initial[:], [], []
        for _ in range(45):
            l = rng.randrange(len(live))
            r = rng.randrange(l+1, len(live)+1)
            kind = rng.choice(("set", "add", "query", "query"))
            if kind == "set":
                x = rng.randrange(-20, 21)
                operations.append([kind, l, x])
                live[l] = x
            elif kind == "add":
                x = rng.randrange(-10, 11)
                operations.append([kind, l, r, x])
                live[l:r] = [v+x for v in live[l:r]]
            else:
                k = rng.randrange(1, r-l+1)
                operations.append([kind, l, r, k])
                a = sorted(live[l:r])
                pivot = a[k-1]
                median = Fraction(a[(len(a)-1)//2] + a[len(a)//2], 2)
                answers.append([a[0], a[-1], pivot, str(median), sum(a[:k]), sum(abs(x-pivot) for x in a)])
        check("P12", {"numbers": initial, "operations": operations}, answers)


def test_link_resolution_against_recursive_path_walk():
    links = {"/a": "b/c", "/b/c": "../a", "/b/z": "/a/../end", "/end": "./ok",
             "/d": "/b/z", "/b/x": "../end", "/self": "self", "/b/empty": ""}

    def resolve(q):
        trace = []

        def walk(base, components):
            if not components:
                return "OK", "/" + "/".join(base)
            head, *rest = components
            if head == ".":
                return walk(base, rest)
            if head == "..":
                return walk(base[:-1], rest)
            path = "/" + "/".join((*base, head))
            if path in links and (rest or not q["nofollow"]):
                if len(trace) == q["limit"]:
                    return "LOOP", None
                trace.append(path)
                target = links[path]
                base = () if target.startswith("/") else base
                return walk(base, [x for x in target.split("/") if x] + rest)
            return walk((*base, head), rest)

        path = q["path"]
        base = () if path.startswith("/") else tuple(x for x in q["cwd"].split("/") if x)
        status, path = walk(base, [x for x in path.split("/") if x])
        return [status, path, trace]

    rng = random.Random(413)
    queries = [{"cwd": rng.choice(("/", "/b", "/a/sub")),
                "path": rng.choice(("/a", "/a/..", "/b/z/.", "/d", "/self", "/b/empty",
                                    "../b/x", "./a/../z", "//b//z//", "", "../../..")),
                "nofollow": bool(rng.getrandbits(1)), "limit": rng.randrange(9)} for _ in range(150)]
    check("P13", {"links": links, "queries": queries}, [resolve(q) for q in queries])


def test_packet_recovery_against_all_binary_solutions():
    rng = random.Random(414)
    for _ in range(90):
        n, start = rng.randint(1, 7), rng.randint(-5, 5)
        original = [rng.randrange(2) for _ in range(n)]

        def encoded(x):
            return {"payload": f"{x:02x}", "crc": x}

        fragments, parity, known, corrupt = [], [], {}, set()
        for i in range(n):
            if rng.random() < .55:
                fragments.append({"seq": start+i, **encoded(original[i])})
                known[i] = original[i]
                # A later valid duplicate must not replace the first.
                if rng.random() < .25:
                    fragments.append({"seq": start+i, **encoded(1-original[i])})
            if rng.random() < .3:
                fragments.append({"seq": start+i, "payload": "zz", "crc": 0})
                corrupt.add(start+i)
        fragments.append({"seq": start-1, "payload": "zz", "crc": 0})
        equations = []
        for _ in range(rng.randrange(12)):
            terms = [rng.randrange(n) for _ in range(rng.randrange(1, 6))]
            value = 0
            for i in terms:
                value ^= original[i]
            row = {"terms": [start+i for i in terms], **encoded(value)}
            mode = rng.randrange(8)
            if mode == 0:
                row["crc"] ^= 1
            elif mode == 1:
                row["terms"].append(start+n)
            else:
                equations.append((terms, value))
            parity.append(row)

        solutions = []
        for candidate in product(range(2), repeat=n):
            if any(candidate[i] != value for i, value in known.items()):
                continue
            for terms, value in equations:
                xor = 0
                for i in terms:
                    xor ^= candidate[i]
                if xor != value:
                    break
            else:
                solutions.append(candidate)
        fixed = {i: solutions[0][i] for i in range(n) if len({s[i] for s in solutions}) == 1}
        missing = [start+i for i in range(n) if i not in fixed]
        expected = {"message": None if missing else "".join(f"{fixed[i]:02X}" for i in range(n)),
                    "missing": missing, "corrupt": sorted(corrupt),
                    "recovered": [start+i for i in sorted(fixed) if i not in known]}
        check("P14", {"start": start, "count": n, "width": 1,
                      "fragments": fragments, "parity": parity}, expected)

    # No single equation has one unknown. Together the three determine all three.
    check("P14", {"start": 0, "count": 3, "width": 1, "fragments": [], "parity": [
        {"terms": [0, 1], "payload": "01", "crc": 1},
        {"terms": [1, 2], "payload": "01", "crc": 1},
        {"terms": [0, 1, 2], "payload": "01", "crc": 1}]},
          {"message": "000100", "missing": [], "corrupt": [], "recovered": [0, 1, 2]})


def test_schedules_against_all_job_subsets():
    rng = random.Random(415)
    groups = list("abcd")
    for _ in range(100):
        jobs = []
        for _ in range(rng.randrange(10)):
            start = rng.randrange(12)
            jobs.append({"start": start, "end": start+rng.randrange(1, 5),
                         "value": rng.randrange(-5, 8), "group": rng.choice(groups)})
        cooldown = rng.randrange(3)
        delays = [[a, b, rng.randrange(1, 4)] for a in groups for b in groups if rng.random() < .2]
        delay = {(a, b): d for a, b, d in delays}
        requires = {g: [h for h in groups if h != g and rng.random() < .15] for g in groups}
        incompatible = [pair for pair in combinations(groups, 2) if rng.random() < .2]
        required, count = rng.sample(groups, rng.randrange(3)), rng.randrange(5)
        scores = []
        for subset in combinations(range(len(jobs)), count):
            order = sorted((jobs[i] for i in subset), key=lambda j: (j["start"], j["end"]))
            seen = set()
            for i, job in enumerate(order):
                g = job["group"]
                if g in seen or not set(requires[g]) <= seen:
                    break
                if any(g in pair and any(h in seen for h in pair if h != g) for pair in incompatible):
                    break
                if i:
                    prev = order[i-1]
                    if job["start"] < prev["end"] + cooldown + delay.get((prev["group"], g), 0):
                        break
                seen.add(g)
            else:
                if set(required) <= seen:
                    scores.append(sum(j["value"] for j in order))
        best = max(scores, default=None)
        check("P15", {"jobs": jobs, "cooldown": cooldown, "delays": delays, "requires": requires,
                      "incompatible": incompatible, "required": required, "exact_count": count},
              {"max": best, "ways": scores.count(best)})


def test_crc_repairs_against_direct_bit_flips():
    from binascii import crc_hqx

    rng = random.Random(416)
    for _ in range(65):
        raw = bytes(rng.randrange(256) for _ in range(rng.randint(1, 3)))
        bits = range(8*len(raw))
        protected = set(rng.sample(bits, rng.randrange(len(bits)//2+1)))
        penalties = [rng.randint(1, 4) for _ in bits]
        limit = rng.randrange(4)

        def flipped(indices):
            out = bytearray(raw)
            for i in indices:
                out[i//8] ^= 128 >> (i % 8)
            return out

        init = rng.randrange(65536)
        eligible = sorted(set(bits) - protected)
        if rng.random() < .8:
            target = crc_hqx(flipped(rng.sample(eligible, rng.randrange(min(limit, len(eligible))+1))), init)
        else:
            target = rng.randrange(65536)
        candidates = []
        for size in range(limit+1):
            for indices in combinations(eligible, size):
                out = flipped(indices)
                if crc_hqx(out, init) == target:
                    candidates.append((sum(penalties[i] for i in indices), size, indices, out.hex().upper()))
        best = min(candidates) if candidates else None
        expected = ({"bits": list(best[2]), "hex": best[3], "cost": best[0]} if best else
                    {"bits": None, "hex": None, "cost": None})
        check("P16", {"hex": raw.hex(), "init": init, "target": target, "protected": sorted(protected),
                      "penalties": penalties, "limit": limit}, expected)


def test_dynamic_tree_against_explicit_rerooting():
    rng = random.Random(417)
    for _ in range(45):
        n = rng.randint(1, 13)
        parent = [-1] + [rng.randrange(i) for i in range(1, n)]
        initial = [0] + [rng.randrange(-9, 10) for _ in range(1, n)]
        weights = initial[:]
        graph = [[] for _ in parent]
        for i in range(1, n):
            graph[i].append(parent[i])
            graph[parent[i]].append(i)
        operations, answers = [], []
        for _ in range(40):
            if n > 1 and rng.random() < .3:
                v, w = rng.randrange(1, n), rng.randrange(-9, 10)
                operations.append(["set", v, w])
                weights[v] = w
                continue
            root, u, v, x = [rng.randrange(n) for _ in range(4)]
            k = rng.randrange(-1, n+1)
            operations.append(["query", root, u, v, k, x])
            rooted = {root: -1}
            queue = deque([root])
            while queue:
                a = queue.popleft()
                for b in graph[a]:
                    if b not in rooted:
                        rooted[b] = a
                        queue.append(b)

            def ancestors(a):
                out = []
                while a != -1:
                    out.append(a)
                    a = rooted[a]
                return out

            au, av = ancestors(u), ancestors(v)
            lca = next(a for a in au if a in av)
            path = au[:au.index(lca)] + [lca] + av[:av.index(lca)][::-1]
            distance = sum(weights[a if parent[a] == b else b] for a, b in zip(path, path[1:]))
            subtree = {a for a in range(n) if x in ancestors(a)}
            inside = sum(weights[a] for a in range(1, n) if a in subtree and parent[a] in subtree)
            answers.append([lca, distance, path[k] if 0 <= k < len(path) else -1, inside])
        check("P17", {"parent": parent, "weights": initial, "operations": operations}, answers)


def test_palindrome_partitions_against_all_cut_sets():
    rng = random.Random(418)
    for _ in range(100):
        n = rng.randrange(9)
        text = "".join(rng.choices("ab🙂", k=n))
        fees = [rng.randrange(-5, 6) for _ in range(n)]
        cut_fees = [rng.randrange(-5, 6) for _ in range(max(0, n-1))]
        positions = list(range(1, n))
        required = {i for i in positions if rng.random() < .18}
        forbidden = {i for i in positions if rng.random() < .18}
        lo = rng.randrange(n+1)
        hi = rng.randrange(lo, n+1)
        candidates = []
        for size in range(len(positions)+1):
            for cuts in combinations(positions, size):
                if not required <= set(cuts) or forbidden & set(cuts):
                    continue
                bounds = (0, *cuts, n)
                pieces = [] if not n else [text[a:b] for a, b in zip(bounds, bounds[1:])]
                if not lo <= len(pieces) <= hi or any(s != s[::-1] for s in pieces):
                    continue
                cost = sum(fees[len(s)-1] for s in pieces) + sum(cut_fees[i-1] for i in cuts)
                candidates.append((cost, len(pieces), cuts))
        if candidates:
            best = min(candidates)
            expected = {"cost": best[0], "pieces": best[1],
                        "ways": sum(c[:2] == best[:2] for c in candidates), "cuts": list(best[2])}
        else:
            expected = {"cost": None, "pieces": None, "ways": 0, "cuts": []}
        check("P18", {"text": text, "fees": fees, "cut_fees": cut_fees, "min_parts": lo,
                      "max_parts": hi, "required": sorted(required), "forbidden": sorted(forbidden)}, expected)


def test_shell_expansion_rules():
    cases = [
        ("a' b'\"c d\" e\\ f '' \"\"", {}, ["a bc d", "e f", "", ""], {}),
        ("${A:=one} ${A} ${B:-${C:=two}} ${C} ${A:+${D:=yes}} ${D}",
         {"A": ""}, ["one", "one", "two", "two", "yes", "yes"],
         {"A": "one", "C": "two", "D": "yes"}),
        ("${X:-${Y:=bad}} ${Z:+${Q:=bad}}", {"X": "kept"}, ["kept", ""], {"X": "kept"}),
        ("${A:-a 'quoted' \"two words\" \\} end}", {}, ["a 'quoted' \"two words\" } end"], {}),
        ("'${X}' \\${X} \\\"x\\\"", {"X": "value"}, ["${X}", "${X}", '"x"'], {"X": "value"}),
        ("${X:+${Y:=bad}} ${Z:=} ${Z:+oops}", {"X": ""}, ["", "", ""], {"X": "", "Z": ""}),
    ]
    for line, variables, tokens, final in cases:
        check("P19", {"line": line, "vars": variables}, {"tokens": tokens, "vars": final})
    for line in ("${X:-${bad-name}}", "${X:+${}}", "${", "'open", '"open', "trailing\\",
                 "${A:bad}", "${é}"):
        assert run("P19", {"line": line, "vars": {"X": "set"}}) == "ERROR"
    nested = "x"
    for _ in range(17):
        nested = "${A:-" + nested + "}"
    check("P19", {"line": nested, "vars": {}}, {"tokens": ["x"], "vars": {}})
    assert run("P19", {"line": "${A:-" + nested + "}", "vars": {}}) == "ERROR"


@pytest.mark.parametrize(("expression", "expected"), [
    ("-2^2", "-4"), ("(-2)^2", "4"), ("2^-2", "1/4"), ("2^3^2", "512"),
    ("3!!", "720"), ("-2!^2", "-4"), ("1/2 + 1/3", "5/6"),
    ("abs(-3/2) + floor(-3/2) + ceil(3/2)", "3/2"),
    ("gcd(-6,4) + lcm(-4,6)", "14"), ("min(3/2, max(1, 7/4))", "3/2"),
    ("17 % 5", "2"), ("1 < 2 && 2 <= 2 || 0", "1"),
    ("0 ? missing : 1 ? 7 : 1/0", "7"), ("1 ? 0 ? 1/0 : 4 : missing", "4"),
    ("0 && (1/0)", "0"), ("1 || missing", "1"), ("x / y", "-3/4"),
    ("1/0", "DIV0"), ("0^-1", "DIV0"), ("1 % 0", "DIV0"),
    ("13!", "ERROR"), ("2^13", "ERROR"), ("2^(1/2)", "ERROR"), ("(1/2)%2", "ERROR"),
    ("missing", "ERROR"), ("1 < 2 < 3", "ERROR"), ("0 ? (1+) : 2", "ERROR"),
    ("1 || unknown(2)", "ERROR"), ("1 ? 2 : abs(1,2)", "ERROR"), ("2 +", "ERROR"),
])
def test_lazy_rational_expressions(expression, expected):
    assert run("P20", {"expression": expression, "vars": {"x": [-3, 2], "y": [2, 1]}}) == expected


def test_rational_arithmetic_against_fraction():
    from fractions import Fraction

    rng = random.Random(420)

    def expression(depth):
        if not depth:
            x = rng.randrange(1, 10)
            return str(x), Fraction(x)
        a, x = expression(depth-1)
        b, y = expression(depth-1)
        op = rng.choice(("+", "-", "*", "/") if y else ("+", "-", "*"))
        value = {"+": lambda: x+y, "-": lambda: x-y,
                 "*": lambda: x*y, "/": lambda: x/y}[op]()
        return f"({a}{op}{b})", value

    for _ in range(80):
        text, value = expression(3)
        assert run("P20", {"expression": text, "vars": {}}) == str(value)
