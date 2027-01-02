"""Five scalable executable families with exact counts and witnesses."""

from dataclasses import dataclass
import inspect

from benchmark import programming as standard
from benchmark.v55.common import compact, seeded
from benchmark.v55.decisions import RULES as CHAIN_RULES, draw_chain, solve_chain


def _chain(data):
    return [solve_chain(data, query) for query in data["queries"]]


def _draw_chain(rng, level, variant):
    radix = 2 if variant < 2 else 3
    length = (13, 30, 48, 65)[level] if radix == 2 else (12, 27, 38, 51)[level]
    width = 4 + variant % 2 if radix == 2 else 3 + variant % 2
    data, planted = draw_chain(rng, length, radix, width)
    center = planted.count(data["mark"])
    pins = sorted(rng.sample(range(length), 3))
    data["queries"] = [
        {"pins": [], "waive": [], "marked": [max(0, center - 2), center + 3], "ranks": [1, 2, 13, 10**18]},
        {
            "pins": [[i, planted[i]] for i in pins],
            "waive": sorted(rng.sample(range(len(data["rules"])), 3)),
            "marked": [max(0, center - 4), center + 1],
            "ranks": [1, 3, 10**13],
        },
    ]
    return data


def _tree(data):
    n = len(data["cost"])
    children = [[] for _ in range(n)]
    for child, (parent, toll) in enumerate(data["edges"], 1):
        children[parent].append((child, toll))

    def optimize(query):
        goal = query["count"]
        fixed = dict(query["pins"])
        weights = [1 << (n - 1 - node) for node in range(n)]

        def visit(node):
            descendants = [(toll, visit(child)) for child, toll in children[node]]
            results = [{}, {}]
            for label in (0, 1):
                if node in fixed and fixed[node] != label:
                    continue
                state = {(label, 0): (data["cost"][node][label], 1, label * weights[node])}
                for toll, table in descendants:
                    joined = {}
                    for (have, immediate), (price, ways, witness) in state.items():
                        for bit in (0, 1):
                            contribution = immediate + bit
                            if contribution > data["limits"][node][label]:
                                continue
                            for used, (fee, count, suffix) in table[bit].items():
                                if used + have > goal:
                                    continue
                                key = used + have, contribution
                                score = price + fee + toll[2 * label + bit]
                                subset = witness | suffix
                                old = joined.get(key)
                                if old is None or score < old[0]:
                                    joined[key] = (score, ways * count, subset)
                                elif score == old[0]:
                                    joined[key] = (score, old[1] + ways * count, min(old[2], subset))
                    state = joined
                for (used, immediate), (price, ways, witness) in state.items():
                    total = price + immediate * data["child_fee"][node][label]
                    old = results[label].get(used)
                    if old is None or total < old[0]:
                        results[label][used] = total, ways, witness
                    elif total == old[0]:
                        results[label][used] = total, old[1] + ways, min(old[2], witness)
            return results

        rows = [table[goal] for table in visit(0) if goal in table]
        if not rows:
            return None
        fee = min(row[0] for row in rows)
        ways = sum(row[1] for row in rows if row[0] == fee)
        witness = min(row[2] for row in rows if row[0] == fee)
        return [fee, ways, f"{witness:0{n}b}"]

    return [optimize(query) for query in data["queries"]]


def _draw_tree(rng, level, variant):
    n = (12, 31, 51, 72)[level] + (2 * variant if level else 0)
    target = rng.choices((0, 1), k=n)
    used = [0] * n
    edges = []
    for child in range(1, n):
        options = [i for i in range(child) if used[i] < 4]
        parent = rng.choice(options)
        used[parent] += 1
        edges.append([parent, rng.choices(range(-5, 9), k=4)])
    own = [0] * n
    for child, (parent, _) in enumerate(edges, 1):
        own[parent] += target[child]
    return {
        "cost": [rng.choices(range(-4, 8), k=2) for _ in target],
        "limits": [[own[i] + int(label != target[i]) for label in (0, 1)] for i in range(n)],
        "edges": edges,
        "child_fee": [rng.choices(range(-2, 3), k=2) for _ in target],
        "queries": [
            {"count": sum(target), "pins": []},
            {"count": sum(target) + variant % 2, "pins": [[i, target[i]] for i in rng.sample(range(n), 4)]},
        ],
    }


_TREE_RULES = """Label every node 0 or 1. Node 0 is the root. edges[i-1]
for child i is [parent,[t00,t01,t10,t11]]. Its fee is t(parent label,child label).
Add cost[node][label]. If a node has b children labelled 1, enforce
b <= limits[node][label] and add b * child_fee[node][label].
For each independent query force its listed pins and require exactly count
ones in the whole tree. Return [least_fee,number_of_optimal_labelings,
lexicographically_first_label_string_in_node_index_order] or null.
All fees may be signed. Nodes are in increasing order and parents precede children."""


def _paths(data):
    from functools import lru_cache

    matrix, charges = data["board"], data["toll"]
    height, width = len(matrix), len(matrix[0])
    last = height + width - 2
    entry = data["entry"]
    results = []
    for gap_limit, rebates in data["queries"]:

        @lru_cache(maxsize=None)
        def best(tick, a, b, used):
            if tick == last:
                return (0, 1, ()) if used == rebates else None
            options = []
            for down_a in (0, 1):
                for down_b in (0, 1):
                    aa, bb = a + down_a, b + down_b
                    next_tick = tick + 1
                    ya, yb = next_tick - aa, next_tick - bb
                    if not (0 <= aa < height and 0 <= bb < height and 0 <= ya < width and 0 <= yb < width):
                        continue
                    if next_tick != last and (aa >= bb or bb - aa > gap_limit):
                        continue
                    first, second = matrix[aa][ya], matrix[bb][yb]
                    if first is None or second is None:
                        continue
                    moves = [(0, 0)]
                    if used < rebates and next_tick != last:
                        if entry[aa][ya]:
                            moves.append((1, first))
                        if entry[bb][yb]:
                            moves.append((2, second))
                    for rebate, rebate_value in moves:
                        future = best(next_tick, aa, bb, used + int(rebate != 0))
                        if future is None:
                            continue
                        action = down_a, down_b, rebate
                        step_fee = first + second - rebate_value + charges[next_tick % len(charges)][bb - aa]
                        options.append((future[0] + step_fee, future[1], (action,) + future[2]))
            if not options:
                return None
            optimum = min(row[0] for row in options)
            return (
                optimum,
                sum(row[1] for row in options if row[0] == optimum),
                min(row[2] for row in options if row[0] == optimum),
            )

        results.append(best(0, 0, 0, 0))
        best.cache_clear()
    return results


def _draw_paths(rng, level, variant):
    height = (5, 12, 20, 28)[level]
    width = height + variant
    # Keep both boundary routes available as a planted feasible pair for the wide-gap query.
    matrix = [
        [
            None if 0 < i < height - 1 and 0 < j < width - 1 and rng.random() < 0.08 else rng.randrange(-4, 12)
            for j in range(width)
        ]
        for i in range(height)
    ]
    toll = [rng.choices(range(-3, 6), k=height) for _ in range(3 + variant % 2)]
    entry = [[rng.randrange(2) for j in range(width)] for i in range(height)]
    entry[0][1] = entry[1][0] = 1
    return {
        "board": matrix,
        "toll": toll,
        "entry": entry,
        "queries": [[height - 1, 2], [max(2, height // 2), variant % 3]],
    }


_PATH_RULES = """Two routes start at the upper-left cell together. At each
tick each route moves one cell right (bit 0) or down (bit 1). Both finish
at the lower-right cell. At every intermediate tick their row indices
must satisfy row_A < row_B and row_B-row_A <= query.gap. A null board cell
is blocked. Pay both destination-cell fees, including twice the finish
fee, but pay no fees for the starting cell. Every step also pays
toll[tick modulo len(toll)][row_B-row_A], with the first move at tick 1.
For [gap,target_rebates], use EXACTLY target_rebates total. On any nonfinal
tick with entry=1 for the route's destination cell, one rebate can waive
that route's cell fee. At most one rebate per tick. The two routes share
the rebate quota. Even waiving a negative fee counts as a rebate.
An action is [down_A,down_B,rebate_target], with rebate_target 0 for none,
1 for A, 2 for B. Return [least_fee,number_of_optimal_action_lists,
lexicographically_first_action_list] per query, or null."""


def _segments(data):
    from functools import lru_cache

    items, limit = data["weights"], data["max_length"]
    end = len(items)
    choices = [[] for _ in items]
    for start in range(end):
        mass = 0
        for stop in range(start + 1, min(end, start + limit) + 1):
            mass += items[stop - 1]
            for label, (minimum, maximum, fixed, unit) in enumerate(data["types"]):
                if minimum <= mass <= maximum:
                    fee = fixed + unit * mass + data["start"][start][label] + data["end"][stop - 1][label]
                    choices[start].append((stop, label, fee, int(mass % data["divisor"] == 0)))
    results = []
    for query in data["queries"]:
        forbidden = set(map(tuple, query["bars"]))

        @lru_cache(maxsize=None)
        def opt(pos, prev, used, audited):
            if used > query["segments"][1] or audited > query["audits"]:
                return None
            if pos == end:
                return (0, 1) if used >= query["segments"][0] and audited == query["audits"] else None
            best, ways = None, 0
            for stop, label, fee, flag in choices[pos]:
                if (pos, stop, label) in forbidden:
                    continue
                tail = opt(stop, label, used + 1, audited + flag)
                if tail is None:
                    continue
                total = fee + tail[0] + (data["transition"][prev][label] if prev >= 0 else 0)
                if best is None or total < best:
                    best, ways = total, tail[1]
                elif total == best:
                    ways += tail[1]
            return None if best is None else (best, ways)

        root = opt(0, -1, 0, 0)
        if root is None:
            results.append(None)
            opt.cache_clear()
            continue
        answers = []
        for wanted in query["ranks"]:
            if wanted > root[1]:
                answers.append(None)
                continue
            pos, prev, used, audited = 0, -1, 0, 0
            witness = []
            while pos < end:
                value, _ = opt(pos, prev, used, audited)
                for stop, label, fee, flag in choices[pos]:
                    if (pos, stop, label) in forbidden:
                        continue
                    tail = opt(stop, label, used + 1, audited + flag)
                    if tail is None or value != fee + tail[0] + (
                        data["transition"][prev][label] if prev >= 0 else 0
                    ):
                        continue
                    if wanted > tail[1]:
                        wanted -= tail[1]
                    else:
                        witness.append((stop, label))
                        pos, prev, used, audited = stop, label, used + 1, audited + flag
                        break
            answers.append(witness)
        results.append([*root, answers])
        opt.cache_clear()
    return results


def _draw_segments(rng, level, variant):
    n = (14, 31, 48, 62)[level]
    width = 5 + variant % 2
    values = rng.choices(range(1, 8), k=n)
    divisor = 4 + variant
    span = 3 + variant % 2
    masses = [sum(values[i : i + span]) for i in range(0, n, span)]
    bounds = [max(1, len(masses) - 2), len(masses) + 3]
    audited = sum(mass % divisor == 0 for mass in masses)
    return {
        "weights": values,
        "types": [[1, 35, -2, 2], [6, 33, 1, -1], [9, 42, 3, 0]],
        "max_length": width,
        "divisor": divisor,
        "start": [rng.choices(range(-5, 7), k=3) for _ in values],
        "end": [rng.choices(range(-5, 7), k=3) for _ in values],
        "transition": [rng.choices(range(-4, 7), k=3) for _ in range(3)],
        "queries": [
            {"segments": bounds, "audits": audited, "bars": [], "ranks": [1, 4, 50]},
            {
                "segments": bounds,
                "audits": audited + 1,
                "bars": [[i, i + 1, variant % 3] for i in rng.sample(range(n), 5)],
                "ranks": [1, 2, 10**18],
            },
        ],
    }


_SEGMENT_RULES = """Split the whole weight array into nonempty contiguous
segments of length <= max_length. A segment [start,stop) chooses type j
with [mass_min,mass_max,fixed,unit]. Its mass is the sum of the segment
weights and must be within its type bounds. Its price is fixed + unit*mass
+ start[start][j] + end[stop-1][j]. After the first segment also add
transition[previous_type][j]. A segment is audited iff its mass is a
multiple of divisor. Each independent query imposes inclusive bounds on
the total number of segments, an EXACT total audited segment count, and
bans the specified [start,stop,type] triples. Minimize total price and
count all optimal partitions WITH their type choices. Unrank the listed
one-based ranks in lexical order of arrays of [stop,type]. A result is
[fee,count,ranked_partitions], with null for missing ranks. If no partition
is feasible return null for that query."""


def _walk_ranges(data):
    modulus = 1_000_000_007
    size = 2 * data["n"]
    full = 2 * size

    def multiply(left, right):
        result = [[0] * full for _ in range(full)]
        for i, row in enumerate(left):
            out = result[i]
            for k, weight in enumerate(row):
                if weight:
                    for j, other in enumerate(right[k]):
                        out[j] += weight * other
            result[i] = [value % modulus for value in out]
        return result

    def matrix(phase, banned):
        m = [[0] * full for _ in range(full)]
        for u, v, valid, flip, weight in data["edges"]:
            if valid == phase and v != banned:
                for bit in (0, 1):
                    nxt = 2 * v + (bit ^ flip)
                    state = 2 * u + bit
                    m[state][nxt] += weight
        for i in range(size):
            m[i][i + size] = 1
            m[i + size][i + size] = 1
        return m

    def apply(current, m):
        return [sum(current[i] * row[j] for i, row in enumerate(m)) % modulus for j in range(full)]

    cached = {}
    answer = []
    for phase, origin, initial, destination, banned, lo, hi in data["queries"]:
        key = phase, banned
        if key not in cached:
            period = data["period"]
            phases = [matrix((phase + i) % period, banned) for i in range(period)]
            one = phases[0]
            for transition in phases[1:]:
                one = multiply(one, transition)
            cached[key] = phases, [one]
        phases, powers = cached[key]

        def prefix(count):
            if count <= 0 or origin == banned:
                return [0, 0]
            current = [0] * full
            current[2 * origin + initial] = 1
            blocks, rest = divmod(count, len(phases))
            i = 0
            while blocks:
                if i == len(powers):
                    powers.append(multiply(powers[-1], powers[-1]))
                if blocks & 1:
                    current = apply(current, powers[i])
                blocks >>= 1
                i += 1
            for transition in phases[:rest]:
                current = apply(current, transition)
            return [current[size + 2 * destination], current[size + 2 * destination + 1]]

        high, low = prefix(hi + 1), prefix(lo)
        answer.append([(a - b) % modulus for a, b in zip(high, low)])
    return answer


def _draw_walks(rng, level, variant):
    n = (4, 5, 6, 7)[level]
    period = 2 + variant % 3
    edges = [
        [node, to, phase, rng.randrange(2), rng.randrange(1, 10)]
        for phase in range(period)
        for node in range(n)
        for to in [node, (node + 1) % n, rng.randrange(n)]
    ]
    span = 10 ** (5 + level * 5)
    return {
        "n": n,
        "period": period,
        "edges": edges,
        "queries": [
            [
                rng.randrange(period),
                rng.randrange(n),
                rng.randrange(2),
                rng.randrange(n),
                -1 if i % 2 else rng.randrange(n),
                rng.randrange(span),
                span + rng.randrange(span),
            ]
            for i in range(4)
        ]
        + [[0, 0, 1, 0, -1, 0, 0]],
    }


_WALK_RULES = """A directed arc [u,v,phase,flip,weight] is available exactly
at its clock phase. A step along it flips the carried bit iff flip=1,
multiplies the path multiplicity by weight, and advances the clock one
phase modulo period. Parallel arcs are distinct. No implicit waiting.
A query is [initial_phase,origin,initial_bit,destination,banned,lo,hi].
A banned station cannot be visited at any point, including time zero.
The value -1 bans none. Sum the multiplicities of paths ending at the
destination over EVERY length in the inclusive interval [lo,hi], for
each of the two final bits independently. Length zero has multiplicity
one at the initial station and bit. Use modulus 1000000007.
Return [sum_final_bit_0,sum_final_bit_1] per query. Intervals can
contain more than 10^18 lengths."""


@dataclass(frozen=True)
class Problem:
    name: str
    rules: str
    solve: object
    draw: object
    dependencies: tuple = ()


_PROBLEMS = (
    Problem("Ranked long-horizon decision network", CHAIN_RULES, _chain, _draw_chain, (solve_chain,)),
    Problem("Tree-wide labeling with exact global quota", _TREE_RULES, _tree, _draw_tree),
    Problem("Synchronized paths with shared rebates", _PATH_RULES, _paths, _draw_paths),
    Problem("Ranked labeled segmentations with exact audit counts", _SEGMENT_RULES, _segments, _draw_segments),
    Problem("Periodic walk sums across huge intervals", _WALK_RULES, _walk_ranges, _draw_walks),
)


def generate(seed):
    tasks = []
    for group, problem in enumerate(_PROBLEMS):
        for variant in range(4):
            identifier = f"P{group*4+variant+1:02d}"
            rng = seeded(seed, identifier)

            def batch(level, source):
                data = problem.draw(source, level, variant)
                payload = compact({"instances": [data]})
                expected = compact([problem.solve(data)])
                if max(len(payload.encode()), len(expected.encode())) > 60000:
                    raise ValueError(f"{identifier} exceeds sandbox case bounds")
                return {"input": payload, "expected": expected}

            sample = batch(0, seeded(0, identifier, "sample"))
            tests = [batch(level, rng) for level in (1, 1, 2, 2, 2, 2, 3, 3)]
            prompt = (
                problem.name + "\n\nReturn Python 3.12 source implementing solve(data: str) -> str. "
                'Use only the standard library. The input is {"instances":[...]} and the output is '
                "a JSON array containing one result per input instance. Use the indices as specified.\n\n"
                + problem.rules
                + f"\n\nPublic input\n{sample['input']}\n\nPublic output\n{sample['expected']}"
            )
            tasks.append(
                {
                    "id": identifier,
                    "title": problem.name,
                    "category": "programming",
                    "version": "5.5",
                    "seed": seed,
                    "difficulty": "expert",
                    "prompt": prompt,
                    "max_tokens": 22000,
                    "timeout": 900,
                    "metadata": {
                        "task_type": "full_frontier",
                        "family": problem.solve.__name__[1:],
                        "hidden_test_count": len(tests),
                        "needs_docker": True,
                    },
                    "_tests": tests,
                    "_group": group,
                    "_memory_mb": 192,
                }
            )
    return tasks


def reference(case):
    problem = _PROBLEMS[case["_group"]]
    source = "\n\n".join(inspect.getsource(fn) for fn in (*problem.dependencies, problem.solve))
    return (
        source
        + "\n\nimport json\n\ndef solve(data: str) -> str:\n"
        + f"    return json.dumps([{problem.solve.__name__}(instance) "
        + "for instance in json.loads(data)['instances']], separators=(',', ':'))\n"
    )


def grade(case, response):
    return standard.grade(case, response)
