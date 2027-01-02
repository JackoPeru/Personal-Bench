"""Global resolution of competing edits on executable algorithm families."""

import inspect

from benchmark import programming as standard
from benchmark.v52 import programming as previous
from benchmark.v53.programming import _EDITABLE, _signal
from benchmark.v54.common import compact, seeded


def _pairs(data, nested):
    from functools import lru_cache

    n = len(data["skip"])
    starts = [[] for _ in range(n)]
    for i, j, fee, colour in data["links"]:
        starts[i].append((j, fee, 0 if colour < 0 else 1 << colour))

    @lru_cache(maxsize=None)
    def opt(left, right, count, needed):
        if count < needed.bit_count() or 2 * count > right - left:
            return None
        if left == right:
            return (0, 1, ()) if count == 0 else None
        candidates = []
        omitted = opt(left + 1, right, count, needed)
        if omitted is not None:
            price, ways, path = omitted
            candidates.append((data["skip"][left] + price, ways, path))
        if count:
            for j, fee, flag in starts[left]:
                if j >= right or flag & ~needed:
                    continue
                rest = needed ^ flag
                for inside_count in range(count):
                    inside_mask = rest
                    while True:
                        inside = opt(left + 1, j, inside_count, inside_mask)
                        outside = opt(j + 1, right, count - 1 - inside_count, rest ^ inside_mask)
                        if inside is not None and outside is not None:
                            added = data["nest_fee"] if nested and inside_count else 0
                            candidates.append(
                                (
                                    fee + inside[0] + outside[0] + added,
                                    inside[1] * outside[1],
                                    ((left, j),) + inside[2] + outside[2],
                                )
                            )
                        if inside_mask == 0:
                            break
                        inside_mask = (inside_mask - 1) & rest
        if not candidates:
            return None
        best_fee = min(row[0] for row in candidates)
        return (
            best_fee,
            sum(ways for cost, ways, _ in candidates if cost == best_fee),
            min(path for cost, _, path in candidates if cost == best_fee),
        )

    return [opt(0, n, k, mask) for k, mask in data["queries"]]


def _draw_pairs(rng, level):
    n = (8, 12, 17, 24)[level]
    links = [[i, i + 1, rng.randrange(-4, 9), i // 2 if i < 6 else -1] for i in range(0, n - 1, 2)]
    used = {(row[0], row[1]) for row in links}
    for i in range(n - 1):
        for j in range(i + 1, n):
            if (i, j) not in used and rng.random() < 0.23:
                links.append([i, j, rng.randrange(-5, 12), rng.choice((-1, -1, 0, 1, 2))])
    return {
        "skip": rng.choices(range(-3, 10), k=n),
        "links": links,
        "nest_fee": rng.randrange(-4, 8),
        "queries": [[n // 3 + 1, 7], [n // 4, 1], [2, rng.randrange(8)]],
    }


_PAIRS = """Number sites by skip list index. A link [left,right,cost,colour]
pairs two sites. Each site is paired once or pays its indicated skip fee.
Distinct chosen links may be nested or disjoint, or lie on either side of
one another, but may never cross (a<c<b<d) or share an endpoint.
A query [k,mask] requires exactly k pairs. Each colour 0,1,2 included in
mask must appear exactly once and every colour absent from the mask cannot
appear. Colour -1 is unrestricted. Minimize total fees. Return, for each
query, [cost,exact_number_of_tied_optima,lexicographically_first_sorted_pairs]
or null if infeasible. Each pair is [left,right]. Link endpoints are unique."""


def _relay(data, thermal):
    import heapq

    edges = [[] for _ in range(data["n"])]
    for index, (a, b, fee, wear, permit) in enumerate(data["edges"]):
        edges[a].append((index, b, fee, wear, permit))
    results = []
    for a0, b0, destination, stock_a, stock_b, required in data["queries"]:
        initial = a0, b0, 0, stock_a, stock_b, 0
        distance, ways, witness = {initial: 0}, {initial: 1}, {initial: ()}
        pending = [(0, initial)]
        best = None
        endings = []
        while pending:
            cost, state = heapq.heappop(pending)
            if distance[state] != cost:
                continue
            if best is not None and cost > best:
                break
            a, b, carrier, limit_a, limit_b, handed = state
            if [a, b][carrier] == destination and handed == required:
                best = cost
                endings.append(state)
                continue
            moves = []
            for side, (position, remaining) in enumerate(((a, limit_a), (b, limit_b))):
                for i, nxt, price, wear, permit in edges[position]:
                    if wear > remaining or side == carrier and permit == 0:
                        continue
                    target = (
                        (nxt, b, carrier, limit_a - wear, limit_b, handed)
                        if side == 0
                        else (a, nxt, carrier, limit_a, limit_b - wear, handed)
                    )
                    moves.append(((side, i), price + (wear if thermal and side == carrier else 0), target))
            if a == b and handed < required and a in data["stops"]:
                moves.append(((2, a), data["transfer"][a], (a, b, 1 - carrier, limit_a, limit_b, handed + 1)))
            for action, fee, target in moves:
                bill = cost + fee
                path = witness[state] + (action,)
                if target not in distance or bill < distance[target]:
                    distance[target], ways[target], witness[target] = bill, ways[state], path
                    heapq.heappush(pending, (bill, target))
                elif distance[target] == bill:
                    ways[target] += ways[state]
                    witness[target] = min(witness[target], path)
        results.append(
            None
            if best is None
            else [best, sum(ways[row] for row in endings), min(witness[row] for row in endings)]
        )
    return results


def _draw_relay(rng, level):
    n = (5, 7, 9, 11)[level]
    links = [[i, (i + 1) % n, rng.randrange(1, 7), 1, 1] for i in range(n)]
    for i in range(n):
        for target in rng.sample([j for j in range(n) if j != i], 3):
            links.append([i, target, rng.randrange(1, 8), rng.randrange(1, 4), rng.randrange(2)])
    stations = sorted(rng.sample(range(n), n - 1))
    rendezvous = stations[0]
    queries = [
        [rendezvous, rendezvous, (rendezvous + 2) % n, 6, 6, 1],
        [0, 2, n - 1, 4 + level, 5 + level, 1],
        [0, 1, n - 1, 5 + level, 4 + level, 2],
    ]
    return {
        "n": n,
        "edges": links,
        "stops": stations,
        "transfer": rng.choices(range(1, 8), k=n),
        "queries": queries,
    }


_RELAY = """There are two couriers numbered 0 and 1, initially at a0 and b0.
Courier 0 carries a parcel. A row edges[i]=[from,to,fee,wear,permit] gives a
directed move. Only one courier moves per action. Pay its fee and deduct wear
from that courier's own stock. A courier with the parcel may use only
permit=1 edges. Whenever both are at the same station in stops, another
action can change the carrier, paying transfer[station], with no wear.
A query [a0,b0,destination,stock0,stock1,required] asks to deliver with
exactly required handoffs. Stop immediately when the carrier is at the
destination and that count has been reached. The other courier can end
anywhere. Minimize total fee. Return [fee,number_of_optimal_action_lists,
lexicographically_first_action_list] or null. A move is [courier,edge_index].
A handoff is [2,station]. Parallel edges count as different actions."""


_PROBLEMS = (
    previous.Problem(
        "Noncrossing repairs with colour quotas",
        _PAIRS,
        ("No nesting surcharge.", "A link enclosing one or more chosen links adds nest_fee once."),
        _pairs,
        _draw_pairs,
    ),
    previous.Problem(
        "Paired courier route with compulsory handoffs",
        _RELAY,
        ("Use listed move fees.", "Each carrier move adds its wear to the listed fee."),
        _relay,
        _draw_relay,
    ),
    *previous._PROBLEMS[2:],
)
_FIELDS = (("skip", None, -6, 13), ("transfer", None, 1, 12), *_EDITABLE[2:])


def _dossier(dossier, solve, variant, computed=None):
    from copy import deepcopy
    from itertools import product

    paths, base = dossier["fields"], dossier["base"]
    if computed is None:
        computed = {}

    def get(path):
        value = base
        for key in path:
            value = value[key]
        return value

    def output(values):
        key = tuple(values)
        if key not in computed:
            instance = deepcopy(base)
            for path, value in zip(paths, key):
                leaf = instance
                for field in path[:-1]:
                    leaf = leaf[field]
                leaf[path[-1]] = value
            result = solve(instance, variant)
            computed[key] = result, _signal(result)
        return computed[key]

    versions = {0: tuple(map(get, paths))}
    audit = {0: ([], [], True)}
    for ident, left, right, ancestor, cap, target, prefer_right, edits, tolerance in sorted(dossier["versions"]):
        baseline = versions[left]
        right_choices = []
        if right is not None:
            ancestor_values = versions[ancestor]
            domains = []
            for field, (a, b, root) in enumerate(zip(baseline, versions[right], ancestor_values)):
                if a != b and a != root and b != root:
                    domains.append(((a, False), (b, True)))
                else:
                    domains.append(((b if a == root else a, False),))
            feasible = []
            for proposed in product(*domains):
                applied_right = [i for i, (_, use_right) in enumerate(proposed) if use_right]
                if len(applied_right) <= cap:
                    values = tuple(value for value, _ in proposed)
                    signal = output(values)[1]
                    rank = (
                        abs(signal - target),
                        -len(applied_right) if prefer_right else len(applied_right),
                        values,
                    )
                    feasible.append((rank, values, applied_right))
            _, baseline, right_choices = min(feasible)
        tentative = list(baseline)
        passed = []
        before = output(baseline)[1] if edits else None
        for field, value, predicate in edits:
            if predicate is None or before % predicate[0] == predicate[1]:
                tentative[field] = value
                passed.append(field)
        change = tolerance is None or abs(output(tentative)[1] - target) <= tolerance
        versions[ident] = tuple(tentative) if change else baseline
        audit[ident] = right_choices, sorted(passed) if change else [], change
    return [[ident, *audit[ident], versions[ident], output(versions[ident])[0]] for ident in dossier["queries"]]


_RULES = """Implement solve(data: str) -> str on {"dossiers":[...]}. Use Python
3.12 and the standard library. The DOMAIN describes how to evaluate a
single ordinary instance. Each dossier adds versions around that instance.

fields lists distinct JSON paths to editable integer leaves of base,
with dictionary keys and zero-based list indices. Version 0 is base.
Each version row is
[id,left,right,ancestor,right_cap,target,prefer_right,edits,tolerance].
Process increasing ID. All referenced versions are earlier. Clone left
if right is null. Otherwise merge by comparing both parents with ancestor.
At a leaf where both parents agree retain it. Where one changed from the
ancestor take the changed value. If both changed differently, choose
one parent for that field. Choose all disputed fields together. At most
right_cap disputed fields may use right. Among feasible resolved states
minimize [abs(domain_signal-target),signed_right_count,leaf_vector] in
lexical order. signed_right_count is negative when prefer_right is true,
positive otherwise. Unilateral changes never contribute to this count.

Domain signal is computed from the parsed output: null -> 2, integer -> its
nonnegative remainder mod 1009, string -> Unicode code point sum mod 1009,
array -> sum of (one-based index * signal(item)) mod 1009, object -> signal
of [key,value] pairs sorted by key. No domain result uses booleans.

An edit [field,new_value,predicate] passes unconditionally when predicate
is null. Otherwise [divisor,remainder] must match the merged PRE-EDIT
signal modulo divisor. Apply passing edits simultaneously. When tolerance
is non-null, evaluate the tentative result. If the absolute difference
between its signal and target exceeds tolerance, roll back ALL local
edits to the merged state. The merge itself always stands.
An edit writing the old value counts as committed if it passes and
survives the post-check. Ancestors never change.

Return a JSON array with one result per dossier. Each result contains rows
[queried_version,disputed_fields_taken_from_right,committed_local_fields,
post_check_passed,final_leaf_vector,parsed_domain_output], in queries order.
The two field lists are sorted zero-based indices. Version 0 uses empty
lists and true for post_check_passed."""


def _fixture(problem, group, variant, rng, level, ordinal):
    base = problem.draw(rng, level)
    key, col, low, high = _FIELDS[group]
    indices = rng.sample(range(len(base[key])), min(5, len(base[key])))
    paths = [[key, index] if col is None else [key, index, col] for index in indices]
    values = [base[key][index] if col is None else base[key][index][col] for index in indices]
    proposals = [rng.sample([value for value in range(low, high) if value != original], 3) for original in values]
    first = [(field, proposals[field][0], None) for field in (0, 1, 2)]
    second = [(field, proposals[field][1], None) for field in (0, 1, 3)]
    versions = [
        [4, 0, None, 0, 0, 0, False, first, None],
        [9, 0, None, 0, 0, 0, False, second, None],
        [10, 4, 9, 0, 1, rng.randrange(1009), bool(ordinal % 2), [], None],
    ]
    dossier = {"base": base, "fields": paths, "versions": versions, "queries": [10]}
    computed = {}
    if ordinal % 4 == 1:
        # Derive a goal from the legal state taking exactly one disputed field
        # from the right, so a wholesale-left merge fails a witness check.
        mixed = list(values)
        for field, proposal in [(0, 1), (1, 0), (2, 0), (3, 1)]:
            mixed[field] = proposals[field][proposal]
        edit = [[field, value, None] for field, value in enumerate(mixed)]
        temporary = {**dossier, "versions": [[17, 0, None, 0, 0, 0, False, edit, None]], "queries": [17]}
        score = _signal(_dossier(temporary, problem.solve, variant, computed)[0][-1])
        versions[2][5] = score
    merged = _dossier(dossier, problem.solve, variant, computed)[0]
    gate = _signal(merged[-1]) % 11
    versions[2][7] = [
        [4 if len(paths) == 5 else 3, proposals[-1][2], [11, gate]],
        [0, proposals[0][2], [11, (gate + 1) % 11]],
    ]
    target = _signal(_dossier(dossier, problem.solve, variant, computed)[0][-1])
    versions.append(
        [16, 10, None, 0, 0, target, False, [[1, proposals[1][2], None]], 0 if ordinal % 2 == 0 else None]
    )
    dossier["queries"] = [10, 16] if ordinal < 0 else rng.sample([0, 4, 9, 10, 16], 5)
    rng.shuffle(versions)
    return dossier, computed


def generate(seed):
    tasks = []
    for group, problem in enumerate(_PROBLEMS):
        for variant in range(2):
            identifier = f"P{group*2+variant+1:02d}"
            rng = seeded(seed, identifier)

            def batch(level, source, ordinal):
                episode, computed = _fixture(problem, group, variant, source, level, ordinal)
                payload = compact({"dossiers": [episode]})
                expected = compact([_dossier(episode, problem.solve, variant, computed)])
                if max(len(payload.encode()), len(expected.encode())) > 60000:
                    raise ValueError(f"{identifier} exceeds sandbox case bounds")
                return {"input": payload, "expected": expected}

            sample = batch(0, seeded(0, identifier, "sample"), -1)
            levels = (1, 1, 1, 2, 2, 2, 2, 2) if group in (0, 1, 3, 6, 8) else (1, 1, 2, 2, 2, 2, 3, 3)
            tests = [batch(level, rng, i) for i, level in enumerate(levels)]
            title = f"Joint version arbitration: {problem.name}"
            prompt = (
                title
                + "\n\n"
                + _RULES
                + "\n\nDOMAIN\n"
                + problem.contract
                + "\n\n"
                + problem.variants[variant]
                + f"\n\nPublic input\n{sample['input']}\n\nPublic output\n{sample['expected']}"
            )
            tasks.append(
                {
                    "id": identifier,
                    "title": title,
                    "category": "programming",
                    "version": "5.4",
                    "seed": seed,
                    "difficulty": "expert",
                    "prompt": prompt,
                    "max_tokens": 22000,
                    "timeout": 900,
                    "metadata": {
                        "task_type": "full_frontier",
                        "family": problem.solve.__name__[1:],
                        "hidden_test_count": len(tests),
                        "queries_per_test": 5,
                        "needs_docker": True,
                    },
                    "_tests": tests,
                    "_group": group,
                    "_variant": variant,
                    "_memory_mb": 192,
                }
            )
    return tasks


def reference(case):
    solver = _PROBLEMS[case["_group"]].solve
    return (
        inspect.getsource(solver)
        + "\n\n"
        + inspect.getsource(_signal)
        + "\n\n"
        + inspect.getsource(_dossier)
        + "\n\nimport json\n\ndef solve(data: str) -> str:\n"
        + f"    return json.dumps([_dossier(row, {solver.__name__}, {case['_variant']}) "
        + "for row in json.loads(data)['dossiers']], separators=(',', ':'))\n"
    )


def grade(case, response):
    return standard.grade(case, response)
