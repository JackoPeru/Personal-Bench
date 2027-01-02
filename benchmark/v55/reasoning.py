"""Long-horizon exact counterfactuals and rank witnesses for discrete allocations."""

from itertools import combinations

from benchmark.v55.common import grade, reference, seeded, structured
from benchmark.v55.decisions import RULES, draw_chain, solve_chain


def _chain(rng, index):
    radix = 2 if index < 5 else 3
    length = (40, 48, 56, 64, 72)[index % 5]
    width = 5 if radix == 2 else 4
    data, planted = draw_chain(rng, length, radix, width)
    center = planted.count(data["mark"])
    indices = sorted(rng.sample(range(length), 3))
    hard = [i for i, rule in enumerate(data["rules"]) if rule[-1] is None]
    removed = sorted(rng.sample(hard, min(len(hard), 4)))
    queries = [
        {"pins": [], "waive": [], "marked": [max(0, center - 2), center + 3], "ranks": [1, 4, 17]},
        {
            "pins": [[i, planted[i]] for i in indices],
            "waive": removed,
            "marked": [max(0, center - 1), center + 1],
            "ranks": [1, 3, 11],
        },
        {
            "pins": [[indices[0], (planted[indices[0]] + 1) % radix]],
            "waive": [],
            "marked": [center, center],
            "ranks": [1, 2, 9],
        },
    ]
    outputs = [solve_chain(data, query) for query in queries]
    data["queries"] = queries
    return data, {"base": outputs[0], "amended": outputs[1], "forced": outputs[2]}


def _portfolio(data, omit=None):
    """Dynamic programming over purchases, joint activation counters, and hard conflicts."""
    from functools import lru_cache

    items, cap, targets = data["items"], data["budget"], data["need"]
    width = data["width"]
    all_mask = (1 << width) - 1
    incompatible = [0] * len(items)
    for earlier, later in data["conflicts"]:
        incompatible[later] |= 1 << (later - earlier - 1)
    n = len(items)

    @lru_cache(maxsize=None)
    def best(i, memory, credit, one, two, three):
        left = (one, two, three)
        if max(left) > n - i:
            return None
        if i == n:
            return (0, 0, 1, ()) if not any(left) else None
        cost, gains, modes = items[i]
        options = []
        empty = best(i + 1, 2 * memory & all_mask, credit, *left)
        if empty is not None:
            options.append(empty)
        if i != omit and cost <= credit and not memory & incompatible[i]:
            for mode in modes:
                counts = tuple(amount - int(mode >> j & 1) for j, amount in enumerate(left))
                if min(counts) < 0:
                    continue
                future = best(i + 1, (2 * memory + 1) & all_mask, credit - cost, *counts)
                if future is None:
                    continue
                gain = sum(value for j, value in enumerate(gains) if mode >> j & 1)
                options.append((future[0] - gain, future[1] + cost, future[2], ((i, mode),) + future[3]))
        if not options:
            return None
        first = min(row[:2] for row in options)
        best_options = [row for row in options if row[:2] == first]
        return (*first, sum(row[2] for row in best_options), min(row[3] for row in best_options))

    final = best(0, 0, cap, *targets)
    best.cache_clear()
    if final is None:
        return None
    gain, fee, count, plan = final
    return {"gain": -gain, "fee": fee, "count": count, "plan": plan}


_PORTFOLIO = """Buy a subset of parts. Row [purchase_cost,gains,allowed_masks]
gives three scenario gains. A bought part must use one listed nonzero
activation mask. Bit j (least significant is 0) means it is deployed
in scenario j. An unbought part costs and contributes zero. The same
purchase is paid once, independently of how many scenarios use it.
Do not buy both parts of any conflicts pair. Each pair is ordered from
smaller to larger index and spans at most width positions.

Meet all three EXACT deployment counts in need and the common purchase
budget. Optimize total gain (over all three scenario deployments) first,
then minimize purchase cost. Count distinct complete index-and-mask plans
tied at both metrics. Use the lexicographically first array sorted by
part index as witness. A result is {gain,fee,count,plan}, with plan an
array of [part_index,activation_mask]. Use null if impossible.
Return base for the original problem and embargo for the same problem
with the listed ban part unavailable."""


def _allocation(rng, index):
    n = 17 + index % 5
    width = 4 + index // 5
    data = {
        "items": [
            [rng.randrange(1, 6), rng.choices(range(-5, 14), k=3), sorted(rng.sample(range(1, 8), 3))]
            for _ in range(n)
        ],
        "width": width,
        "budget": 18 + index % 4,
        "need": [4 + index % 2, 4, 3 + index % 2],
        "conflicts": [[i, j] for i, j in combinations(range(n), 2) if j - i <= width and rng.random() < 0.22],
    }
    base = _portfolio(data)
    if base is None:
        return None
    banned = rng.choice(base["plan"])[0]
    data["ban"] = banned
    return data, {"base": base, "embargo": _portfolio(data, banned)}


def generate(seed):
    tasks = []
    for index in range(20):
        identifier = f"R{index+1:02d}"
        rng = seeded(seed, identifier)
        if index < 10:
            data, answer = _chain(rng, index)
            rules = RULES + "\nReturn base, amended and forced for the queries in order."
            title, family = "Exact counterfactuals over a long decision network", "ranked_decision_network"
            metadata = {"raw_assignments": str(len(data["prices"][0]) ** len(data["prices"]))}
        else:
            for _ in range(30):
                item = _allocation(rng, index - 10)
                if item is not None:
                    break
            else:
                raise ValueError(f"No feasible activation portfolio for {identifier}/{seed}")
            data, answer = item
            rules, title, family = (
                _PORTFOLIO,
                "Shared procurement and three exact activation quotas",
                "joint_activations",
            )
            raw = 4 ** len(data["items"])
            metadata = {"raw_assignments": str(raw)}
        tasks.append(
            structured(
                identifier,
                "reasoning",
                seed,
                title,
                family,
                rules,
                data,
                answer,
                max_tokens=19000,
                timeout=900,
                metadata=metadata,
            )
        )
    return tasks
