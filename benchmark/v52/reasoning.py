"""Inverse synthesis, robust design and exact information-sensitive decisions."""

from functools import lru_cache
from itertools import combinations, product

from benchmark.frontier import reasoning as pilot
from benchmark.v52.common import grade, reference, seeded, structured


def _bridge_blueprint(rng, index):
    m = 11 + index
    regions = [rng.randrange(3) for _ in range(m)]
    costs = [rng.randrange(2, 9) for _ in range(m)]
    rewards = [[rng.randrange(-5, 15) for _ in range(5)] for _ in range(m)]
    links = [
        (i, j, [rng.randrange(-4, 8) for _ in range(5)])
        for i, j in combinations(range(m), 2)
        if rng.random() < 0.32
    ]
    exclusions = rng.sample(list(combinations(range(m), 2)), 5)
    forced = {0, 1}
    faults = [sorted(rng.sample(range(m), 3)) for _ in range(5)]
    budget, replacements = 22 + index, 2
    plans = []
    for size in (3, 4, 5):
        for chosen in combinations(range(m), size):
            if len({regions[i] for i in chosen}) < 2 or any(a in chosen and b in chosen for a, b in exclusions):
                continue
            cost = sum(costs[i] for i in chosen)
            if cost > budget:
                continue
            score = tuple(
                sum(rewards[i][k] for i in chosen)
                + sum(points[k] for a, b, points in links if a in chosen and b in chosen)
                - cost
                for k in range(5)
            )
            plans.append((frozenset(chosen), chosen, cost, score))
    candidates = []
    for members, initial, cost, _ in plans:
        if len(members & forced) != 1:
            continue
        row = []
        for k, fault in enumerate(faults):
            surviving = members.difference(fault)
            options = []
            for chosen, ids, _, score in plans:
                if chosen.intersection(fault) or len(chosen - surviving) > replacements:
                    continue
                if len(chosen & surviving) < max(0, len(surviving) - 1):
                    continue
                value = score[k] - 3 * len(chosen - surviving) - cost
                options.append((-value, len(chosen - surviving), ids))
            if not options:
                break
            row.append(min(options))
        else:
            rank = (max(x[0] for x in row), sum(x[0] for x in row), cost)
            candidates.append((rank, initial, row))
    if not candidates:
        return None
    rank, initial, options = min(candidates)
    return (
        {
            "costs": costs,
            "regions": regions,
            "rewards": rewards,
            "links": links,
            "exclusions": exclusions,
            "failures": faults,
            "budget": budget,
            "max_replacements": replacements,
        },
        {
            "initial": initial,
            "worst_value": -rank[0],
            "total_value": -rank[1],
            "initial_cost": rank[2],
            "optimal_initial_count": sum(other[0] == rank for other in candidates),
            "repairs": [[-value, ids] for value, _, ids in options],
        },
    )


_BLUEPRINT = """Select one initial equipment set. A set is legal if it uses
3 to 5 distinct indices, at least two regions, total costs within budget and
no pair in exclusions. The initial set must contain exactly one of indices
0 and 1. Keep this initial set across five scenarios, one per failures row.
In scenario k, all listed failed indices are unavailable. Choose a legal
repair set. Compared with the surviving members of the initial set, it may
drop at most one survivor and introduce at most max_replacements other
members. The initial 0/1 rule does not apply to the repair set.

A repair's value is the sum of rewards[i][k] plus points[k] from each link
[a,b,points] whose endpoints are both repaired. Subtract the cost of the
repair set, the cost of the initial set and 3 for each newly introduced
member. Independently maximize value in every scenario. For a tied repair
prefer fewer introductions, then smaller sorted repair IDs lexicographically.
An initial set is infeasible if any scenario has no legal repair. Rank feasible
initial sets by largest worst-scenario value, then largest sum of the five
scenario values, then smallest initial cost. Select lexicographically smallest
sorted initial set on ties. Return initial, worst_value, total_value,
initial_cost, optimal_initial_count (before lexicographic ties), and repairs
(rows [value, sorted_indices], in scenario order)."""


def _audit(rng, index):
    n = 12 + index
    weights = rng.choices(range(-6, 9), k=n)
    planted = rng.choices((0, 1), k=n)
    cardinality = sum(planted)
    if not 3 <= cardinality <= n - 3:
        return None
    rules = []
    for _ in range(8):
        mask = sorted(rng.sample(range(n), rng.randrange(3, 7)))
        value = sum(planted[i] for i in mask)
        rules.append([mask, max(0, value - 1), min(len(mask), value + 1)])
    reports = []
    for _ in range(14):
        mask = sorted(rng.sample(range(n), rng.randrange(3, 7)))
        value = sum(planted[i] for i in mask)
        change = rng.choice((-1, 0, 0, 1))
        reports.append([mask, max(0, min(len(mask), value + change)), rng.randrange(4), rng.randrange(1, 6)])
    fault_groups = [rng.sample(range(4), 2), rng.sample(range(4), 2)]
    decisions = []
    for enabled in combinations(range(n), cardinality):
        chosen = set(enabled)
        if any(not low <= len(chosen.intersection(ids)) <= high for ids, low, high in rules):
            continue
        losses = [0] * 4
        for ids, expected, group, fee in reports:
            if len(chosen.intersection(ids)) != expected:
                losses[group] = max(losses[group], fee)
        utility = sum(weights[i] for i in enabled)
        word = "".join(str(int(i in chosen)) for i in range(n))
        decisions.append((losses, utility, word))

    def solve(excluded):
        ranked = [
            (sum(cost for group, cost in enumerate(losses) if group not in excluded), -utility, word)
            for losses, utility, word in decisions
        ]
        best = min(ranked)
        return [best[0], -best[1], sum(row[:2] == best[:2] for row in ranked), best[2]]

    full = solve(())
    reduced = [solve(excluded) for excluded in fault_groups]
    if full[:2] == reduced[0][:2] == reduced[1][:2]:
        return None
    return (
        {
            "switch_weights": weights,
            "ones": cardinality,
            "rules": rules,
            "reports": reports,
            "ignore_groups": fault_groups,
        },
        {"baseline": full, "appeals": reduced},
    )


_AUDIT = """Each switch is binary, and exactly ones switches must be enabled.
Each hard rule [indices,low,high] requires the number enabled in the specified
indices to be in the inclusive range. A report [indices,value,group,fee]
is contradicted when its exact count differs. Within each reporting group
pay only the largest fee among contradicted reports, or zero when none fail.
Sum these group charges. The utility of a setting is the sum of weights for
the enabled switches. Minimize total charge, then maximize utility, then
choose the lexicographically first binary string in index order. Report
[charge,utility,count,first], with count of settings tied before the binary
string tie-break. Return baseline (all reports) and appeals, one result per
ignore_groups list. Omit all reports from those groups and re-optimize over
the entire hard-feasible set independently. The unrelated report groups
retain their original fees and hard rules are identical in all runs."""


def _queue(rng, index):
    count = 10 + index
    offers = [
        [
            rng.randrange(0, 5),
            rng.randrange(8, 17),
            rng.randrange(1, 5),
            rng.randrange(3),
            rng.randrange(-4, 16),
            rng.randrange(1, 4),
            rng.sample(range(i), 1) if i and rng.random() < 0.3 else [],
        ]
        for i in range(count)
    ]
    setup = [rng.choices(range(4), k=3) for _ in range(3)]
    threats = [[rng.randrange(4), rng.randrange(3)] for _ in range(3)]
    deadline, fuel = 16, 11
    pre = [sum(1 << x for x in job[-1]) for job in offers]

    def step(state, i, threat):
        done, tick, last, remaining = state
        release, due, duration, kind, value, draw, _ = offers[i]
        if done >> i & 1 or pre[i] & ~done or draw > remaining:
            return None
        delay, affected = threat
        finish = (
            max(release, tick + (setup[last][kind] if last >= 0 else 0))
            + duration
            + (delay if kind == affected else 0)
        )
        if finish > min(deadline, due):
            return None
        return (done | (1 << i), finish, kind, remaining - draw), value

    @lru_cache(None)
    def optimize(state, k):
        threat = threats[k]
        options = [(0, state[1], ())]
        for i in range(count):
            result = step(state, i, threat)
            if result is None:
                continue
            next_state, reward = result
            score, finish, suffix = optimize(next_state, k)
            options.append((reward + score, finish, (i,) + suffix))
        return min(options, key=lambda row: (-row[0], row[1], row[2]))

    scored = []
    original = (0, 0, -1, fuel)
    for i, j in product(range(count), repeat=2):
        opening = step(original, i, (0, -1))
        if opening is None:
            continue
        continuation = step(opening[0], j, (0, -1))
        if continuation is None:
            continue
        state, gain = continuation
        outcomes = [optimize(state, k) for k in range(len(threats))]
        scores = [opening[1] + gain + row[0] for row in outcomes]
        finishes = [row[1] for row in outcomes]
        ranking = (-min(scores), -sum(scores), max(finishes), (i, j))
        scored.append(
            (ranking, [[score, finish, row[2]] for score, finish, row in zip(scores, finishes, outcomes)])
        )
    if not scored:
        return None
    (worst, total, latest, prefix), distribution = min(scored)
    if len({row[2] for row in distribution}) == 1:
        return None
    return (
        {"jobs": offers, "setup": setup, "changes": threats, "fuel": fuel, "deadline": deadline},
        {
            "prefix": prefix,
            "worst_gain": -worst,
            "total_gain": -total,
            "latest_finish": latest,
            "continuations": distribution,
        },
    )


_QUEUE = """Schedule a common first TWO jobs before any weather change.
Each job is [release,deadline,duration,kind,gain,fuel,prerequisites]. Execute
jobs at most once in an ordered subset, after all their prerequisites. Begin
at time zero with the specified fuel. Start each job as early as its release
and previous finish plus setup[previous_kind][kind] allow. No setup applies
to the first job. Deduct its fuel and add its gain. Completion cannot exceed
the job deadline or the shared deadline. The common first two jobs use normal
durations. Then, separately in each change, keep their exact schedule and
remaining fuel. A change [delay,kind] adds delay to EVERY later job of that
kind. Choose the suffix maximizing gain, then minimizing final finish, then
lexicographically minimizing job IDs. An empty suffix is allowed.

Choose the initial pair maximizing the minimum total gain among all changes,
then the sum of total gains, then minimizing the latest finish, then using
the lexicographically smallest ordered pair. Return prefix, worst_gain,
total_gain (sum across changes), latest_finish, and continuations (one
[total_gain,finish,suffix_indices] per change). Totals include prefix gains.
Suffixes do not include the two initial indices."""


def _attempt(builder, rng, index):
    for _ in range(40):
        result = builder(rng, index)
        if result is not None:
            return result
    raise ValueError(f"No nondegenerate case for {builder.__name__}, index {index}")


def generate(seed):
    result = []
    indexed = (
        ("Inverse program hypothesis search", "induction"),
        ("Network design under counterfactual failures", "network_design"),
        ("Robust equipment replacement with correlated failures", "equipment_recourse"),
        ("Contradictory audit optimization and joint withdrawal", "audit"),
        ("Two-stage scheduling under conditional delays", "scheduling"),
    )
    for family, (title, label) in enumerate(indexed):
        for index in range(4):
            identifier = f"R{4*family+index+1:02d}"
            rng = seeded(seed, identifier)
            if family == 0:
                commands = "\n".join(f"{i}. {rule}" for i, rule in enumerate(pilot._COMMANDS))
                rules = pilot._INDUCTION_RULES + "\n\nCommands\n" + commands
                # A different seeded instance at every original or holdout seed.
                data, answer = pilot._induction(rng.getrandbits(63), index)
            elif family == 1:
                rules = pilot._DESIGN_RULES
                data, answer = pilot._design(rng.getrandbits(63), index)
            else:
                builder, rules = ((_bridge_blueprint, _BLUEPRINT), (_audit, _AUDIT), (_queue, _QUEUE))[family - 2]
                data, answer = _attempt(builder, rng, index)
            result.append(
                structured(
                    identifier, "reasoning", seed, title, label, rules, data, answer, max_tokens=13000, timeout=600
                )
            )
    return result
