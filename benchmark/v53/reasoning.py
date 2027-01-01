"""Exact decisions with shared commitments and counterfactual witnesses."""

from collections import Counter
from functools import lru_cache
from itertools import combinations, product

from benchmark.frontier import reasoning as grids
from benchmark.v53.common import grade, reference, seeded, structured


def _induction(rng, index):
    data, baseline = grids._induction(rng.getrandbits(63), index)
    feasible = grids._programs(data["examples"])
    board = tuple(map(int, data["query_board"]))
    outcomes = [grids._apply(sequence, board) for sequence, _ in feasible]
    probes = data["probe_cells"]
    forbidden = rng.sample(probes, 4)
    options = []
    for initial in probes:
        alternatives = []
        for bit in range(4):
            group = [row for row in outcomes if row[initial] == bit]
            if not group:
                continue
            candidates = []
            for other in probes:
                if other == initial or other == forbidden[bit]:
                    continue
                tally = [sum(row[other] == color for row in group) for color in range(4)]
                candidates.append((max(tally), sum(value**2 for value in tally), other, tally))
            alternatives.append((bit, candidates))
        worst = max(min(ranks)[0] for _, ranks in alternatives)
        decisions = []
        for bit, ranks in alternatives:
            square, other, tally = min((score, cell, counts) for cap, score, cell, counts in ranks if cap <= worst)
            decisions.append((bit, other, tally, square))
        objective = (worst, sum(row[3] for row in decisions), initial)
        options.append((objective, decisions))
    rank, decisions = min(options)
    data["forbidden_second"] = forbidden
    baseline["adaptive"] = {
        "first_cell": rank[2],
        "worst_bucket": rank[0],
        "squared_bucket_sum": rank[1],
        "branches": [[bit, cell, counts] for bit, cell, counts, _ in decisions],
    }
    return data, baseline


_INDUCTION = (
    grids._INDUCTION_RULES
    + "\n\nCommands\n"
    + "\n".join(f"{i}. {rule}" for i, rule in enumerate(grids._COMMANDS))
    + """

Also return adaptive. On a fresh independent copy of the query board, pick
a first cell before seeing its color. Once the first color v is known,
select a second cell from probe_cells, other than the first cell and
forbidden_second[v]. Include a branch only when some consistent program
gives that first color. Minimize the maximum leaf size anywhere in this
tree, then the sum of squared leaf sizes, then the first cell index and
finally the ordered vector of second cells in ascending first-color order.
Return adaptive = {"first_cell":index,"worst_bucket":size,"squared_bucket_sum":integer,
"branches":[[first_color,second_cell,[count0,count1,count2,count3]],...]}.
The ordinary probes and buckets fields above still describe the separate
simultaneous two-cell experiment."""
)


def _shared_kits(rng, index):
    n = 10 + index
    costs = rng.choices(range(1, 8), k=n)
    rewards = [rng.choices(range(1, 18), k=n) for _ in range(4)]
    pairs = list(combinations(range(n), 2))
    links = [[a, b, rng.randrange(-8, 11)] for a, b in rng.sample(pairs, n + 4)]
    incompatible = {tuple(pair) for pair in rng.sample(pairs, 5)}
    faults = [sorted(rng.sample(range(n), 3)) for _ in range(4)]
    budget, cap = 24, 4 + index % 2
    plans = []
    lookup = {}
    for team in combinations(range(n), 3):
        if any(pair in incompatible for pair in combinations(team, 2)):
            continue
        members = frozenset(team)
        synergy = sum(points for a, b, points in links if a in members and b in members)
        values = [sum(offer[i] for i in team) + synergy for offer in rewards]
        lookup[members] = (team, values)
        plans.append((team, members))

    records = []
    for team, members in plans:
        for held in combinations(sorted(set(range(n)) - members), cap):
            price = sum(costs[i] for i in (*team, *held))
            if price > budget:
                continue
            stack = members.union(held)
            choices = []
            for k, failed in enumerate(faults):
                surviving = members.difference(failed)
                available = sorted(stack.difference(failed))
                alternatives = []
                for fixed in combinations(available, 3):
                    replacement = frozenset(fixed)
                    if replacement not in lookup or len(surviving - replacement) > 1:
                        continue
                    _, values = lookup[replacement]
                    additions = len(replacement - surviving)
                    alternatives.append((-(values[k] - 3 * additions), additions, fixed))
                if not alternatives:
                    break
                choices.append(min(alternatives))
            else:
                rank = (max(row[0] for row in choices), sum(row[0] for row in choices), price)
                records.append((rank, team, held, choices))
    if not records:
        return None
    rank, team, held, tasks = min(records)
    barred = rng.choice(held)
    alternatives = [row for row in records if barred not in row[1] and barred not in row[2]]
    if not alternatives:
        return None
    alt, alt_team, alt_held, _ = min(alternatives)
    return (
        {
            "costs": costs,
            "rewards": rewards,
            "links": links,
            "incompatible": sorted(incompatible),
            "failures": faults,
            "budget": budget,
            "spares": cap,
            "barred": barred,
        },
        {
            "team": team,
            "reserves": held,
            "rank": rank,
            "ties": sum(row[0] == rank for row in records),
            "repairs": [[-value, fixed] for value, _, fixed in tasks],
            "ban": {"team": alt_team, "reserves": alt_held, "rank": alt},
        },
    )


_KITS = """Buy an initial team of exactly three parts and exactly spares
distinct reserve parts outside it. Pay every listed cost once, staying in
budget. The team must contain no incompatible pair. The reserve list may,
because two reserves need not be used together. Indices start at 0.

In each failure scenario keep the SAME purchased inventory. Failed parts
cannot be used. Choose a compatible repair team of exactly three bought
parts. Among the surviving members of the initial team, lose at most one.
The value in scenario k is rewards[k][i] summed over the repair team, plus
the points for each link [a,b,points] wholly in that repair, minus 3 for
every part outside the surviving initial team. Pick the maximum value,
then fewest additions, then lexicographically smallest sorted repair.
An inventory must admit a repair in every scenario.

Rank inventories by ascending [-worst_value,-sum_values,purchase_price].
Tie-break by the sorted initial team and then sorted reserve list. Return
team, reserves, rank, ties (number optimal before lexical tie-breaks),
and repairs with [value,sorted_repair_indices] per scenario. In ban, solve
again with barred excluded from all purchases. Return its team, reserves
and rank. Fees do not affect scenario scores except via the rank's price."""


def _subset_audits(rng, index):
    n = 13 + index
    target_count = n // 2
    planted = set(rng.sample(range(n), target_count))
    weights = rng.choices(range(-7, 12), k=n)
    checks, audits = [], []
    for _ in range(5):
        keys = sorted(rng.sample(range(n), rng.randrange(4, 8)))
        exact = len(planted.intersection(keys))
        checks.append([keys, max(0, exact - 1), min(len(keys), exact + 1)])
    for number in range(12):
        keys = sorted(rng.sample(range(n), rng.randrange(4, 8)))
        exact = len(planted.intersection(keys))
        audits.append(
            [keys, min(len(keys), max(0, exact + rng.choice((-1, 0, 0, 1)))), number % 4, rng.randrange(1, 7)]
        )
    candidates = []
    for ids in combinations(range(n), target_count):
        selected = set(ids)
        if any(not low <= len(selected.intersection(keys)) <= high for keys, low, high in checks):
            continue
        charges = [0] * 4
        for keys, exact, office, weight in audits:
            if len(selected.intersection(keys)) != exact:
                charges[office] = max(charges[office], weight)
        candidates.append((ids, charges, sum(weights[i] for i in ids)))

    def score(omit):
        ranked = [
            ((sum(fee for office, fee in enumerate(fees) if office not in omit), -value), ids)
            for ids, fees, value in candidates
        ]
        rank = min(key for key, _ in ranked)
        return [ids for key, ids in ranked if key == rank], rank

    original, rank = score([])
    offers = [sorted(rng.sample(range(4), 2)), sorted(rng.sample(range(4), 1))]
    old = set(original[0])
    roots = []
    for omit in offers:
        options, costs = score(omit)
        closest = min(len(old.difference(ids)) for ids in options)
        nearest = [ids for ids in options if len(old.difference(ids)) == closest]
        always = sorted(set(nearest[0]).intersection(*nearest))
        ever = sorted(set().union(*nearest))
        roots.append(
            {
                "rank": costs,
                "count": len(options),
                "nearest": nearest[0],
                "changes": closest,
                "nearest_count": len(nearest),
                "always": always,
                "ever": ever,
            }
        )
    if not any(row["changes"] for row in roots):
        return None
    return (
        {"weights": weights, "enable_count": target_count, "hard": checks, "reports": audits, "withdraw": offers},
        {"original": {"first": original[0], "rank": rank, "count": len(original)}, "appeals": roots},
    )


_AUDITS = """Enable exactly enable_count switches. For each hard row
[indices,min,max], the number enabled in that list must lie within the
inclusive range. A report [indices,value,office,fee] is contradicted when
the number enabled differs from value. An office charges the largest fee
of its contradicted reports, or zero. Minimize [sum of office charges,
negative total enabled weight] lexicographically. The original chosen
set is the lexicographically first sorted set at that rank.

In each appeal omit every report from offices listed in that withdraw
row, then independently find its optimal rank and all tied sets before
any lexical tie-break. Among those ties find the sets requiring the
fewest removals from the original chosen set. Use removals only for
this second filter. Return original={first,rank,count}. Return appeals
in input order, each {rank,count,nearest,changes,nearest_count,always,ever}.
Here count includes all best-rank ties, nearest is the lexical first
minimum-removal set, changes is its removals, nearest_count counts all
minimum-removal ties, always and ever are the sorted intersection and union
over those ties. Those sets never include candidates at a worse rank."""


def _schedule(rng, index):
    n = 10 + index
    jobs = [
        [
            rng.randrange(5),
            rng.randrange(10, 19),
            rng.randrange(1, 5),
            rng.randrange(3),
            rng.randrange(-2, 15),
            rng.randrange(1, 4),
            rng.sample(range(i), 1) if i and rng.random() < 0.25 else [],
        ]
        for i in range(n)
    ]
    setup = [rng.choices(range(3), k=3) for _ in range(3)]
    threats = [[rng.randrange(3), rng.randrange(1, 5)] for _ in range(4)]
    groups = [[0, 3], [1, 2]]
    deadline, fuel = 19, 13
    requirements = [sum(1 << x for x in job[-1]) for job in jobs]

    def move(done, clock, last, remaining, job, worlds):
        release, due, duration, kind, value, draw, _ = jobs[job]
        if done >> job & 1 or requirements[job] & ~done or draw > remaining:
            return None
        delay = setup[last][kind] if last >= 0 else 0
        ends = tuple(
            max(release, time + delay) + duration + (shift if changed == kind else 0)
            for time, (changed, shift) in zip(clock, worlds)
        )
        if max(ends) <= min(due, deadline):
            return done | (1 << job), ends, kind, remaining - draw

    @lru_cache(maxsize=None)
    def finish(state, indices):
        worlds = tuple(threats[i] for i in indices) or ((-1, 0),)
        best = (0, max(state[1]), (), state[1])
        for job in range(n):
            new = move(*state, job, worlds)
            if new is not None:
                gain, end, schedule, times = finish(new, indices)
                offer = (gain - jobs[job][4], end, (job,) + schedule, times)
                best = min(best, offer)
        return best

    candidates = []
    for first, second in product(range(n), repeat=2):
        root = move(0, (0,), -1, fuel, first, ((-1, 0),))
        if root is None:
            continue
        prepared = move(*root, second, ((-1, 0),))
        if prepared is None:
            continue
        done, tick, kind, left = prepared
        state = (done, tick * 2, kind, left)
        gain = jobs[first][4] + jobs[second][4]
        after = [finish(state, tuple(group)) for group in groups]
        rank = (
            -gain + max(row[0] for row in after),
            -2 * gain + sum(row[0] for row in after),
            max(row[1] for row in after),
            (first, second),
        )
        candidates.append((rank, state, gain, after))
    if not candidates:
        return None
    rank, state, gain, after = min(candidates)
    if after[0][2] == after[1][2]:
        return None
    perfect = [finish((state[0], state[1][:1], state[2], state[3]), (i,)) for i in range(len(threats))]
    if not any(perfect[i][0] < result[0] for group, result in zip(groups, after) for i in group):
        return None
    return (
        {"jobs": jobs, "setup": setup, "failures": threats, "reports": groups, "deadline": deadline, "fuel": fuel},
        {
            "prefix": rank[3],
            "rank": rank[:3],
            "reports": [[gain - neg, suffix, times] for neg, _, suffix, times in after],
            "perfect_information": [[gain - neg, suffix, times[0]] for neg, _, suffix, times in perfect],
        },
    )


_SCHEDULE = """Plan a common prefix of exactly TWO jobs in their listed order
of execution, before conditions change. A job is
[release,deadline,normal_duration,kind,gain,fuel,prerequisite_indices].
Start at time zero with all fuel. Do each job at most once after all its
prerequisites. A job starts at max(release, previous_finish +
setup[previous_kind][kind]). Skip setup for the very first job. Deduct
fuel and require each finish at or before both job and shared deadline.

After the prefix, a report reveals which LIST of worlds remains possible.
For each report choose one shared ordered suffix feasible in EVERY listed
world. In world [kind,delay] add delay to the duration of every suffix job
of that kind. The two completed jobs keep their original durations.
Compute the finish clock independently in each possible world, while
doing the same suffix jobs. Choose the suffix maximizing total gain,
then minimizing its latest finish over that report's worlds, then
lexicographically minimizing its job sequence. An empty suffix is allowed.

Choose the prefix by lexicographically minimizing rank
[-minimum total gain across reports,-sum of report gains,latest finish],
then lexical prefix order. Total gains include the prefix. Return prefix,
rank, and reports with a row [total_gain,suffix,finishes_in_world_list_order]
per report. Also return perfect_information holding the SAME chosen prefix
fixed but using one independent optimal suffix per individually known world,
with a row [gain_including_prefix,suffix,finish] per world, in failures order."""


def _ranking(rng, index):
    n = 11 + index
    strengths = [[rng.randrange(-5, 15), rng.randrange(-4, 12), i % 3] for i in range(n)]
    rivals = [[a, b, rng.randrange(-9, 15)] for a, b in rng.sample(list(combinations(range(n), 2)), n + 3)]
    constraints = [sorted(rng.sample(range(n), 4)) for _ in range(5)]
    panels = [sorted(rng.sample(range(n), rng.randrange(1, 5))) for _ in range(4)]
    choices = []
    for chosen in combinations(range(n), 5):
        members = set(chosen)
        if any(len(members.intersection(keys)) > 2 for keys in constraints):
            continue
        if len({strengths[i][2] for i in chosen}) != 3:
            continue
        scores = []
        for recess in panels:
            active = members - set(recess)
            points = sum(strengths[i][0] for i in active) + sum(strengths[i][1] for i in members - active)
            points += sum(fee for a, b, fee in rivals if a in active and b in active)
            scores.append(points)
        choices.append((chosen, scores))

    def solve(ignored):
        ranks = [
            (
                (
                    -min(x for k, x in enumerate(scores) if k != ignored),
                    -sum(x for k, x in enumerate(scores) if k != ignored),
                ),
                chosen,
                scores,
            )
            for chosen, scores in choices
        ]
        rank, chosen, scores = min(ranks)
        tied = sum(row[0] == rank for row in ranks)
        second = min((row for row in ranks if row[0] != rank), default=None)
        return [rank, chosen, scores, tied, None if second is None else second[:2]]

    if not choices:
        return None
    main = solve(-1)
    audits = [solve(i) for i in range(len(panels))]
    if len({row[1] for row in [main, *audits]}) < 2:
        return None
    return (
        {"strengths": strengths, "links": rivals, "caps": constraints, "scenarios": panels},
        {"all": main, "without": audits},
    )


_RANKING = """Select five workers from the listed rows [active_gain,
reassigned_gain,trade]. Cover all three trades. At most two workers from
each caps list can be selected. Workers listed in a scenario are reassigned
in that scenario, and earn reassigned_gain. Others earn active_gain.
For every link [a,b,value], add value exactly if both endpoints were selected
and both are active in that scenario. Values can be negative.

Rank a team by [-minimum scenario score,-sum of scenario scores] ascending,
then lexicographically smallest sorted team. For every panel output
[rank,first_team,all_four_scores,ties,next]. Ties count all teams with the
same rank as first_team before lexicographic ties. Next is [rank,team] for
the highest-ranked team with a strictly worse two-number rank, or null.
All_four_scores are always the full unfiltered scores of first_team.
Return all (all four scenarios in scope) and without (one panel for each
single omitted scenario, in scenario index order)."""


def generate(seed):
    tasks = []
    families = [
        (_induction, "Adaptive experiment after corrupted grid observations", _INDUCTION),
        (_shared_kits, "Common equipment reserves under interacting failures", _KITS),
        (_subset_audits, "Audit withdrawals and optimal-set sensitivity", _AUDITS),
        (_schedule, "Scheduling under indistinguishable delays", _SCHEDULE),
        (_ranking, "Robust teams and ranked scenario exclusions", _RANKING),
    ]
    for family, (draw, title, rules) in enumerate(families):
        for index in range(4):
            identifier = f"R{4*family+index+1:02d}"
            rng = seeded(seed, identifier)
            for _ in range(30):
                item = draw(rng, index)
                if item is not None:
                    break
            else:
                raise ValueError(f"No nondegenerate reasoning case for {identifier}/{seed}")
            data, answer = item
            tasks.append(
                structured(
                    identifier,
                    "reasoning",
                    seed,
                    title,
                    draw.__name__[1:],
                    rules,
                    data,
                    answer,
                    max_tokens=17000,
                    timeout=720,
                )
            )
    return tasks
