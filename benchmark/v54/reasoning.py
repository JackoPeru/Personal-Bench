"""Combinatorial decisions with shared quotas, imperfect observations and regret."""

from collections import Counter
from functools import lru_cache
from itertools import combinations, product

from benchmark.frontier import reasoning as grids
from benchmark.v54.common import grade, reference, seeded, structured


def _experiments(rng, index):
    data, baseline = grids._induction(rng.getrandbits(63), index % 4)
    feasible = grids._programs(data["examples"])
    board = tuple(map(int, data["query_board"]))
    cells = data["probe_cells"]
    outcomes = [grids._apply(sequence, board) for sequence, _ in feasible]
    fees = rng.choices(range(1, 4), k=len(cells))
    fragile = set(rng.sample(range(len(cells)), 5))
    budget = 5 + index % 2
    all_worlds = (1 << len(outcomes)) - 1
    masks = [
        [sum(1 << i for i, row in enumerate(outcomes) if row[cell] == color) for color in range(4)]
        for cell in cells
    ]

    @lru_cache(maxsize=None)
    def plan(honest, spent, used, left, steps):
        choices = [((honest | spent).bit_count(), -1, {})]
        if steps:
            for probe, fee in enumerate(fees):
                if used >> probe & 1 or fee > left:
                    continue
                children = {}
                for seen, exact in enumerate(masks[probe]):
                    mismatch = masks[probe][(seen - 1) % 4] if probe in fragile else 0
                    a, b = honest & exact, (spent & exact) | (honest & mismatch)
                    if a or b:
                        children[str(seen)] = plan(a, b, used | (1 << probe), left - fee, steps - 1)
                worst = max(value[0] for value in children.values())
                choices.append((worst, probe, children))
        return min(choices, key=lambda row: row[:2])

    worst, probe, children = plan(all_worlds, 0, 0, budget, 3)
    plan.cache_clear()
    if probe < 0:
        return None

    def tree(value):
        bound, action, branches = value
        return (
            ["stop", bound] if action < 0 else [cells[action], {key: tree(node) for key, node in branches.items()}]
        )

    data.update(fees=fees, fragile=[cells[i] for i in sorted(fragile)], budget=budget)
    return data, {
        "programs": {"count": baseline["count"], "first": baseline["first"], "mismatch": baseline["mismatch"]},
        "risk": worst,
        "tree": tree((worst, probe, children)),
    }


_OBSERVATIONS = grids._INDUCTION_RULES.split("Apply every consistent program to query_board.")[0]
_EXPERIMENTS = _OBSERVATIONS + """
Apply every consistent program to query_board. At most three listed probe
cells can be read, one at a time without repeating a cell. Pay fees in
probe_cells order, with budget applying on every path. Independently of
the corrupted example observation, one reading from a fragile probe
can display (true + 1) mod 4 instead of its true color. At most one such
change per path. Every other observation is truthful.
Minimize the largest number of distinct consistent programs remaining
possible at any leaf. At every history solve this same minimax subproblem
on its remaining budget and number of probes. On ties prefer stopping,
then the smaller cell ID. Track whether each possible program has already
used its possible display error. Count each program once at a leaf.

Return programs={count,first,mismatch}; first is the lexicographically
first consistent program and mismatch is [example_index,cell_index] where
it disagrees. Also return risk (the root minimax value) and tree. Encode a
leaf ["stop",remaining_count] and a probe [cell_index,{"seen_color":tree,...}],
with exactly the possible displayed colors as string keys. All indices
start at 0. Commands:
""" + "\n".join(f"{i}. {rule}" for i, rule in enumerate(grids._COMMANDS))


def _dispatch(rng, index):
    n = 10 + index % 2
    prices = rng.choices(range(1, 7), k=n)
    activation = rng.choices([1, 2, 2, 2, 3], k=n)
    banned_pairs = set(rng.sample(list(combinations(range(n), 2)), 8))
    level = [rng.choices(range(-5, 15), k=n) for _ in range(4)]
    disabled = [sorted(rng.sample(range(n), 3)) for _ in range(4)]
    synergy = {pair: rng.randrange(-8, 12) for pair in rng.sample(list(combinations(range(n), 2)), 15)}
    budget = 19 + index % 2
    ranked = []
    relaxed = []
    for held in combinations(range(n), 5):
        cost = sum(prices[i] for i in held)
        if cost > budget:
            continue
        options = []
        for k, vetoed in enumerate(disabled):
            options.append(
                [
                    (a, b, level[k][a] + level[k][b] + synergy.get((a, b), 0))
                    for a, b in combinations([i for i in held if i not in vetoed], 2)
                    if (a, b) not in banned_pairs
                ]
            )
        if all(options):
            scores = [max(value for _, _, value in branch) for branch in options]
            relaxed.append((-min(scores), -sum(scores), cost))
        best = None
        for choices in product(*options):
            uses = Counter(i for a, b, _ in choices for i in (a, b))
            if any(used > activation[i] for i, used in uses.items()):
                continue
            values = [row[2] for row in choices]
            rank = (-min(values), -sum(values), cost)
            key = rank, tuple((a, b) for a, b, _ in choices), values
            if best is None or key < best:
                best = key
        if best is not None:
            ranked.append((best[0], held, best[1], best[2]))
    if len(ranked) < 2:
        return None
    rank, held, assign, values = min(ranked)
    if min(relaxed) >= rank:
        return None
    excludes = [i for i in held if any(i not in row[1] for row in ranked)]
    if not excludes:
        return None
    ban = rng.choice(excludes)
    fallback = min(row for row in ranked if ban not in row[1])
    return (
        {
            "prices": prices,
            "activation": activation,
            "banned_pairs": sorted(banned_pairs),
            "scores": level,
            "disabled": disabled,
            "synergy": [[*pair, bonus] for pair, bonus in sorted(synergy.items())],
            "budget": budget,
            "ban": ban,
        },
        {
            "pool": held,
            "rank": rank,
            "allocation": assign,
            "scores": values,
            "tied_pools": sum(row[0] == rank for row in ranked),
            "fallback": {"rank": fallback[0], "pool": fallback[1], "allocation": fallback[2]},
        },
    )


_DISPATCH = """Purchase exactly five parts within budget. For every scenario
choose exactly two purchased, non-disabled parts. Never use a banned pair
together. A part can appear in at most activation[i] of the four selected
pairs, across the entire contingent plan. This restriction applies even
though the scenarios are mutually exclusive. You must make all four pair
assignments jointly. Scenario k earns scores[k][a]+scores[k][b] plus the
pair's synergy if listed. All items are zero-based, and every pair is sorted.
Minimize [-minimum scenario score,-sum of scenario scores,purchase cost].
Use the sorted pool of purchased part IDs, then the four pairs in scenario
order, to break ties lexicographically. Return pool, rank, allocation, scores
(the four scenario values of your plan), tied_pools (distinct optimal pools
before lexical tie-breaks), and fallback={rank,pool,allocation} recomputed
with ban forbidden from the pool. Activation limits are still enforced."""


def _portfolios(rng, index):
    n = 10 + index % 3
    costs = rng.choices(range(1, 7), k=n)
    same_class = [i % 3 for i in range(n)]
    weights = [rng.choices(range(-5, 15), k=n) for _ in range(4)]
    forbidden = [set(rng.sample(range(n), 3)) for _ in range(4)]
    fixed_limit = 18 + index
    teams = [
        (
            team,
            set(team),
            [
                None if set(team).intersection(closed) else sum(row[i] for i in team)
                for row, closed in zip(weights, forbidden)
            ],
        )
        for team in combinations(range(n), 3)
        if len({same_class[i] for i in team}) == 3
    ]

    def enumerate_allocations():
        for a, b in combinations(teams, 2):
            left, left_set, left_values = a
            right, right_set, right_values = b
            if len(left_set & right_set) != 1:
                continue
            fee = sum(costs[i] for i in left_set | right_set)
            if fee > fixed_limit:
                continue
            for active_left in combinations(range(4), 2):
                active = set(active_left)
                vals = [left_values[i] if i in active else right_values[i] for i in range(4)]
                if any(value is None for value in vals):
                    continue
                yield ((-min(vals), -sum(vals), fee), (left, right), active_left, vals)

    solutions = list(enumerate_allocations())
    if not solutions:
        return None
    rank, selected, call, values = min(solutions)
    alternatives = [row for row in solutions if row[0] != rank]
    if not alternatives:
        return None
    runner_up = min(alternatives)
    return (
        {
            "costs": costs,
            "trade": same_class,
            "scores": weights,
            "disabled": [sorted(x) for x in forbidden],
            "budget": fixed_limit,
        },
        {
            "rank": rank,
            "teams": selected,
            "uses_first": call,
            "values": values,
            "optimal_deployments": sum(row[0] == rank for row in solutions),
            "next": {"rank": runner_up[0], "teams": runner_up[1], "uses_first": runner_up[2]},
        },
    )


_PORTFOLIOS = """Reserve two different teams of three workers. Each team
must include all three trades, and the teams must share exactly one worker.
Pay each worker's cost only once across both teams. The teams are numbered
first and second by their sorted worker lists lexicographically.
Use one of these teams per listed scenario; use each exactly twice.
A team cannot operate when even one member is disabled for that scenario.
Score by summing scenario scores for the team actually used. Minimize
[-worst scenario score,-sum of all scenario scores,union purchase cost],
then the team pair and the sorted indices of the scenarios using the first
team, lexicographically. Return rank, teams, uses_first, all four scenario
values in values, and optimal_deployments (distinct pairs AND assignments
with the best rank). Return next={rank,teams,uses_first} for the first
deployment at a strictly worse three-number rank."""


def _schedule(rng, index):
    n = 10 + index
    jobs = [
        [
            rng.randrange(5),
            rng.randrange(10, 20),
            rng.randrange(1, 5),
            rng.randrange(3),
            rng.randrange(-3, 17),
            rng.randrange(1, 4),
            rng.sample(range(i), 1) if i and rng.random() < 0.27 else [],
        ]
        for i in range(n)
    ]
    setup = [rng.choices(range(3), k=3) for _ in range(3)]
    threats = [[rng.randrange(3), rng.randrange(1, 6)] for _ in range(4)]
    groups = [[0, 3], [1, 2]]
    deadline, fuel = 19, 13
    requirements = [sum(1 << p for p in job[-1]) for job in jobs]

    def step(state, index, worlds):
        used, clock, previous, remaining = state
        release, due, duration, kind, _, draw, _ = jobs[index]
        if used >> index & 1 or requirements[index] & ~used or draw > remaining:
            return None
        prep = setup[previous][kind] if previous >= 0 else 0
        ends = tuple(
            max(release, time + prep) + duration + (delay if affected == kind else 0)
            for time, (affected, delay) in zip(clock, worlds)
        )
        if max(ends) <= min(due, deadline):
            return used | (1 << index), ends, kind, remaining - draw

    @lru_cache(maxsize=None)
    def plan(state, indices):
        worlds = tuple(threats[i] for i in indices)
        options = [(0, max(state[1]), (), state[1])]
        for j in range(n):
            new = step(state, j, worlds)
            if new is not None:
                neg_gain, latest, order, ends = plan(new, indices)
                options.append((neg_gain - jobs[j][4], latest, (j,) + order, ends))
        return min(options)

    opening = (0, (0,), -1, fuel)
    nominal = ((-1, 0),)
    prefixes = []
    for a, b in product(range(n), repeat=2):
        first = step(opening, a, nominal)
        second = step(first, b, nominal) if first is not None else None
        if second is not None:
            prefixes.append(((a, b), second, jobs[a][4] + jobs[b][4]))
    if not prefixes:
        return None
    ideals = [max(value - plan(state, (i,))[0] for _, state, value in prefixes) for i in range(4)]
    ranked = []
    for prefix, (used, clock, prev, left), gain in prefixes:
        continuations = [plan((used, clock * len(group), prev, left), tuple(group)) for group in groups]
        regrets = [0] * 4
        for group, result in zip(groups, continuations):
            for i in group:
                regrets[i] = ideals[i] - (gain - result[0])
        rank = (max(regrets), sum(regrets), max(row[1] for row in continuations), prefix)
        ranked.append((rank, gain, continuations, regrets))
    plan.cache_clear()
    rank, gain, selected, regrets = min(ranked)
    if selected[0][2] == selected[1][2] or max(regrets) == 0:
        return None
    return (
        {"jobs": jobs, "setup": setup, "failures": threats, "reports": groups, "deadline": deadline, "fuel": fuel},
        {
            "ideals": ideals,
            "rank": rank[:3],
            "prefix": rank[3],
            "regrets": regrets,
            "reports": [[gain - neg, suffix, times] for neg, _, suffix, times in selected],
        },
    )


_SCHEDULE = """Schedule a common first TWO jobs using normal conditions.
A job is [release,deadline,normal_duration,kind,gain,fuel,prerequisite_indices].
Start at time 0 with all fuel. Do each job at most once and after its
prerequisites. Start at max(release, previous_finish + setup[previous_kind][kind]).
Skip setup for the first job. Deduct its fuel. Finish by both deadlines.
Later world [kind,delay] adds delay to ALL suffix jobs of that kind.
A report specifies the known set of possible worlds. The suffix must use
the same job sequence and be feasible in every world in that report.
Its start clocks inherit the common prefix. Calculate finish times
independently in each possible world. You may stop at any point.

For each world find its ideal total gain if you already knew the world
BEFORE choosing even the first two jobs. Its first two jobs still use
normal durations. These four ideals are independent upper bounds.
Now choose a common prefix. For each report maximize total gain (prefix
included), then minimize latest finish, then minimize lexicographic
suffix order. The regret in a world is its ideal minus the gain attained
by that world's report. Choose the root by minimizing [worst regret,
sum of four regrets,latest finish over all worlds], then prefix order.
Return ideals, rank, prefix, regrets in world order, and reports, each
[total_gain,suffix,finish_times_in_report_world_order]."""


def generate(seed):
    tasks = []
    families = [
        (_experiments, "Program recovery under a second, adaptive observation fault", _EXPERIMENTS),
        (_dispatch, "Contingent dispatch with globally rationed activations", _DISPATCH),
        (_portfolios, "Overlapping teams and constrained contingency assignment", _PORTFOLIOS),
        (_schedule, "Minimax regret with partial scheduling reports", _SCHEDULE),
    ]
    for family, (draw, title, rules) in enumerate(families):
        for index in range(5):
            identifier = f"R{5*family+index+1:02d}"
            rng = seeded(seed, identifier)
            for _ in range(40):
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
                    max_tokens=19000,
                    timeout=900,
                )
            )
    return tasks
