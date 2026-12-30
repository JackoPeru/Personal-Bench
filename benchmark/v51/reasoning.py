"""Five different reasoning engines for stand-alone public puzzles."""

from fractions import Fraction
from functools import lru_cache
from itertools import combinations
import json
import random

from benchmark import reasoning as schema


def _fraction(value):
    value = Fraction(value)
    return f"{value.numerator}/{value.denominator}"


_INSPECTION = """A finite set of worlds is listed. Each world row is
[prior_weight, outcomes, terminal_losses]. Outcomes are a bit string indexed
by test ID. Terminal losses are indexed by action ID. The true world stays
fixed. Before choosing one action, you can adaptively buy tests subject to
budget. Each test can be used once. You pay its fee and learn the bit in the
true world. A test is allowed only if both outcomes are possible among the
worlds consistent with observations so far. The fee is paid on that branch,
and the remaining branch budget is reduced by the fee. Stopping is always
allowed. At each node independently minimize the objective below. For an
expected value, branches use posterior probabilities proportional to their
total prior weights. For a worst case take the maximum of the two descendant
values and add the fee. Regret for a terminal action is its loss minus the
minimum action loss in the same world. Fees count in full under all criteria.

Break ties between stopping actions by smaller action ID. A tied stop is
preferred over a test. Between tied tests choose the smaller ID. After
selecting the test, use the same local rule recursively in the 0 and 1
branches. Return an object with value (an exact fraction string p/q in
lowest terms), policy (["act",action_id] or ["test",test_id,policy0,policy1]),
and alternatives (an object mapping every root option to its exact value).
Root option keys are A0, A1, ... for actions and T0, T1, ... for allowed
tests, followed by their decimal ID. For a root test use its optimal
continuation. Include every root action and affordable informative test."""


def _inspection_attempt(rng, index):
    count, tests, acts = 10 + index, 6 + index % 2, 4
    budget = 5 + index % 2
    worlds = []
    for i in range(count):
        preferred = i % acts
        bits = [preferred // 2, int(preferred == 1), int(preferred == 3)]
        bits += [rng.randrange(2) for _ in range(tests - len(bits))]
        if rng.random() < .18:
            flipped = rng.randrange(3)
            bits[flipped] ^= 1
        losses = [rng.randrange(0, 3) if j == preferred else rng.randrange(8, 24) for j in range(acts)]
        worlds.append([rng.randrange(1, 8), "".join(map(str, bits)), losses])
    rng.shuffle(worlds)
    fees = [1, 1, 1] + rng.choices((1, 2, 3), k=tests - 3)
    expectation, regret = index % 2 == 0, index >= 2
    goal = ("expected" if expectation else "worst-case") + (" regret" if regret else " loss")

    def options(visible, available, remaining):
        weights = [worlds[i][0] for i in visible]
        for action in range(acts):
            losses = [worlds[i][2][action] - (min(worlds[i][2]) if regret else 0) for i in visible]
            value = (Fraction(sum(w * loss for w, loss in zip(weights, losses)), sum(weights))
                     if expectation else max(losses))
            yield value, 0, action, ["act", action]
        for test in available:
            if fees[test] > remaining:
                continue
            zero = tuple(i for i in visible if worlds[i][1][test] == "0")
            one = tuple(i for i in visible if worlds[i][1][test] == "1")
            if not zero or not one:
                continue
            subsequent = tuple(x for x in available if x != test)
            low = optimum(zero, subsequent, remaining - fees[test])
            high = optimum(one, subsequent, remaining - fees[test])
            if expectation:
                w0 = sum(worlds[i][0] for i in zero)
                w1 = sum(worlds[i][0] for i in one)
                combined = (low[0] * w0 + high[0] * w1) / (w0 + w1)
            else:
                combined = max(low[0], high[0])
            yield fees[test] + combined, 1, test, ["test", test, low[3], high[3]]

    @lru_cache(None)
    def optimum(visible, available, remaining):
        return min(options(visible, available, remaining))

    start = tuple(range(count)), tuple(range(tests)), budget
    value, _, _, policy = optimum(*start)
    alternatives = {f"{'T' if method else 'A'}{idx}": _fraction(cost)
                    for cost, method, idx, _ in options(*start)}
    return (f"Adaptive inspection with {goal}", _INSPECTION + f" Objective: {goal}.",
            {"worlds": worlds, "fees": fees, "budget": budget},
            {"value": _fraction(value), "policy": policy, "alternatives": alternatives})


def _inspection(rng, index):
    # Exclude cases where an immediate stop or a single fixed next test
    # would make adaptive policy search incidental to the task.
    for _ in range(80):
        case = _inspection_attempt(rng, index)
        policy = case[3]["policy"]
        if policy[0] == "test":
            left, right = policy[2:]
            if "test" in (left[0], right[0]) and left[:2] != right[:2]:
                return case
    raise RuntimeError("Could not generate an adaptive inspection")


_ROUTE = """A shipment starts at node 0 with stock and a shield allowance.
Roads each carry [source,target,normal_spend,surge_spend,reward,shield_discount].
They advance to a higher-numbered node. At each node first choose a road and
whether to spend a shield on it (0 or 1). The road must be affordable in
clear weather before any optional shield discount. The weather player then
chooses clear (0) or surge (1). Surge uses one unit of the weather allowance.
The weather player need not spend any remaining allowance. Actual stock
spent is normal_spend plus surge_spend if surged, minus the shield_discount
if shielded, floored at zero. If stock would become negative, the route
ends with failure. After a successful road, collect the road reward and
increase stock by refill[target], capped at capacity. Refill happens only
on arrival. Once the final node is reached, the route ends. A node with no
legal road also ends with failure. Failure contributes -100 future value.
Success contributes terminal_bonus times the remaining stock. Accumulated
road rewards count at the final result.

The planner maximizes guaranteed total utility. The weather player minimizes
it, both adapting to the full state and optimizing recursively. For planner
ties use the smaller road index in the input, then prefer no shield. For
weather ties prefer clear. Return value and trace under these tie rules.
trace lists [road_id,shield_flag,surge_flag,stock_after_arrival], using null
stock if that road failed. Also return without_shields, an object with value
and trace obtained after setting initial shields to zero. End a trace when
the shipment ends, including the failed road if one was attempted."""


def _route_game(rng, index):
    n = 9 + index
    capacity = rng.randrange(8, 13)
    initial = rng.randrange(5, capacity + 1)
    storm = 2 + index % 2
    shields = 1 + index // 2
    terminal_bonus = index
    refill = [rng.randrange(0, 5) for _ in range(n)]
    roads = [(a, b, rng.randrange(1, 7), rng.randrange(0, 5),
              rng.randrange(-4, 15), rng.randrange(1, 6))
             for a in range(n-1) for b in range(a+1, n) if b == a+1 or rng.random() < .52]
    rng.shuffle(roads)

    @lru_cache(None)
    def game(node, stock, shield_count, weather):
        if node == n - 1:
            return stock * terminal_bonus, ()
        ranked = []
        for i, (start, end, toll, added, reward, difference) in enumerate(roads):
            if start != node or toll > stock:
                continue
            for shield in range(min(shield_count, 1) + 1):
                candidates = []
                for bad in range(min(weather, 1) + 1):
                    spend = max(0, toll + bad * added - shield * difference)
                    if stock < spend:
                        candidates.append((-100, bad, None, ()))
                    else:
                        left = min(capacity, stock - spend + refill[end])
                        value, tail = game(end, left, shield_count-shield, weather-bad)
                        candidates.append((reward + value, bad, left, tail))
                value, bad, left, tail = min(candidates)
                ranked.append((-value, i, shield, bad, left, tail))
        if not ranked:
            return -100, ()
        loss, i, shield, bad, left, tail = min(ranked)
        return -loss, ((i, shield, bad, left),) + tail

    with_shields, route = game(0, initial, shields, storm)
    plain, no_shield = game(0, initial, 0, storm)
    return ("Adversarial shipment with limited recovery resources", _ROUTE,
            {"roads": roads, "refill": refill, "nodes": n, "capacity": capacity, "stock": initial,
             "shields": shields, "weather_allowance": storm, "terminal_bonus": terminal_bonus},
            {"value": with_shields, "trace": route, "without_shields": {"value": plain, "trace": no_shield}})


_CAUSAL = """The table contains possible latent worlds. Each row is
[weight, treated, enrollment_mask, scores, reference_signal].
Weight is an unnormalized frequency. treated is the observed action t in
{0,1}. enrollment_mask is a pair of bits [e0,e1] telling whether this world
is observable after intervention t=0 or t=1. scores is [y0,y1], the potential
outcome under both interventions on the SAME world. Outcomes are integers.
reference_signal is a bit measured before the intervention. A readout may
report the signal incorrectly. In each world its reporting probabilities
are given by likelihood[reference_signal][report], an integer weight out
of 10. Only enrolled observations under their actual action are available
for the observational comparison.

Return these fields as reduced fraction strings p/q including /1.
observed_difference is the weighted mean observed score of enrolled
treated=1 worlds minus that of enrolled treated=0 worlds.
population_effect is the weighted mean of y1-y0 over ALL worlds.
post_selection_difference is the mean y1 conditioning on e1=1 minus the
mean y0 conditioning on e0=1, both before applying observational treatment.
flipped is P(y1 > y0 and e1 != e0 | report=focus). To compute this use all
worlds and the listed noisy readout probabilities, without enrollment
filtering. For policy, choose a separate action for each possible report,
maximizing expected score minus action_cost when the action is 1. This
policy affects everybody, including unenrolled people. Tie toward action 0.
Return policy as an array of the chosen actions for report 0 then 1.
policy_value is the population expected net score of that policy, including
the readout randomness. best_fixed_value is the largest expected net score
of the two interventions chosen before any report. No rounding."""


def _causal(rng, index):
    likelihood = [[rng.randrange(6, 10), 0], [rng.randrange(1, 5), 0]]
    for row in likelihood:
        row[1] = 10 - row[0]
    cost = rng.randrange(0, 4)
    focus = index % 2
    worlds = []
    for i in range(14 + index):
        seen = rng.randrange(2)
        treated = rng.choice((0, seen, seen, 1))
        if i < 2:
            treated = i
        enroll = rng.choices((0, 1, 1), k=2) if i >= 2 else [1, 1]
        baseline = rng.randrange(0, 14) + 5 * seen
        treatment_effect = rng.randrange(-6, 7) + (4 if seen else -3)
        worlds.append([rng.randrange(1, 10), treated, enroll, [baseline, baseline+treatment_effect], seen])

    def mean(rows, value):
        return Fraction(sum(row[0]*value(row) for row in rows), sum(row[0] for row in rows))

    observed = [mean([row for row in worlds if row[1] == t and row[2][t]], lambda row: row[3][t])
                for t in (0, 1)]
    selected = [mean([row for row in worlds if row[2][t]], lambda row: row[3][t]) for t in (0, 1)]
    effect = mean(worlds, lambda row: row[3][1] - row[3][0])
    joint = [0, 0]
    utility = [[0, 0], [0, 0]]
    flipped = 0
    for weight, _, enroll, scores, signal in worlds:
        for report, multiplier in enumerate(likelihood[signal]):
            mass = weight * multiplier
            joint[report] += mass
            for action, score in enumerate(scores):
                utility[report][action] += mass * (score - action * cost)
            if report == focus and scores[1] > scores[0] and enroll[0] != enroll[1]:
                flipped += mass
    expected = {"observed_difference": _fraction(observed[1]-observed[0]),
                "population_effect": _fraction(effect),
                "post_selection_difference": _fraction(selected[1]-selected[0]),
                "flipped": _fraction(Fraction(flipped, joint[focus])),
                "policy": [int(row[1] > row[0]) for row in utility],
                "policy_value": _fraction(Fraction(sum(max(row) for row in utility), sum(joint))),
                "best_fixed_value": _fraction(Fraction(max(map(sum, zip(*utility))), sum(joint)))}
    return ("Selection bias and policy under a noisy measurement", _CAUSAL,
            {"worlds": worlds, "likelihood": likelihood, "action_cost": cost, "focus": focus}, expected)


_ELECTION = """Each ballot type is [revision_group, weight, ranking] with
a ranking string from highest to lowest preference. A voter can rank a
strict subset of candidates. A plan selects exactly two active candidates
as reserves. Remove them before voting. For each audit group, independently
discard every ballot of that group, then run instant runoff. At each round
a ballot's entire weight goes to its highest surviving candidate, or is
exhausted. Stop as soon as one candidate has strictly more than half of
active weight or only one candidate survives. Otherwise eliminate the
candidate with fewest votes, breaking a tie by eliminating the
alphabetically largest tied candidate. If the total weight is zero the
same rule eliminates candidates until one remains. For every group the
plan's result is [winner, final_margin, elimination_order] with margin equal
to the winner's final tally minus the largest tally of any remaining rival
(or zero if none). elimination_order is the string of actually eliminated
candidates, excluding reserves.

Choose a plan by maximizing its number of priority-candidate wins across
all audit groups. Among ties maximize the smallest final margin across
audits in which the priority candidate wins, treating no wins as -1.
Next maximize the sum, over all audits, of signed final margins, positive
for priority wins and negative otherwise. Finally choose the smallest
alphabetically sorted reserve string. Return reserves (a two-character
string), score (the three numbers just described), audits (results of the
selected plan in audit_groups order), and runner_up (the reserve string
of the second-ranked plan). The priority candidate may not be a reserve."""


def _election(rng, index):
    from collections import Counter

    members = "ABCDEFGH"[:7+index%2]
    groups = list(range(5 + index % 2))
    priority = rng.choice(members)
    ballots = [[rng.choice(groups), rng.randrange(1, 15),
                "".join(rng.sample(list(members), rng.randrange(2, len(members)+1)))]
               for _ in range(26+3*index)]
    rng.shuffle(groups)

    def evaluate(excluded, withdrawn):
        active = set(members) - set(excluded)
        eliminated = []
        while True:
            votes = Counter({candidate: 0 for candidate in active})
            for group, weight, ballot in ballots:
                if group == withdrawn:
                    continue
                chosen = next((candidate for candidate in ballot if candidate in active), None)
                if chosen is not None:
                    votes[chosen] += weight
            best = max(votes, key=lambda x: (votes[x], x))
            if len(active) == 1 or 2 * votes[best] > sum(votes.values()):
                runner = max((value for candidate, value in votes.items() if candidate != best), default=0)
                return [best, votes[best] - runner, "".join(eliminated)]
            worst_votes = min(votes.values())
            worst = max(candidate for candidate in votes if votes[candidate] == worst_votes)
            active.remove(worst)
            eliminated.append(worst)

    plans = []
    for candidates in combinations([x for x in members if x != priority], 2):
        excluded = "".join(candidates)
        audits = [evaluate(excluded, group) for group in groups]
        margins = [margin for winner, margin, _ in audits if winner == priority]
        net = sum(margin if winner == priority else -margin for winner, margin, _ in audits)
        score = (len(margins), min(margins, default=-1), net)
        plans.append((tuple(-x for x in score), excluded, score, audits))
    plans.sort()
    _, winner, score, audits = plans[0]
    return ("Robust runoff with group-specific ballot withdrawal", _ELECTION,
            {"candidates": members, "priority": priority, "ballots": ballots, "audit_groups": groups},
            {"reserves": winner, "score": score, "audits": audits, "runner_up": plans[1][1]})


_DIAGNOSIS = """The bits in a word describe n binary switches, written from
index 0 at the left. Of the words satisfying all hard constraints, choose
all that attain the minimum weighted cost of disagreements with observations.
Group names in observations indicate shared authority. Each observation row
is [group, weight, indices, min, max]. It expects the number of enabled
switches at indices to be in the inclusive interval [min,max]. Within a
group, the cost is the largest weight among violated observations in that
group, or 0 if all are satisfied. Add costs across groups. Hard constraints
are exact total ones (ones), forbidden ordered pairs [i,j] which prohibit
bit i=1 with bit j=0, and a list quotas of [indices,min,max] requiring the
sum of those bits to be in range.

Return minimum_cost, world_count and first_world (the lexicographically
first bit string among minima). Then choose exactly two distinct probes
from the list. A probe row [indices,offset] returns (sum of those bits +
offset) modulo 3. Use their joint readings to partition ONLY the minimum
worlds into nine buckets, including the empty ones. Choose the pair
minimizing the largest bucket, then minimizing the sum of squared bucket
sizes, then choosing the smaller zero-based index pair lexicographically.
Return probes and buckets. Order the nine bucket sizes by the first
probe's reading 0,1,2 then the second's reading 0,1,2. Finally return
disable_group_cost, the minimum disagreement cost across ALL hard-feasible
worlds after omitting the named disabled_group's observations. The new
minimum need not be attained by one of the original minimum worlds."""


def _diagnosis(rng, index):
    n = 12 + index
    ones = n // 2
    planted = set(rng.sample(range(n), ones))
    latent = set(rng.sample(sorted(planted), 2) + rng.sample(sorted(set(range(n)) - planted), 3))
    observed_bits = sorted(set(range(n)) - latent)
    pairs = []
    for _ in range(6 + index):
        a, b = rng.sample(observed_bits, 2)
        if a not in planted or b in planted:
            pairs.append([a, b])
    quotas = [[sorted(latent), 2, 2]]
    for _ in range(5 + index):
        subset = rng.sample(observed_bits, rng.randrange(3, 7))
        if rng.random() < .4:
            subset = sorted(set(subset) | latent)
        else:
            subset.sort()
        total = len(planted.intersection(subset))
        quotas.append([subset, max(0, total - 1), min(len(subset), total + 1)])
    obs = []
    groups = ["north", "east", "south", "west", "central"]
    for _ in range(16 + index * 2):
        subset = rng.sample(observed_bits, rng.randrange(2, 7))
        if rng.random() < .3:
            subset = sorted(set(subset) | latent)
        else:
            subset.sort()
        lower = rng.randrange(len(subset)+1)
        obs.append([rng.choice(groups), rng.randrange(1, 8), subset, lower,
                    min(len(subset), lower+rng.randrange(0, 3))])
    probes = [[sorted(rng.sample(range(n), rng.randrange(3, 8))), rng.randrange(3)]
              for _ in range(10 + index)]
    disabled = rng.choice(groups)
    masks = [(sum(1 << i for i in bits), lo, hi) for bits, lo, hi in quotas]
    observed = [(group, w, sum(1 << i for i in bits), lo, hi) for group, w, bits, lo, hi in obs]
    best, changed = float("inf"), float("inf")
    minima = []
    for enabled in combinations(range(n), ones):
        mask = sum(1 << i for i in enabled)
        if any((mask >> u & 1) and not (mask >> v & 1) for u, v in pairs):
            continue
        if any(not lo <= (mask & sub).bit_count() <= hi for sub, lo, hi in masks):
            continue
        losses = {}
        for group, weight, sub, lo, hi in observed:
            if not lo <= (mask & sub).bit_count() <= hi:
                losses[group] = max(weight, losses.get(group, 0))
        cost = sum(losses.values())
        changed = min(changed, cost - losses.get(disabled, 0))
        if cost < best:
            best, minima = cost, [mask]
        elif cost == best:
            minima.append(mask)
    ranked = []
    for i, j in combinations(range(len(probes)), 2):
        first, second = (sum(1 << u for u in probes[idx][0]) for idx in (i, j))
        bins = [0] * 9
        for world in minima:
            a = ((first & world).bit_count() + probes[i][1]) % 3
            b = ((second & world).bit_count() + probes[j][1]) % 3
            bins[3*a+b] += 1
        ranked.append((max(bins), sum(x*x for x in bins), [i, j], bins))
    _, _, selection, buckets = min(ranked)
    first = min("".join(str(mask >> i & 1) for i in range(n)) for mask in minima)
    return ("Contradictory provenance and pairwise experimental design", _DIAGNOSIS,
            {"n": n, "ones": ones, "forbidden": pairs, "quotas": quotas, "observations": obs,
             "probes": probes, "disabled_group": disabled},
            {"minimum_cost": best, "world_count": len(minima), "first_world": first,
             "probes": selection, "buckets": buckets, "disable_group_cost": changed})


_BUILDERS = (_inspection, _route_game, _causal, _election, _diagnosis)


def generate(seed):
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    cases = []
    for group, build in enumerate(_BUILDERS):
        for variant in range(4):
            identifier = f"R{group*4+variant+1:02d}"
            rng = random.Random(f"NOEMA/v5.1/{identifier}/{seed}")
            title, instruction, instance, answer = build(rng, variant)
            prompt = (f"{title}\n\n{instruction}\n\nInput (JSON)\n"
                      + json.dumps(instance, ensure_ascii=False, separators=(",", ":"))
                      + '\n\nReturn only one JSON object with the key "answer". '
                      + "Include all requested fields in its value. Use the indices in the provided arrays.")
            cases.append({"id": identifier, "title": title, "category": "reasoning",
                          "difficulty": "expert", "version": "5.1", "seed": seed,
                          "prompt": prompt, "max_tokens": 7150, "timeout": 300,
                          "metadata": {"task_type": "exact_decision", "family": build.__name__[1:],
                                       "response_format": "json_answer", "requires_external_data": False},
                          "_answer": json.loads(json.dumps(answer))})
    return cases


reference = schema.reference


def grade(case, response):
    return schema.grade(case, response)
