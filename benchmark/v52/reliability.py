"""Partial identification over bounded joint tables and revised audits."""

from itertools import product

from benchmark.v5.reliability import grade, reference
from benchmark.v52.common import compact, seeded


def _feature(rule, index, overlap):
    kind, weights, centers = rule
    value = abs(overlap - centers[index]) if kind == "centred" else overlap
    return weights[index] * value


def _oracle(cohorts, audits, query):
    ranges = [range(max(0, left + right - size), min(left, right) + 1) for size, left, right in cohorts]
    midpoint = len(ranges) // 2

    def halves(start, end):
        features = [audit[0] for audit in audits] + [query]
        columns = [
            [tuple(_feature(rule, index, overlap) for rule in features) for overlap in ranges[index]]
            for index in range(start, end)
        ]
        for row in product(*columns):
            *key, target = map(sum, zip(*row))
            yield tuple(key), target

    right = {}
    for key, target in halves(midpoint, len(ranges)):
        bucket = right.get(key)
        if bucket is None:
            right[key] = [1, target, target]
        else:
            bucket[0] += 1
            bucket[1] = min(bucket[1], target)
            bucket[2] = max(bucket[2], target)

    rhs = [audit[1] for audit in audits]
    count, low, high = 0, None, None
    for signature, target in halves(0, midpoint):
        bucket = right.get(tuple(total - value for total, value in zip(rhs, signature)))
        if bucket:
            count += bucket[0]
            smallest, largest = target + bucket[1], target + bucket[2]
            low = smallest if low is None else min(low, smallest)
            high = largest if high is None else max(high, largest)
    if count == 0:
        return {
            "answer": None,
            "status": "impossible",
            "evidence": {"reason": "no_bounded_integer"},
            "answerability_target": 0,
        }
    solved = low == high
    return {
        "answer": low if solved else None,
        "status": "solved" if solved else "insufficient_data",
        "evidence": {"worlds": count, "q_min": low, "q_max": high},
        "answerability_target": int(solved),
    }


_RULES = """Each cohort gives [size, left_outcome_count, right_outcome_count] for
the SAME units measured twice. Let x[i] be the unobserved integer joint
positive count. Its two-by-two table contains x[i], left-x[i], right-x[i],
size-left-right+x[i]. Every cell must be nonnegative. Count distinct vectors
of joint tables, without permutation or likelihood weights.

Each feature is [kind, weights, centers]. For raw it is sum(weights[i]*x[i]).
For centred it is sum(weights[i]*abs(x[i]-centers[i])). An audit imposes
equality of a feature to its integer rhs. Calculate Q using query as the
feature. Original uses every audit in audits. Appeal removes only the audits
at the zero-based withdrawn indices and adds the appeals rows. Each audit
row is [feature,rhs]. Solve each panel independently, taking all remaining
audits as exact; no preference by input order. For each panel determine the
exact number of feasible vectors and extreme values of Q.

Return exactly {"original":panel,"appeal":panel}. Each panel uses keys
"answer", "status", "confidence", "evidence". Status is "solved" if there is at
least one feasible vector and all agree on Q; return Q as answer. Use
"insufficient_data" if Q varies, or "impossible" if there are no feasible
vectors. Both use a null answer. Evidence is {"worlds":integer,"q_min":integer,
"q_max":integer} when feasible, and {"reason":"no_bounded_integer"} otherwise.
Confidence is a number in [0,1] for whether Q has a unique feasible answer."""


def _instance(rng, index, original_status, appeal_status):
    size = 10 + index % 2
    cohorts, planted, centers = [], [], []
    for _ in range(size):
        total = rng.randrange(12, 19)
        left = rng.randrange(3, total - 2)
        right = rng.randrange(3, total - 2)
        cohorts.append([total, left, right])
        lower, upper = max(0, left + right - total), min(left, right)
        planted.append(rng.randint(lower, upper))
        centers.append(rng.randint(lower, upper))

    def measure(kind, low, high):
        return [kind, rng.choices(range(low, high), k=size), list(centers)]

    def audit(rule):
        return [rule, sum(_feature(rule, i, overlap) for i, overlap in enumerate(planted))]

    def extra(status):
        if status == "solved":
            return audit(query)
        rule, exact = audit(measure("centred", 1, 4))
        if status == "impossible":
            # Use a distinct audit with an attainable range around its RHS.
            # Feasibility still depends on the other constraints.
            exact += rng.choice((-12, -9, 9, 12))
        return [rule, exact]

    query = measure("raw" if index % 2 else "centred", 1, 7)
    shared = [audit(measure("raw", -2, 4)), audit(measure("centred", -2, 4))]
    changed = rng.randrange(3)
    original = list(shared)
    original.insert(changed, extra(original_status))
    return {
        "cohorts": cohorts,
        "audits": original,
        "withdrawn": [changed],
        "appeals": [extra(appeal_status)],
        "query": query,
    }


def _evaluate(data):
    cohorts, query = data["cohorts"], data["query"]
    original = data["audits"]
    appeal = [row for i, row in enumerate(original) if i not in data["withdrawn"]] + data["appeals"]
    return {"original": _oracle(cohorts, original, query), "appeal": _oracle(cohorts, appeal, query)}


def generate(seed):
    tasks = []
    solved, ambiguous, impossible = "solved", "insufficient_data", "impossible"
    pairs = (
        [(solved, ambiguous)] * 2
        + [(ambiguous, solved)] * 2
        + [
            (ambiguous, ambiguous),
            (solved, solved),
            (impossible, ambiguous),
            (ambiguous, impossible),
            (impossible, solved),
            (solved, impossible),
        ]
    )
    seeded(seed, "F", "status_pairs").shuffle(pairs)
    for index, (original, appeal) in enumerate(pairs):
        identifier = f"F{index+1:02d}"
        rng = seeded(seed, identifier)
        for _ in range(120):
            data = _instance(rng, index, original, appeal)
            panels = _evaluate(data)
            if (panels["original"]["status"], panels["appeal"]["status"]) != (original, appeal):
                continue
            if all(panel["status"] == impossible or panel["evidence"]["worlds"] > 1 for panel in panels.values()):
                break
        else:
            raise ValueError(f"No nondegenerate audit panels for {identifier}/{seed}")
        title = "Bounded cohort tables after cross-audit replacement"
        tasks.append(
            {
                "id": identifier,
                "category": "reliability",
                "version": "5.2",
                "seed": seed,
                "title": title,
                "difficulty": "expert",
                "prompt": title + "\n\n" + _RULES + "\n\nInput (JSON)\n" + compact(data),
                "max_tokens": 15000,
                "timeout": 720,
                "metadata": {"task_type": "full_frontier", "family": "independent_nonlinear_audit_panels"},
                "_panels": panels,
            }
        )
    return tasks
