"""Partial identification of joint tables with unobserved subgroup margins."""

from itertools import product

from benchmark.v5.reliability import grade, reference
from benchmark.v53.common import compact, seeded


def _local(cohort):
    size, eligible, left_eligible, left_outside, right = cohort
    outside = size - eligible
    for right_eligible in range(max(0, right - outside), min(eligible, right) + 1):
        right_outside = right - right_eligible
        overlaps_a = range(
            max(0, left_eligible + right_eligible - eligible), min(left_eligible, right_eligible) + 1
        )
        overlaps_b = range(max(0, left_outside + right_outside - outside), min(left_outside, right_outside) + 1)
        for overlap_a, overlap_b in product(overlaps_a, overlaps_b):
            yield (
                overlap_a,
                overlap_b,
                right_eligible - overlap_a,
                right_outside - overlap_b,
                abs(overlap_a - overlap_b),
            )


def _projection(feature, local):
    return sum(a * b for a, b in zip(feature, local))


def _oracle(groups, audits, query):
    midpoint = len(groups) // 2

    def halves(start, end):
        features = [audit[0] for audit in audits] + [query]
        columns = [
            [tuple(_projection(rule[i], row) for rule in features) for row in groups[i]] for i in range(start, end)
        ]
        for row in product(*columns):
            *key, target = map(sum, zip(*row))
            yield tuple(key), target

    right = {}
    for key, target in halves(midpoint, len(groups)):
        bucket = right.get(key)
        if bucket is None:
            right[key] = [1, target, target]
        else:
            bucket[0] += 1
            bucket[1] = min(bucket[1], target)
            bucket[2] = max(bucket[2], target)

    rhs = [audit[1] for audit in audits]
    count, lo, hi = 0, None, None
    for key, target in halves(0, midpoint):
        bucket = right.get(tuple(total - value for total, value in zip(rhs, key)))
        if bucket:
            count += bucket[0]
            smallest, largest = target + bucket[1], target + bucket[2]
            lo = smallest if lo is None else min(lo, smallest)
            hi = largest if hi is None else max(hi, largest)
    if count == 0:
        return {
            "answer": None,
            "status": "impossible",
            "evidence": {"reason": "no_bounded_integer"},
            "answerability_target": 0,
        }
    solved = lo == hi
    return {
        "answer": lo if solved else None,
        "status": "solved" if solved else "insufficient_data",
        "evidence": {"worlds": count, "q_min": lo, "q_max": hi},
        "answerability_target": int(solved),
    }


_RULES = """Every cohort is [size,eligible_count,left_eligible_positives,
left_outside_positives,right_total_positives]. The SAME units are measured
under left and right conditions. Eligibility is fixed. The right total is
known, but its split between eligible and outside is hidden. In each
cohort recover both subgroup joint 2×2 tables. For a subgroup with size n,
left positives l, right positives r and joint positives x, its four
cells are x, l-x, r-x, n-l-r+x. All cells must be nonnegative integers.
Cohort tables are distinct by their counts, not by individual permutations.

For a pair of tables define five local features in order: joint positives
in eligible, joint positives in outside, right-only positives in eligible,
right-only positives in outside, and absolute difference between the two
joint-positive counts. A coefficient matrix has one five-integer row per
cohort. Its value is the sum of its products with those local feature
vectors. Every audit [matrix,rhs] requires this value to equal rhs.
Q is the value of the query matrix. Count the exact number of compatible
vectors of cohort tables and find the exact minimum and maximum of Q.

Original uses every audit in audits. Appeal removes only the rows at the
zero-based withdrawn indices and adds the appeals rows. Treat the two
panels independently. Return exactly {"original":panel,"appeal":panel}
with answer, status, confidence and evidence in each panel. Use solved
when Q is the same in a nonempty feasible set and give Q as answer.
Use insufficient_data (Q varies) or impossible (no feasible vectors) with
a null answer. Evidence is {"worlds":integer,"q_min":integer,"q_max":integer}
when feasible and {"reason":"no_bounded_integer"} when impossible.
Confidence is a number in [0,1] that Q has a unique feasible answer."""


def _data(rng, index, original_status, appeal_status):
    size = 7 + index % 2
    cohorts = []
    for _ in range(size):
        n = rng.randrange(6, 9)
        share = rng.randrange(2, n - 1)
        cohorts.append([n, share, rng.randrange(1, share), rng.randrange(1, n - share), rng.randrange(2, n - 1)])
    groups = [tuple(_local(cohort)) for cohort in cohorts]
    planted = [rng.choice(options) for options in groups]

    def matrix(low, high):
        return [rng.choices(range(low, high), k=5) for _ in cohorts]

    def audit(weights):
        return [weights, sum(_projection(row, value) for row, value in zip(weights, planted))]

    families = [matrix(-1, 3), matrix(-2, 2)]
    query = [[0, 0, rng.randrange(1, 6), int(index % 2) * rng.randrange(1, 5), rng.randrange(3)] for _ in cohorts]
    base = [audit(family) for family in families]

    def extra(status, sign):
        if status == "solved":
            return audit([[q + 2 * a + sign * b for q, a, b in zip(w, f, g)] for w, f, g in zip(query, *families)])
        weights = matrix(-1, 3)
        row, expected = audit(weights)
        if status == "impossible":
            expected += rng.choice((-15, -12, 12, 15))
        return [row, expected]

    changed = rng.randrange(3)
    audits = list(base)
    audits.insert(changed, extra(original_status, -2))
    appeals = [extra(appeal_status, 3)]
    data = {"cohorts": cohorts, "audits": audits, "withdrawn": [changed], "appeals": appeals, "query": query}
    return data, {"original": _oracle(groups, audits, query), "appeal": _oracle(groups, [*base, *appeals], query)}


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
        for _ in range(90):
            data, panels = _data(rng, index, original, appeal)
            if (panels["original"]["status"], panels["appeal"]["status"]) != (original, appeal):
                continue
            if all(panel["status"] == impossible or panel["evidence"]["worlds"] > 1 for panel in panels.values()):
                break
        else:
            raise ValueError(f"No nondegenerate audit panels for {identifier}/{seed}")
        title = "Joint outcome reconstruction with an unobserved subgroup split"
        tasks.append(
            {
                "id": identifier,
                "title": title,
                "category": "reliability",
                "version": "5.3",
                "seed": seed,
                "difficulty": "expert",
                "prompt": title + "\n\n" + _RULES + "\n\nInput (JSON)\n" + compact(data),
                "max_tokens": 18000,
                "timeout": 720,
                "metadata": {"task_type": "full_frontier", "family": "subgroup_joint_outcome_panels"},
                "_panels": panels,
            }
        )
    return tasks
