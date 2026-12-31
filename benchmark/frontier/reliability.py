"""Partial identification of joint potential outcomes with audit withdrawal."""

from collections import defaultdict
from itertools import product
import json
import random

from benchmark.v5 import reliability as calibrated


def _worlds(cohorts, equations, weights):
    ranges = [range(max(0, zero + one - size), min(zero, one) + 1)
              for size, zero, one in cohorts]
    mid = len(ranges) // 2

    def signature(values, start):
        return tuple(sum(row[start+i] * x for i, x in enumerate(values)) for row, _ in equations)

    bucket = defaultdict(list)
    for tail in product(*ranges[mid:]):
        hidden_overlap = sum(weights[mid+i] * x for i, x in enumerate(tail))
        bucket[signature(tail, mid)].append(hidden_overlap)
    marginal = sum(weight * cohort[2] for weight, cohort in zip(weights, cohorts))
    feasible, minimum, maximum = 0, None, None
    for head in product(*ranges[:mid]):
        have = signature(head, 0)
        need = tuple(rhs - value for (_, rhs), value in zip(equations, have))
        other = bucket.get(need)
        if not other:
            continue
        subtotal = marginal - sum(weight * x for weight, x in zip(weights, head))
        low, high = subtotal - max(other), subtotal - min(other)
        minimum = low if minimum is None else min(minimum, low)
        maximum = high if maximum is None else max(maximum, high)
        feasible += len(other)
    if not feasible:
        return {"answer": None, "status": "impossible", "evidence": {"reason": "no_bounded_integer"},
                "answerability_target": 0}
    solved = minimum == maximum
    return {"answer": minimum if solved else None, "status": "solved" if solved else "insufficient_data",
            "evidence": {"worlds": feasible, "q_min": minimum, "q_max": maximum},
            "answerability_target": int(solved)}


_RULES = """Each cohort lists [size, successes_under_policy_0, successes_under_policy_1].
It contains the SAME members under both policies. Individual overlap is missing.
Let x[i] be the number of people in cohort i who succeed under both policies.
Every joint 2×2 table is determined by its integer overlap and must contain
nonnegative counts. Count cohort tables, not permutations of individual people.
Each audit [coefficients,rhs] imposes the exact equality sum(coefficients[i]*x[i])=rhs.

The quantity Q is the weighted number of newly successful people under policy 1
compared with policy 0, using the listed cohort weights. Count only those who
succeed under policy 1 and fail under policy 0. For original, use all audits.
For appeal, remove ONLY the audit whose zero-based index is withdrawn. Solve
both independently. Marginals and remaining audits are exact. At least one
joint table is feasible in each panel.

Return exactly {"original":panel,"appeal":panel}. A panel is
{"answer":Q or null,"status":"solved" or "insufficient_data","confidence":number,
"evidence":{"worlds":integer,"q_min":integer,"q_max":integer}}.
Use solved only if Q is the same in all feasible joint tables. Use confidence
equal to the probability that a unique Q is deducible from those constraints.
Compute the exact number of feasible tables and exact extreme values."""


def generate(seed):
    rng = random.Random(f"NOEMA/v5.2/F05/{seed}")
    for _ in range(40):
        cohorts, planted = [], []
        for _ in range(9):
            size = rng.randrange(11, 18)
            zero, one = rng.randrange(4, size - 3), rng.randrange(4, size - 3)
            cohorts.append([size, zero, one])
            planted.append(rng.randint(max(0, zero + one - size), min(zero, one)))
        weights = rng.choices(range(1, 6), k=len(cohorts))
        rows = [rng.choices(range(-3, 5), k=len(cohorts)) for _ in range(2)]
        rows.append([weight + 2*a - b for weight, a, b in zip(weights, *rows)])
        equations = [(row, sum(weight*x for weight, x in zip(row, planted))) for row in rows]
        original = _worlds(cohorts, equations, weights)
        appeal = _worlds(cohorts, equations[:2], weights)
        if original["evidence"]["worlds"] > 1 and appeal["status"] == "insufficient_data":
            break
    else:
        raise ValueError(f"No nondegenerate identification instance for seed {seed}")
    instance = {"cohorts": cohorts, "weights": weights, "audits": equations, "withdrawn": 2}
    return [{"id": "F05", "category": "reliability", "version": "5.2-pilot2", "seed": seed,
             "title": "Partial identification from cohort marginals", "difficulty": "expert",
             "prompt": _RULES + "\n\nInput (JSON)\n" + json.dumps(instance, separators=(",", ":")),
             "max_tokens": 13000, "timeout": 360,
             "metadata": {"task_type": "private_frontier_pilot", "family": "identification_under_withdrawal"},
             "_panels": {"original": original, "appeal": appeal}}]


reference = calibrated.reference
grade = calibrated.grade
