"""Count a union of alternative auditing profiles under incomplete subgroup margins."""

from itertools import product

from benchmark.v5.reliability import grade, reference
from benchmark.v53.reliability import _local, _projection, _RULES as TABLE_RULES
from benchmark.v54.common import compact, seeded


def _current(log):
    latest = {}
    for row in log:
        key = row["id"]
        if row["state"] != "draft" and (key not in latest or row["revision"] > latest[key]["revision"]):
            latest[key] = row
    return {tuple(row["rhs"]) for row in latest.values() if row["state"] == "posted"}


def _oracle(groups, matrices, profiles, query):
    midpoint = len(groups) // 2

    def halves(start, end):
        columns = [
            [tuple(_projection(matrix[i], row) for matrix in [*matrices, query]) for row in groups[i]]
            for i in range(start, end)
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

    count, lo, hi = 0, None, None
    participating = set()
    for key, target in halves(0, midpoint):
        for profile in profiles:
            bucket = right.get(tuple(total - value for total, value in zip(profile, key)))
            if bucket:
                count += bucket[0]
                participating.add(profile)
                smallest, largest = target + bucket[1], target + bucket[2]
                lo = smallest if lo is None else min(lo, smallest)
                hi = largest if hi is None else max(hi, largest)
    if count == 0:
        return (
            {
                "answer": None,
                "status": "impossible",
                "evidence": {"reason": "no_bounded_integer"},
                "answerability_target": 0,
            },
            participating,
        )
    solved = lo == hi
    return (
        {
            "answer": lo if solved else None,
            "status": "solved" if solved else "insufficient_data",
            "evidence": {"worlds": count, "q_min": lo, "q_max": hi},
            "answerability_target": int(solved),
        },
        participating,
    )


_PANELS = """There are two panels named original and appeal. Solve both
independently from the SAME cohort marginals and query. Each panel has
matrices and a profile journal. Resolve each profile ID to its greatest
non-draft revision within that panel. A withdrawn winner supplies no
profile. Every surviving posted profile supplies an entire RHS vector in
that panel's matrix order. For a table vector to be admissible, its matrix
values must equal ALL entries of at least one surviving profile's RHS.
Equations from different profiles cannot be mixed. Different IDs may
give an identical vector. Count the UNION of matching cohort table
vectors, so table vectors satisfying several profiles count once.

Compute Q by applying the query matrix. Return exactly {"original":panel,
"appeal":panel}. Each panel uses answer, status, confidence and evidence.
Use solved only when a nonempty admissible set has one unique Q and give it
as answer. Use insufficient_data when Q varies or impossible when the
set is empty, both with null answer. Evidence when feasible is
{"worlds":exact_count,"q_min":exact_minimum,"q_max":exact_maximum};
when impossible use {"reason":"no_bounded_integer"}. Confidence gives the
probability in [0,1] that Q has a unique feasible answer."""
_RULES = TABLE_RULES.split(" Every audit", 1)[0] + "\n\n" + _PANELS


def _instance(rng, index, statuses):
    cohorts = []
    for _ in range(7 + index % 2):
        size = rng.randrange(6, 9)
        inside = rng.randrange(2, size - 1)
        cohorts.append(
            [size, inside, rng.randrange(1, inside), rng.randrange(1, size - inside), rng.randrange(2, size - 1)]
        )
    groups = [tuple(_local(cohort)) for cohort in cohorts]
    query = [[0, 0, rng.randrange(1, 6), int(index % 2) * rng.randrange(1, 5), rng.randrange(3)] for _ in cohorts]
    query_cap = sum(
        max(_projection(weight, row) for row in possibilities) for weight, possibilities in zip(query, groups)
    )

    def matrix(low, high):
        return [rng.choices(range(low, high), k=5) for _ in cohorts]

    def value(weights, tables):
        return sum(_projection(row, table) for row, table in zip(weights, tables))

    fixed = matrix(-2, 4)
    panels = {}
    answers = {}
    for name, status in zip(("original", "appeal"), statuses):
        rival = matrix(-2, 4)
        solved = status == "solved"
        final = (
            matrix(-3, 5)
            if status == "insufficient_data"
            else [[q + 2 * a - 3 * b for q, a, b in zip(w, f, g)] for w, f, g in zip(query, fixed, rival)]
        )
        matrices = [fixed, rival, final]
        start = [rng.choice(rows) for rows in groups]
        total = value(query, start)
        alternatives = []
        for _ in range(250):
            records = [rng.choice(rows) for rows in groups]
            if solved and value(query, records) != total:
                continue
            rhs = tuple(value(weights, records) for weights in matrices)
            if status == "impossible":
                rhs = (*rhs[:2], 2 * rhs[0] - 3 * rhs[1] + query_cap + rng.randrange(1, 6))
            if rhs not in alternatives:
                alternatives.append(rhs)
            if len(alternatives) >= 3:
                break
        if len(alternatives) != 3:
            return None
        log = []
        for i, rhs in enumerate([*alternatives, alternatives[0]]):
            log.extend(
                [
                    {"id": f"K{i}", "revision": 4, "state": "posted", "rhs": list(rhs)},
                    {"id": f"K{i}", "revision": 8, "state": "draft", "rhs": [x + 1 for x in rhs]},
                    {"id": f"K{i}", "revision": 2, "state": "posted", "rhs": [x - 1 for x in rhs]},
                ]
            )
        log.extend(
            [
                {
                    "id": "Z0",
                    "revision": 2,
                    "state": "posted",
                    "rhs": [value(weights, start) for weights in matrices],
                },
                {"id": "Z0", "revision": 4, "state": "withdrawn", "rhs": []},
            ]
        )
        rng.shuffle(log)
        evaluated, participating = _oracle(groups, matrices, _current(log), query)
        if evaluated["status"] != status or (status != "impossible" and len(participating) < 2):
            return None
        panels[name] = {"matrices": matrices, "profiles": log}
        answers[name] = evaluated
    return {"cohorts": cohorts, "query": query, "panels": panels}, answers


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
    for index, statuses in enumerate(pairs):
        identifier = f"F{index+1:02d}"
        rng = seeded(seed, identifier)
        for _ in range(90):
            case = _instance(rng, index, statuses)
            if case is not None:
                break
        else:
            raise ValueError(f"No nondegenerate profile panels for {identifier}/{seed}")
        data, answer = case
        title = "Exact identification across competing audit profiles"
        tasks.append(
            {
                "id": identifier,
                "category": "reliability",
                "version": "5.4",
                "seed": seed,
                "title": title,
                "difficulty": "expert",
                "prompt": title + "\n\n" + _RULES + "\n\nInput (JSON)\n" + compact(data),
                "max_tokens": 19000,
                "timeout": 900,
                "metadata": {"task_type": "full_frontier", "family": "profile_union"},
                "_panels": answer,
            }
        )
    return tasks
