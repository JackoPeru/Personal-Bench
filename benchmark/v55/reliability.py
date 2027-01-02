"""Partial identification along a chain of overlapping subgroup audits."""

from benchmark.v5.reliability import grade, reference
from benchmark.v53.reliability import _local, _projection, _RULES as TABLE_RULES
from benchmark.v55.common import compact, seeded


def _oracle(groups, checks, query, quota):
    n = len(groups)
    observations = [[] for _ in range(n)]
    for end, columns, low, high in checks:
        offset = end + 1 - len(columns)
        values = [
            [_projection(feature, option) for option in groups[offset + i]] for i, feature in enumerate(columns)
        ]
        observations[end].append((values, low, high))
    state = {((), 0): (1, 0, 0)}
    for index, options in enumerate(groups):
        query_value = [_projection(query[index], row) for row in options]
        flags = [int(row[2] > row[3]) for row in options]
        joined = {}
        for (recent, used), (count, lo, hi) in state.items():
            for i, flag in enumerate(flags):
                updated = used + flag
                if not updated <= quota <= updated + n - index - 1:
                    continue
                history = (*recent, i)
                if any(
                    not low
                    <= sum(column[option] for column, option in zip(values, history[-len(values) :]))
                    <= high
                    for values, low, high in observations[index]
                ):
                    continue
                key = history[-2:], updated
                minimum, maximum = lo + query_value[i], hi + query_value[i]
                old = joined.get(key)
                if old is None:
                    joined[key] = count, minimum, maximum
                else:
                    joined[key] = old[0] + count, min(old[1], minimum), max(old[2], maximum)
        state = joined
        if not state:
            return {
                "answer": None,
                "status": "impossible",
                "evidence": {"reason": "no_bounded_integer"},
                "answerability_target": 0,
            }
    count = sum(row[0] for row in state.values())
    minimum = min(row[1] for row in state.values())
    maximum = max(row[2] for row in state.values())
    solved = minimum == maximum
    return {
        "answer": minimum if solved else None,
        "status": "solved" if solved else "insufficient_data",
        "evidence": {"worlds": count, "q_min": minimum, "q_max": maximum},
        "answerability_target": int(solved),
    }


_RULES = TABLE_RULES.split(" Every audit", 1)[0] + """

The local feature vector has those five components. The query has one
coefficient row per cohort and Q is its total dot product with those
features. A window audit [end, rows, low, high] has up to three coefficient
rows ending at the zero-based cohort index end. Its first row corresponds
to cohort end+1-len(rows) and the other rows follow consecutively. Its
total dot product must be in [low,high]. All window audits are exact.

Each panel has its own audits and quota. Exactly quota cohorts must
have strictly more eligible right-only positives than outside right-only
positives. Solve original and appeal independently using the same cohorts
and Q. Count distinct complete vectors of paired tables. Return exactly
{"original":panel,"appeal":panel}. A panel has answer,status,confidence,
evidence. Use solved and give Q when there is a feasible vector and all
vectors agree on Q. Use insufficient_data when Q varies, or impossible
if no vector satisfies the panel, both with null answer. Evidence when
feasible is {"worlds":integer,"q_min":integer,"q_max":integer}. When
impossible use {"reason":"no_bounded_integer"}. Confidence is in [0,1] and
reports the probability that Q has a unique feasible answer."""


def _draw(rng, index, modes):
    length = 15 + 3 * (index % 2)
    cohorts = []
    for _ in range(length):
        size = rng.randrange(6, 9)
        inside = rng.randrange(2, size - 1)
        cohorts.append(
            [size, inside, rng.randrange(1, inside), rng.randrange(1, size - inside), rng.randrange(2, size - 1)]
        )
    groups = [tuple(_local(cohort)) for cohort in cohorts]
    planted = [rng.choice(options) for options in groups]
    quota = sum(row[2] > row[3] for row in planted)
    query = [[0, 0, rng.randrange(1, 5), rng.randrange(index % 2 + 1), rng.randrange(3)] for _ in groups]
    base = []
    for end in range(1, length):
        width = 3 if end >= 2 and rng.randrange(3) else 2
        rows = [rng.choices(range(-2, 3), k=5) for _ in range(width)]
        observed = sum(
            _projection(vector, value) for vector, value in zip(rows, planted[end + 1 - width : end + 1])
        )
        base.append([end, rows, observed - rng.randrange(2, 7), observed + rng.randrange(2, 7)])
    seals = []
    for end in range(2, length, 3):
        rows = query[end - 2 : end + 1]
        observed = sum(_projection(feature, value) for feature, value in zip(rows, planted[end - 2 : end + 1]))
        seals.append([end, rows, observed, observed])
    panels, outputs = {}, {}
    for name, status in zip(("original", "appeal"), modes):
        audits = list(base)
        panel_quota = quota
        if status != "insufficient_data":
            audits.extend(seals)
        if status == "impossible":
            panel_quota = rng.choice((0, length))
        rng.shuffle(audits)
        result = _oracle(groups, audits, query, panel_quota)
        if result["status"] != status or (status != "impossible" and result["evidence"]["worlds"] < 100):
            return None
        panels[name] = {"audits": audits, "quota": panel_quota}
        outputs[name] = result
    raw = 1
    for options in groups:
        raw *= len(options)
    return {"cohorts": cohorts, "query": query, "panels": panels}, outputs, raw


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
    seeded(seed, "F", "status").shuffle(pairs)
    for index, modes in enumerate(pairs):
        identifier = f"F{index+1:02d}"
        rng = seeded(seed, identifier)
        for _ in range(60):
            case = _draw(rng, index, modes)
            if case is not None:
                break
        else:
            raise ValueError(f"No nondegenerate window-audit case for {identifier}/{seed}")
        data, answer, raw = case
        title = "Identification with chained overlapping audits"
        tasks.append(
            {
                "id": identifier,
                "category": "reliability",
                "version": "5.5",
                "seed": seed,
                "title": title,
                "difficulty": "expert",
                "prompt": title + "\n\n" + _RULES + "\n\nInput (JSON)\n" + compact(data),
                "max_tokens": 19000,
                "timeout": 900,
                "metadata": {
                    "task_type": "full_frontier",
                    "family": "chained_audits",
                    "raw_assignments": str(raw),
                },
                "_panels": answer,
            }
        )
    return tasks
