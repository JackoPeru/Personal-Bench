"""Fix branch-merging semantics for conflicting revision histories."""

import inspect
import json
import random

from benchmark import debugging as domain


def _timeline(test):
    snapshots = {0: {}}

    def merge(state, claim, revision, choices):
        if claim not in state or revision > state[claim][0]:
            state[claim] = (revision, set(choices))
        elif revision == state[claim][0]:
            state[claim] = (revision, state[claim][1] | set(choices))

    for event in sorted(test["event_log"], key=lambda row: row["id"]):
        state = {}
        for parent in event["parents"]:
            for name, (revision, choices) in snapshots[parent].items():
                merge(state, name, revision, choices)
        for name, revision, flag, start, end, units in event["edits"]:
            datum = (True, 0, 0, 0) if flag == "withdraw" else (False, start, end, units)
            merge(state, name, revision, {datum})
        snapshots[event["id"]] = state
    answers = []
    for identifier, left, right in test["queries"]:
        conflicts = []
        active = []
        for name, (_, choices) in snapshots[identifier].items():
            if any(row[0] for row in choices):
                continue
            if len(choices) > 1:
                conflicts.append(name)
                continue
            _, lo, hi, units = next(iter(choices))
            lo, hi = max(left, lo), min(right, hi)
            if lo < hi:
                active.append((lo, hi, units))
        cuts = sorted({left, right} | {x for lo, hi, _ in active for x in (lo, hi)})
        segments = []
        for lo, hi in zip(cuts, cuts[1:]):
            total = sum(units for a, b, units in active if a <= lo < b)
            if total == 0:
                continue
            if segments and segments[-1][1] == lo and segments[-1][2] == total:
                segments[-1][1] = hi
            else:
                segments.append([lo, hi, total])
        answers.append({"conflicts": sorted(conflicts), "segments": segments})
    return answers


_RULES = """Fix the complete Python program. solve(data: str) -> str reads
{"tests":[dossier,...]} and returns a JSON array with one result per dossier.
Each dossier has an unordered event_log. Start from empty version 0.
Process versions in increasing numeric ID. Every parent ID is earlier.
Clone the combined parent histories without changing any ancestor. A local
edit is [claim,revision,flag,start,end,units]. flag is post or withdraw.

For each claim, across parents and local edits, retain ALL different
operations at the HIGHEST revision. Lower revisions never reappear.
Multiple identical posts at the same revision represent one operation.
A withdrawal at the highest revision suppresses every post at that revision.
A later higher-revision post can reactivate the claim. When multiple
different posts share the highest revision without a withdrawal, the claim
is conflicted and makes no contribution. Retain all its contenders in the
history so future merges can resolve it. A withdrawal's remaining fields
have no effect on identity.

A query [version,left,right] asks for the version's sorted conflicted claim
names and its segments. Each effective post contributes its signed units
on [start,end), clipped to [left,right). Sum overlapping contributions.
Return only nonzero segments [left,right,total], in increasing left order.
Merge consecutive adjacent segments of equal total. Include all conflict
names of the version regardless of intervals. Return each query as
{"conflicts":[...],"segments":[...]} in query order. IDs may be sparse.
Use the standard library only. Return complete source."""


def _fixture(rng, level):
    names = [f"CL{x}" for x in rng.sample(range(21, 99), 5 + level)]
    a, b = names[:2]
    base = rng.randrange(2, 20)
    n = 8 + level
    events = [
        {"id": 1, "parents": [0], "edits": [[a, base, "post", -4, 6, 8], [b, base, "post", 0, 8, -3]]},
        {"id": 2, "parents": [1], "edits": [[a, base + 2, "post", -2, 7, 5]]},
        {"id": 3, "parents": [1], "edits": [[a, base + 2, "post", -1, 7, 5]]},
        {"id": 4, "parents": [2, 3], "edits": [[b, base + 1, "withdraw", 0, 0, 0]]},
        {"id": 5, "parents": [2], "edits": [[a, base + 2, "withdraw", 0, 0, 0]]},
        {"id": 6, "parents": [4, 5], "edits": [[a, base + 1, "post", -4, 8, 4]]},
        {"id": 7, "parents": [6, 3], "edits": [[a, base + 3, "post", -3, 4, 9], [b, base + 2, "post", 4, 9, 9]]},
    ]
    for i in range(8, n + 1):
        parent = sorted(rng.sample(range(1, i), rng.randrange(1, 4)))
        edits = []
        for _ in range(rng.randrange(1, 5)):
            left = rng.randrange(-8, 10)
            edits.append([rng.choice(names), base + rng.randrange(-1, 6), rng.choice(("post", "post", "withdraw")),
                          left, left + rng.randrange(1, 12), rng.randrange(-8, 13)])
        events.append({"id": i, "parents": parent, "edits": edits})
    ids = dict(zip(range(n + 1), [0, *sorted(rng.sample(range(1, 200), n))]))
    for event in events:
        event["id"] = ids[event["id"]]
        event["parents"] = [ids[parent] for parent in event["parents"]]
        rng.shuffle(event["parents"])
        rng.shuffle(event["edits"])
    rng.shuffle(events)
    queries = [[ids[i], -4 + i % 2, 10 - i % 3] for i in range(n + 1)]
    rng.shuffle(queries)
    return {"event_log": events, "queries": queries}


def generate(seed):
    rng = random.Random(f"NOEMA/v5.2/D08/{seed}")
    source = inspect.getsource(_timeline)
    flawed = source.replace("revision > state[claim][0]", "revision < state[claim][0]", 1)
    flawed = flawed.replace("state[claim][1] | set(choices)", "set(choices)", 1)
    flawed = flawed.replace("if any(row[0] for row in choices):", "if all(row[0] for row in choices):", 1)
    flawed = flawed.replace("a <= lo < b", "a < lo <= b", 1)
    flawed = flawed.replace("segments[-1][1] == lo and ", "", 1)

    def wrap(inner):
        return (inner + "\n\nimport json\n\ndef solve(data: str) -> str:\n"
                "    return json.dumps([_timeline(test) for test in json.loads(data)['tests']])\n")

    example = _fixture(random.Random(8079), 0)
    hidden = [_fixture(rng, 1 + i % 3) for i in range(20)]
    prompt = (_RULES + "\n\nBuggy program\n```python\n" + wrap(flawed) + "```\n"
              + "\nPublic input\n" + json.dumps({"tests": [example]}, separators=(",", ":"))
              + "\nPublic output\n" + json.dumps([_timeline(example)], separators=(",", ":")))
    return [{"id": "D08", "title": "Three-way ledger merges across branching histories",
             "category": "debugging", "version": "5.2-pilot2", "seed": seed,
             "difficulty": "expert", "prompt": prompt, "max_tokens": 14000, "timeout": 720,
             "metadata": {"task_type": "private_frontier_pilot", "family": "sparse_revision_merge",
                          "hidden_regressions": len(hidden), "needs_docker": True},
             "_reference_source": wrap(source), "_buggy_source": wrap(flawed),
             "_public_tests": [example], "_public_expected": [_timeline(example)],
             "_hidden_tests": hidden, "_hidden_expected": [_timeline(test) for test in hidden]}]


reference = domain.reference


def grade(case, response):
    return domain.grade(case, response, include_public=False)
