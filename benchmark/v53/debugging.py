"""Repair journal implementations with quorum fallback and atomic rollback."""

import inspect

from benchmark import debugging as domain
from benchmark.v52.debugging import _signal
from benchmark.v53.common import compact, seeded


def _quorum_journal(dossier, solve):
    from collections import Counter

    records = [solve(row) for row in dossier["records"]]
    quorum = dossier["quorum"]

    def add(state, key, revision, choices):
        if key not in state or revision > state[key][0]:
            state[key] = (revision, set(choices))
        elif revision == state[key][0]:
            state[key] = (revision, state[key][1] | choices)

    def effective(state):
        votes = Counter()
        for (slot, _), (revision, choices) in state.items():
            if -1 not in choices and len(choices) == 1:
                votes[slot, revision, next(iter(choices))] += 1
        highest = {}
        for (slot, revision, record), count in votes.items():
            if count >= quorum and (slot not in highest or revision >= highest[slot][0]):
                add(highest, slot, revision, {record})
        return highest

    def unique(view, slot):
        if slot in view and len(view[slot][1]) == 1:
            return next(iter(view[slot][1]))
        return None

    history = {0: ({}, {}, True)}
    for entry in sorted(dossier["journal"], key=lambda row: row["id"]):
        merged = {}
        for parent in entry["parents"]:
            for key, (revision, choices) in history[parent][0].items():
                add(merged, key, revision, choices)
        previous = effective(merged)
        candidate = dict(merged)
        for slot, signer, revision, index, guard in entry["edits"]:
            if guard is not None:
                a, b, divisor, remainder = guard
                x, y = unique(previous, a), unique(previous, b)
                if (
                    x is None
                    or y is None
                    or (_signal(records[x]) - 2 * _signal(records[y])) % divisor != remainder
                ):
                    continue
            add(candidate, (slot, signer), revision, {index})
        view = effective(candidate)
        committed = sum(len(options) == 1 for _, options in view.values()) >= entry["min_live"]
        history[entry["id"]] = (candidate, view, True) if committed else (merged, previous, False)

    result = []
    for version, slots in dossier["queries"]:
        _, state, committed = history[version]
        selected, conflicts = {}, []
        for slot in sorted(set(slots)):
            if slot not in state:
                continue
            revision, choices = state[slot]
            if len(choices) > 1:
                conflicts.append(slot)
            else:
                index = next(iter(choices))
                selected[slot] = [revision, index, records[index]]
        result.append({"committed": committed, "conflicts": conflicts, "selected": selected})
    return result


_RULES = """Fix the complete Python source. solve(data: str) -> str reads
{"tests":[dossier,...]} and returns one result array per dossier.
records contains zero-based domain inputs. Evaluate them by the domain
contract. Journal rows have id, parents, min_live and edits. Visit by ID
in increasing order. Every parent is earlier. Version 0 is empty and is
reported as committed. Editing any descendant never changes a parent.

For every (slot, signer), merge all parents and keep ALL different record
indices at the highest revision for that pair. An edit is
[slot,signer,revision,record_index,guard]. Its -1 record withdraws
that signer's vote. The signer abstains if -1 is among its highest-revision
indices, or multiple indices tie. Otherwise the signer votes for its one
record at that revision. Count distinct signers for each (slot,revision,
record_index). A record qualifies if it has at least quorum signers at
THAT revision. For each slot keep only qualified records of its highest
QUALIFYING revision. A newer nonquorate vote does not block a lower
revision's quorum of other signers. No qualifying record means absent.
Two or more qualifying records at the top qualifying revision conflict.
Signers with identical votes for distinct record indices never combine.

A null guard always passes. Guard [a,b,d,r] reads the two effective
records at slots a,b from the merged parents before ANY local edits.
Both slots must exist and be unconflicted. Apply the edit when
(signal(domain(a)) - 2*signal(domain(b))) modulo d equals r, using the
nonnegative remainder. Signal: null -> 2, false -> 3, true -> 4,
integer -> itself, string -> Unicode code point sum, array -> weighted
sum of item signals with one-based indices as weights, object -> signal
of [key,value] pairs sorted by key.

Merge every passing local edit into the tentative state by the same
highest-revision rule. After all tentative changes, count unconflicted
effective slots across the entire version. If fewer than min_live,
roll back ALL local changes and inherit the merged parents with
committed=false. Otherwise retain all local history with committed=true.
Parent merges happen in either outcome. Hidden contenders remain in
history, including those absent from all queries.

A query [version,slots] returns {"committed":boolean,"conflicts":[...],
"selected":{...}}. For the requested slots, omit absent ones, list
conflicted ones in sorted order and report selected[slot] =
[revision,record_index,domain_result] for unconflicted ones. Treat slot
lists as sets. Return all query results in input order."""


_MUTATIONS = (
    ("revision > state[key][0]", "revision < state[key][0]"),
    ("state[key][1] | choices", "set(choices)"),
    ("count >= quorum", "count > quorum"),
    ("revision >= highest[slot][0]", "revision <= highest[slot][0]"),
    (
        "x, y = unique(previous, a), unique(previous, b)",
        "x, y = unique(effective(candidate), a), unique(effective(candidate), b)",
    ),
    ("- 2 * _signal(records[y])", "+ 2 * _signal(records[y])"),
    ("(merged, previous, False)", "(candidate, view, False)"),
)


def _fixture(identifier, rng, level):
    record_count = 6 + level // 2
    records = [
        domain._random_test(identifier, rng, -i - 1 if identifier == "D05" and i % 2 == 0 else i + level)
        for i in range(record_count)
    ]
    signals = [_signal(domain._oracle(identifier, row)) for row in records]
    anchor, gate, bridge, spare = [f"S{x}" for x in rng.sample(range(10, 99), 4)]
    signers = [f"O{x}" for x in rng.sample(range(10, 99), 8)]
    a, b, c, d, e, f, g, h = signers
    picks = [anchor, gate, bridge, spare]
    modulo = 17 + level
    residue = (signals[0] - 2 * signals[1]) % modulo
    events = [
        ([0], 2, [[anchor, who, 3, 0, None] for who in [a, b, c]] + [[gate, who, 2, 1, None] for who in [a, b]]),
        (
            [1],
            0,
            [
                [anchor, a, 5, 2, None],
                [anchor, b, 5, 2, None],
                [bridge, g, 4, 3, [anchor, gate, modulo, residue]],
                [bridge, h, 4, 3, [anchor, gate, modulo, residue]],
            ],
        ),
        (
            [1],
            0,
            [[anchor, d, 5, 4, None], [anchor, e, 5, 4, None], [spare, g, 3, 1, None], [spare, h, 3, 1, None]],
        ),
        ([2, 3], 3, [[gate, a, 7, -1, None], [bridge, h, 8, -1, None]]),
        ([2], 0, [[anchor, a, 5, -1, None], [anchor, b, 3, 0, None]]),
        ([4, 5], 0, [[spare, g, 7, 5, None], [spare, h, 7, 5, None]]),
        ([6, 3], 2, [[gate, a, 6, 0, None], [gate, b, 6, 0, None]]),
    ]
    for _ in range(level):
        parents = rng.sample(range(2, len(events) + 1), rng.randrange(1, 4))
        edits = []
        for _ in range(5):
            guard = None if rng.randrange(3) == 0 else [*rng.sample(picks, 2), 3, rng.randrange(3)]
            edits.append(
                [
                    rng.choice(picks),
                    rng.choice(signers),
                    rng.randrange(2, 9),
                    rng.randrange(-1, record_count),
                    guard,
                ]
            )
        events.append((parents, rng.randrange(3), edits))
    ids = [0, *sorted(rng.sample(range(10, 900), len(events)))]
    journal = [
        {"id": ids[i], "parents": [ids[v] for v in parents], "min_live": tax, "edits": edits}
        for i, (parents, tax, edits) in enumerate(events, 1)
    ]
    for item in journal:
        rng.shuffle(item["parents"])
    rng.shuffle(journal)
    queries = [[version, rng.sample(picks, len(picks))] for version in ids]
    rng.shuffle(queries)
    return {"records": records, "quorum": 2, "journal": journal, "queries": queries}


def generate(seed):
    tasks = []
    helper = inspect.getsource(_signal) + "\n\n" + inspect.getsource(_quorum_journal)
    for spec in domain._SPECS:
        identifier = spec["id"]
        rng = seeded(seed, identifier)
        wrapper = (
            "\n\ndef solve(data: str) -> str:\n"
            f"    return json.dumps([_quorum_journal(row, _v4_d{identifier[1:]}) "
            "for row in json.loads(data)['tests']], ensure_ascii=False)\n"
        )

        def source(program):
            return program.split("\ndef solve(")[0] + "\n" + helper + wrapper

        fixed, buggy = source(spec["fixed"]), source(spec["buggy"])
        for anchor, replacement in _MUTATIONS:
            if fixed.count(anchor) != 1 or buggy.count(anchor) != 1:
                raise ValueError(f"{identifier} has an ambiguous journal mutation")
            buggy = buggy.replace(anchor, replacement, 1)

        def evaluate(dossier):
            return _quorum_journal(dossier, lambda row: domain._oracle(identifier, row))

        public = [_fixture(identifier, seeded(0, identifier, "example"), 0)]
        hidden = [_fixture(identifier, rng, 1 + index % 4) for index in range(20)]
        public_expected = [evaluate(row) for row in public]
        hidden_expected = [evaluate(row) for row in hidden]
        for offset in range(0, len(hidden), 5):
            payload = compact({"tests": hidden[offset : offset + 5]})
            truth = compact(hidden_expected[offset : offset + 5])
            if max(len(payload.encode()), len(truth.encode())) > 64000:
                raise ValueError(f"{identifier} exceeds sandbox case bounds")
        title = f"Quorum rollback: {spec['title']}"
        prompt = (
            _RULES
            + "\n\nDomain contract\n"
            + spec["description"]
            + "\n\nBuggy program\n```python\n"
            + buggy
            + "```\n\nPublic input\n"
            + compact({"tests": public})
            + "\nPublic output\n"
            + compact(public_expected)
        )
        tasks.append(
            {
                "id": identifier,
                "title": title,
                "category": "debugging",
                "version": "5.3",
                "seed": seed,
                "difficulty": "expert",
                "prompt": prompt,
                "max_tokens": 20000,
                "timeout": 900,
                "metadata": {
                    "task_type": "full_frontier",
                    "family": "quorum_rollback",
                    "hidden_regressions": len(hidden),
                    "needs_docker": True,
                },
                "_public_tests": public,
                "_public_expected": public_expected,
                "_hidden_tests": hidden,
                "_hidden_expected": hidden_expected,
                "_reference_source": fixed,
                "_buggy_source": buggy,
                "_negative_mutants": tuple(fixed.replace(a, b, 1) for a, b in _MUTATIONS),
            }
        )
    return tasks


reference = domain.reference


def grade(case, response):
    return domain.grade(case, response, include_public=False)
