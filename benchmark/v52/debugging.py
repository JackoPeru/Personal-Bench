"""Branching revision regressions over fifteen executable domain contracts."""

import inspect

from benchmark import debugging as domain
from benchmark.v52.common import compact, seeded


def _signal(value):
    if value is None:
        return 2
    if isinstance(value, bool):
        return 3 + int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        return sum(ord(char) for char in value)
    if isinstance(value, list):
        return sum(index * _signal(item) for index, item in enumerate(value, 1))
    return _signal([[key, value[key]] for key in sorted(value)])


def _journal(dossier, evaluate):
    def merge(state, slot, revision, choices):
        if slot not in state or revision > state[slot][0]:
            state[slot] = (revision, set(choices))
        elif revision == state[slot][0]:
            state[slot] = (revision, state[slot][1] | choices)

    def effective(state, slot):
        if slot in state:
            options = state[slot][1]
            if -1 not in options and len(options) == 1:
                return next(iter(options))
        return None

    records = [evaluate(record) for record in dossier["records"]]
    versions = {0: {}}
    for entry in sorted(dossier["journal"], key=lambda row: row["id"]):
        merged = {}
        for parent in entry["parents"]:
            for slot, (revision, choices) in versions[parent].items():
                merge(merged, slot, revision, choices)
        result = dict(merged)
        for slot, revision, record, guard in entry["edits"]:
            if guard is not None:
                anchor, divisor, remainder = guard
                previous = effective(merged, anchor)
                if previous is None or _signal(records[previous]) % divisor != remainder:
                    continue
            merge(result, slot, revision, {record})
        versions[entry["id"]] = result

    answers = []
    for version, slots in dossier["queries"]:
        state = versions[version]
        selected, conflicts = {}, []
        for slot in sorted(set(slots)):
            if slot not in state:
                continue
            revision, options = state[slot]
            if -1 in options:
                continue
            if len(options) > 1:
                conflicts.append(slot)
                continue
            record = effective(state, slot)
            selected[slot] = [revision, record, records[record]]
        answers.append({"conflicts": conflicts, "selected": selected})
    return answers


_RULES = """Fix the complete Python program. solve(data: str) -> str reads
{"tests":[dossier,...]} and returns a JSON array with one result per dossier.
Each dossier grades a revision journal together with the domain contract below.
records contains zero-based domain inputs. Evaluate every input according to
the domain contract. Journal rows have id, parents and edits. The input rows
are unordered, IDs may be sparse, and every parent has a smaller ID. Version
0 is empty. Within a version retain all distinct record indices at the highest
revision of each slot, combining all parents and accepted local edits. Record
index -1 is a withdrawal. A withdrawal suppresses its entire slot at that
revision; a conflict without a withdrawal suppresses the slot when two or more
distinct indices tie. Both kinds of suppressed state are inherited at merges.
A higher-revision post can reactivate either. Compare indices, including when
distinct inputs have identical domain results. Ancestors never change.

An edit is [slot,revision,record_index,guard]. A null guard always passes.
For [anchor,divisor,remainder], find the effective record at anchor in the
MERGED parents before any local edit. Absent, withdrawn or conflicted anchors
fail. Otherwise pass exactly when signal(domain_result) modulo divisor equals
remainder (the nonnegative remainder). Compute signal recursively: null -> 2,
false -> 3, true -> 4, integer -> itself, string -> sum of Unicode code points,
array -> sum of (one-based index * signal(value)), object -> signal of the
array of [key,value] pairs sorted by key. Evaluate all guards simultaneously.

A query [version,slots] returns {"conflicts":[...],"selected":{...}}.
Use each requested slot once. Omit absent or withdrawn slots. List conflicted
slots in increasing order. For each effective slot return selected[slot] =
[revision,record_index,domain_result]. Return results in query order.
Use the Python standard library. Return complete source."""


_CHANGES = (
    ("revision > state[slot][0]", "revision < state[slot][0]"),
    ("state[slot][1] | choices", "set(choices)"),
    ("previous = effective(merged, anchor)", "previous = effective(result, anchor)"),
    ("_signal(records[previous]) % divisor != remainder", "_signal(records[previous]) % divisor == remainder"),
    ("if -1 in options:\n                continue", "if options == {-1}:\n                continue"),
)


def _fixture(identifier, rng, level):
    record_count = 6 + level
    # Alternate abbreviated and full ledgers; D05's raw records carry long operation lists.
    records = [
        domain._random_test(identifier, rng, -i - 1 if identifier == "D05" and i % 2 == 0 else i + level)
        for i in range(record_count)
    ]
    first = _signal(domain._oracle(identifier, records[0])) % 5
    slots = ["anchor", "gate", "relay", "reserve"]
    root_edits = [["anchor", 4, 0, None], ["relay", 2, 1, None]]
    events = [
        {"parents": [0], "edits": root_edits},
        {
            "parents": [1],
            "edits": [["anchor", 5, -1, None], ["gate", 3, 1, ["anchor", 5, first]], ["relay", 4, 2, None]],
        },
        {"parents": [1], "edits": [["gate", 3, 2, ["anchor", 5, first]], ["relay", 4, 3, None]]},
        {"parents": [2, 3], "edits": [["gate", 6, 4, ["relay", 1, 0]], ["relay", 4, -1, None]]},
        {"parents": [3], "edits": [["gate", 3, -1, None], ["anchor", 4, 5, None]]},
        {"parents": [4, 5], "edits": [["relay", 7, 5, None], ["reserve", 5, 2, ["gate", 1, 0]]]},
        {"parents": [6, 2], "edits": [["gate", 7, 1, ["relay", 1, 0]]]},
    ]
    new_parents = [2, 3, 4, 6, 7]
    for _ in range(level):
        edits = []
        for _ in range(3):
            guard = None if rng.randrange(3) == 0 else [rng.choice(slots), 4, rng.randrange(4)]
            edits.append([rng.choice(slots), rng.randrange(2, 10), rng.randrange(-1, record_count), guard])
        events.append({"parents": rng.sample(new_parents, 3), "edits": edits})
        new_parents.append(len(events))
    id_map = [0, *sorted(rng.sample(range(1, 600), len(events)))]
    for index, entry in enumerate(events, 1):
        entry["id"] = id_map[index]
        entry["parents"] = [id_map[parent] for parent in entry["parents"]]
        rng.shuffle(entry["parents"])
    rng.shuffle(events)
    queries = [[version, rng.sample(slots, len(slots))] for version in id_map]
    rng.shuffle(queries)
    return {"records": records, "journal": events, "queries": queries}


def generate(seed):
    cases = []
    helpers = inspect.getsource(_signal) + "\n\n" + inspect.getsource(_journal)
    for spec in domain._SPECS:
        identifier = spec["id"]
        rng = seeded(seed, identifier)
        wrapper = (
            "\n\ndef solve(data: str) -> str:\n"
            f"    return json.dumps([_journal(test, _v4_d{identifier[1:]})\n"
            "                       for test in json.loads(data)['tests']], ensure_ascii=False)\n"
        )
        fixed = spec["fixed"].split("\ndef solve(")[0] + "\n" + helpers + wrapper
        buggy = spec["buggy"].split("\ndef solve(")[0] + "\n" + helpers + wrapper
        for anchor, replacement in _CHANGES:
            if fixed.count(anchor) != 1 or buggy.count(anchor) != 1:
                raise ValueError(f"{identifier} has an ambiguous journal regression anchor")
            buggy = buggy.replace(anchor, replacement, 1)

        def evaluate(fixture):
            return _journal(fixture, lambda record: domain._oracle(identifier, record))

        example = _fixture(identifier, seeded(0, identifier, "public"), 0)
        hidden = [_fixture(identifier, rng, 1 + index % 4) for index in range(20)]
        public_answer = evaluate(example)
        prompt = (
            _RULES
            + "\n\nDomain contract\n"
            + spec["description"]
            + "\n\nBuggy program\n```python\n"
            + buggy
            + "```\n\nPublic input\n"
            + compact({"tests": [example]})
            + "\nPublic output\n"
            + compact([public_answer])
        )
        cases.append(
            {
                "id": identifier,
                "title": f"Revision journal: {spec['title']}",
                "category": "debugging",
                "version": "5.2",
                "seed": seed,
                "difficulty": "expert",
                "prompt": prompt,
                "max_tokens": 16000,
                "timeout": 720,
                "metadata": {
                    "task_type": "full_frontier",
                    "family": "guarded_domain_revision",
                    "hidden_regressions": len(hidden),
                    "needs_docker": True,
                },
                "_public_tests": [example],
                "_public_expected": [public_answer],
                "_hidden_tests": hidden,
                "_hidden_expected": [evaluate(test) for test in hidden],
                "_reference_source": fixed,
                "_buggy_source": buggy,
                "_negative_mutants": tuple(fixed.replace(a, b, 1) for a, b in _CHANGES),
            }
        )
    return cases


reference = domain.reference


def grade(case, response):
    return domain.grade(case, response, include_public=False)
