"""Debug both the domain evaluator and its conditional version journal."""

import inspect
import json
import random

from benchmark import debugging as domain

_JOURNAL = """The contract above defines the evaluation of a single record. The
solve(data) wrapper accepts {"tests":[journal,...]}. Each journal has records, an
array of complete domain inputs, and events, an unordered array of version
definitions. Version 0 uses records[0]. Process the other versions in ascending
numeric id; each event's parent is an earlier version. A version inherits the
parent's record unless an amendment is applicable. Each amendment has a unique
revision within the event, a mode, a watch version (earlier than this event),
a divisor (positive integer), a remainder in [0,divisor), and a record index.

An amendment qualifies if mode is posted and the watched version's domain-result
signal modulo divisor equals remainder. The signal is the sum of ALL integers in
the result recursively (object values and array entries, excluding booleans).
Choose the qualifying amendment with the largest revision; its record index is
the new version's input. Amendments have distinct revision numbers per event.
A version's change cannot affect any earlier version or sibling. An event with
no qualifying amendment inherits its parent's record and has a null applied
revision. Version 0 also has a null applied revision. For each version id in
queries, in order including duplicates, return [applied_revision, domain_result].
solve returns an array with one such list per journal. The examples below show
journals and their expected results. Fix the complete Python program."""


def _signal(value):
    if type(value) is int:
        return value
    if isinstance(value, dict):
        return sum(_signal(entry) for entry in value.values())
    if isinstance(value, list):
        return sum(_signal(entry) for entry in value)
    return 0


def _journal(journal, evaluate, *, signal=None):
    signal = signal or _signal
    snapshots = {0: (None, evaluate(journal["records"][0]))}
    for event in sorted(journal["events"], key=lambda row: row["id"]):
        applicable = [
            amendment for amendment in event["amendments"]
            if amendment["mode"] == "posted"
            and signal(snapshots[amendment["watch"]][1]) % amendment["divisor"] == amendment["remainder"]
        ]
        if applicable:
            chosen = max(applicable, key=lambda row: row["revision"])
            snapshot = (chosen["revision"], evaluate(journal["records"][chosen["record"]]))
        else:
            snapshot = (None, snapshots[event["parent"]][1])
        snapshots[event["id"]] = snapshot
    return [list(snapshots[query]) for query in journal["queries"]]


def _solve_journals(data):
    from functools import lru_cache
    import json
    journals = json.loads(data)["tests"]

    @lru_cache(maxsize=64)
    def evaluate_encoded(encoded):
        return json.loads(_domain(encoded))[0]

    def evaluate(record):
        return evaluate_encoded(json.dumps({"tests": [record]}, ensure_ascii=False))

    return json.dumps([_journal(journal, evaluate) for journal in journals], ensure_ascii=False)


def _extend_source(source, journal, signal):
    inner = source.replace("def solve(", "def _domain(", 1)
    outer = inspect.getsource(_solve_journals).replace("def _solve_journals(", "def solve(", 1)
    return f"{inner}\n\n{inspect.getsource(signal)}\n\n{journal}\n\n{outer}"


def _make_journal(records, outcomes, rng, *, signal=_signal):
    # With one posted/rejected alternative, inheritance is observable. A
    # later fork depends on a non-parent watch and contests two posted edits.
    def amendment(revision, mode, watch, actual, record, *, reject=False):
        divisor = rng.randrange(2, 8)
        return {"revision": revision, "mode": mode, "watch": watch, "divisor": divisor,
                "remainder": (signal(actual) + reject) % divisor, "record": record}

    def event(identifier, parent, amendments):
        rng.shuffle(amendments)
        return {"id": identifier, "parent": parent, "amendments": amendments}

    a, b, c, d = rng.sample(range(3, 70), 4)
    start, edited = outcomes[:2]
    diverging_watch = next(
        (candidate for candidate in range(2, 4)
         if signal(outcomes[candidate]) % 7 != signal(edited) % 7), 2)
    guard = {"revision": 8, "mode": "posted", "watch": 1, "divisor": 7,
             "remainder": signal(edited) % 7, "record": 3}
    events = [
        event(1, 0, [amendment(a, "draft", 0, start, 3),
                     amendment(b, "posted", 0, start, 1)]),
        event(2, 1, [amendment(c, "posted", 1, edited, 0, reject=True)]),
        event(3, 0, [amendment(d, "posted", 0, start, diverging_watch)]),
        event(4, 3, [amendment(1, "posted", 3, outcomes[diverging_watch], 2),
                     guard, amendment(9, "draft", 1, edited, 0)]),
        event(5, 2, [amendment(2, "posted", 4, outcomes[3], 0),
                     amendment(12, "posted", 3, outcomes[diverging_watch], 2, reject=True)]),
    ]
    snapshots = dict(enumerate(
        _journal({"records": records, "events": events, "queries": list(range(6))},
                 lambda record: outcomes[records.index(record)], signal=signal)))
    for identifier in range(6, rng.randrange(8, 13)):
        parent, watch = rng.sample(sorted(snapshots), 2)
        replacement = rng.randrange(4)
        candidates = [
            amendment(5, "posted", watch, snapshots[watch][1], replacement),
            amendment(8, "posted", parent, snapshots[parent][1], rng.randrange(4), reject=True),
            amendment(11, "draft", watch, snapshots[watch][1], rng.randrange(4)),
        ]
        if rng.randrange(3) == 0:
            candidates[0]["mode"] = "draft"
            snapshots[identifier] = (None, snapshots[parent][1])
        else:
            snapshots[identifier] = (5, outcomes[replacement])
        events.append(event(identifier, parent, candidates))
    renumber = dict(zip(sorted(snapshots), [0, *sorted(rng.sample(range(3, 90), len(snapshots) - 1))]))
    for row in events:
        row["id"], row["parent"] = renumber[row["id"]], renumber[row["parent"]]
        for edit in row["amendments"]:
            edit["watch"] = renumber[edit["watch"]]
    rng.shuffle(events)
    if [row["id"] for row in events] == sorted(row["id"] for row in events):
        events.reverse()
    queries = list(renumber.values()) + [rng.choice(list(renumber.values()))]
    rng.shuffle(queries)
    return {"records": records, "events": events, "queries": queries}


def generate(seed, *, signal=_signal, journal_contract=_JOURNAL):
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    mixed_seed = random.Random(f"NOEMA/v5/debugging/domain/{seed}").getrandbits(63)
    cases = []
    mutations = (
        ('sorted(journal["events"], key=lambda row: row["id"])', 'journal["events"]'),
        ('amendment["mode"] == "posted"', 'amendment["mode"] in ("posted", "draft")'),
        ('snapshots[amendment["watch"]]', 'snapshots[event["parent"]]'),
        ('max(applicable, key=', 'min(applicable, key='),
        ('snapshots[event["parent"]][1]', 'snapshots[0][1]'),
    )
    correct_journal = inspect.getsource(_journal)
    buggy_journal = correct_journal
    for target, replacement in mutations[1:]:
        buggy_journal = buggy_journal.replace(target, replacement, 1)

    for base, spec in zip(domain.generate(mixed_seed), domain._SPECS):
        rng = random.Random(f"NOEMA/v5/debugging/{seed}/{base['id']}")
        hidden_records = base["_hidden_tests"]
        public_records = base["_public_tests"]
        identifier = base["id"]

        def evaluate(record):
            return domain._oracle(identifier, record)

        public, hidden = [], []
        for slot in range(26):
            records = ([*public_records, domain._random_test(identifier, rng, slot)]
                       if slot < 3 else rng.sample(hidden_records, 4))
            rng.shuffle(records)
            journal = _make_journal(records, [evaluate(record) for record in records], rng, signal=signal)
            (public if slot < 3 else hidden).append(journal)
        public_expected = [_journal(entry, evaluate, signal=signal) for entry in public]
        hidden_expected = [_journal(entry, evaluate, signal=signal) for entry in hidden]
        for offset in range(0, len(hidden), 5):
            if len(json.dumps({"tests": hidden[offset:offset+5]}, ensure_ascii=False).encode()) > 60_000:
                raise ValueError(f"{identifier}: journal exceeds sandbox fixture capacity")

        source = _extend_source(base["_reference_source"], correct_journal, signal)
        buggy = _extend_source(base["_buggy_source"], buggy_journal, signal)
        mutants = tuple(_extend_source(base["_reference_source"], correct_journal.replace(target, replacement, 1), signal)
                        for target, replacement in mutations)
        mutants += tuple(_extend_source(mutant, correct_journal, signal) for mutant in base["_negative_mutants"])
        examples = "\n".join(f"{json.dumps(entry, ensure_ascii=False)} -> {json.dumps(answer, ensure_ascii=False)}"
                             for entry, answer in zip(public, public_expected))
        cases.append({
            **base, "seed": seed, "version": "5.0", "max_tokens": 7500,
            "prompt": f"Python debugging task {identifier}: {base['title']}\n\n"
                      f"Domain contract: {spec['description']}\n\n{journal_contract}\n\n"
                      f"Buggy program:\n```python\n{buggy}```\nPublic examples:\n{examples}\n"
                      "Return the complete corrected Python source only. Use the standard library.",
            "metadata": {**base["metadata"], "task_type": "conditional_version_journal"},
            "_reference_source": source, "_buggy_source": buggy, "_negative_mutants": mutants,
            "_public_tests": public, "_hidden_tests": hidden,
            "_public_expected": public_expected, "_hidden_expected": hidden_expected,
        })
    return cases


reference = domain.reference
def grade(case, response):
    return domain.grade(case, response, include_public=False)
