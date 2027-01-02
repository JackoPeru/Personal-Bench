"""Debug certificate journals that keep expiring evidence and must survive a recusal."""

import inspect

from benchmark import debugging as domain
from benchmark.v52.debugging import _signal
from benchmark.v54.common import compact, seeded


def _journal(data, solve):
    from collections import Counter, defaultdict

    records = [solve(row) for row in data["records"]]
    quorum = data["quorum"]

    def view(history, cut, excluded):
        active = defaultdict(list)
        for slot, signer, revision, record, expires in history:
            if signer != excluded and expires > cut:
                active[slot, signer].append((revision, record))
        votes = Counter()
        for (slot, _), postings in active.items():
            top = max(revision for revision, _ in postings)
            choices = {record for revision, record in postings if revision == top}
            if len(choices) == 1 and -1 not in choices:
                votes[slot, top, next(iter(choices))] += 1
        ranked = defaultdict(list)
        for (slot, revision, record), voters in votes.items():
            if voters >= quorum:
                ranked[slot].append((revision, record))
        effective = {}
        for slot, candidates in ranked.items():
            top = max(revision for revision, _ in candidates)
            effective[slot] = top, sorted(record for revision, record in candidates if revision == top)
        return effective

    snapshots = {0: set()}
    committed = {0: True}
    for entry in sorted(data["journal"], key=lambda row: row["id"]):
        day = entry["day"]
        merged = set().union(*(snapshots[i] for i in entry["parents"]))
        before = view(merged, day, None)
        proposed = set(merged)
        for slot, issuer, rev, index, expiry, guard in entry["edits"]:
            if guard is not None:
                anchor, mod, residue = guard
                if anchor not in before or len(before[anchor][1]) != 1:
                    continue
                found = before[anchor][1][0]
                if _signal(records[found]) % mod != residue:
                    continue
            proposed.add((slot, issuer, rev, index, expiry))
        accepted = all(
            sum(len(values) == 1 for _, values in view(proposed, day, barred).values()) >= entry["min_live"]
            for barred in [None, *entry["challenge"]]
        )
        key = entry["id"]
        committed[key] = accepted
        snapshots[key] = proposed if accepted else merged

    answer = []
    for version, cut, excluded, slots in data["queries"]:
        snapshot = view(snapshots[version], cut, excluded)
        selected = {}
        conflicts = []
        for slot in sorted(set(slots)):
            if slot in snapshot:
                revision, values = snapshot[slot]
                if len(values) == 1:
                    index = values[0]
                    selected[slot] = [revision, index, records[index]]
                else:
                    conflicts.append([slot, revision, values])
        answer.append({"committed": committed[version], "selected": selected, "conflicts": conflicts})
    return answer


_RULES = """Fix the complete Python source. solve(data: str) -> str reads
{"tests":[dossier,...]} and returns one result array per dossier.
Evaluate each entry in dossier.records using the domain contract below.
Record indices are zero-based. Journal rows have id, day, parents,
edits, min_live and challenge. Start from empty version 0, committed.
Process rows by increasing ID; all parents are earlier. The merged history
is the set-union of all postings from the parents, including inactive ones.
Never mutate a parent. An edit [slot,signer,revision,index,expires,guard]
adds a posting once when its guard passes. Index -1 is a withdrawal.

To read a history at cut, ignore postings with expires <= cut and those
from a signer excluded in that view. Per (slot,signer), inspect only the
highest LIVE revision. That signer abstains on any withdrawal or different
record indices tied at that revision. Identical surviving votes count once
for the signer. Lower revisions can become usable again after expiry.
Each record index can qualify only with quorum different signers at
the SAME revision. A slot uses its highest QUALIFYING revision. A conflict
has more than one qualifying index at that revision. Preserve both the
conflicts and the inactive evidence for future reads.

Guards see the merged, no-recusal state at the journal row's day, before
any local edit. A null guard passes. For [slot,divisor,remainder] require
a unique effective record in that slot and its domain-result signal
modulo divisor must equal remainder. Signal: null -> 2, false -> 3,
true -> 4, integer -> itself, string -> Unicode code point sum, array
-> weighted sum of item signals with one-based indices, object ->
signal of [key,value] pairs sorted by key.

Tentatively add all passing edits. Count unique effective slots at the
row's day in the proposed history, once with no exclusion and once with
EACH listed challenge signer excluded separately. If ANY of those views
has fewer than min_live, roll back every local posting and report
committed=false. The parent merge always stands. Otherwise keep all
postings and report committed=true. Exclusions only affect that view.

A query [version,cut,excluded,slots] uses the selected committed history
at cut, which is at least the version day. Null excludes nobody.
Return {"committed":boolean,"selected":{slot:[revision,index,domain_result]},
"conflicts":[[slot,revision,sorted_indices],...]}. Include only listed slots;
omit absent slots. Sort conflicts by slot and ignore duplicate slot names.
Answer in query order."""


_MUTATIONS = (
    ("expires > cut", "expires >= cut"),
    ("signer != excluded", "True"),
    ("top = max(revision for revision, _ in postings)", "top = min(revision for revision, _ in postings)"),
    ("and -1 not in choices", ""),
    ("voters >= quorum", "voters > quorum"),
    ('[None, *entry["challenge"]]', "[None]"),
    ("proposed if accepted else merged", "proposed"),
)


def _fixture(identifier, rng, level):
    size = 6 + level // 2
    records = [
        domain._random_test(identifier, rng, -i - 1 if identifier == "D05" and i % 2 == 0 else i + level)
        for i in range(size)
    ]
    a, b, c, d, e, f, g, h = [f"O{i}" for i in rng.sample(range(10, 99), 8)]
    anchor, gate, bridge, spare = [f"S{i}" for i in rng.sample(range(10, 99), 4)]
    slots = [anchor, gate, bridge, spare]
    mod = 17 + level
    residue = _signal(domain._oracle(identifier, records[0])) % mod
    root = [[anchor, issuer, 3, 0, 20, None] for issuer in [a, b, c]]
    root.extend([gate, issuer, 2, 1, 20, None] for issuer in [a, b, c])
    shield = [[bridge, signer, 4, 3, 18, [anchor, mod, residue]] for signer in [g, h, c]]
    events = [
        (1, [0], 2, [a], root),
        (2, [1], 0, [], [[anchor, a, 5, 2, 5, None], [anchor, b, 5, 2, 5, None], *shield]),
        (3, [1], 0, [], [[anchor, d, 5, 4, 8, None], [anchor, e, 5, 4, 8, None]]),
        (
            4,
            [2, 3],
            3,
            [f],
            [
                [spare, g, 4, 5, 20, None],
                [spare, h, 4, 5, 20, None],
                [gate, a, 9, -1, 6, None],
                [gate, b, 9, -1, 6, None],
            ],
        ),
        (5, [3, 4], 4, [f], [[spare, e, 4, 5, 20, None], [spare, f, 4, 5, 20, None], [anchor, e, 7, -1, 7, None]]),
        (6, [1], 0, [], [[gate, a, 8, -1, 9, None], [gate, b, 8, -1, 9, None]]),
        (7, [5, 6], 0, [], [[spare, d, 8, 2, 10, None], [spare, e, 8, 2, 10, None]]),
    ]
    for offset in range(level):
        parents = rng.sample(range(2, len(events) + 1), rng.randrange(1, 4))
        edits = [
            [
                rng.choice(slots),
                rng.choice([a, b, c, d, e, f, g, h]),
                rng.randrange(1, 12),
                rng.randrange(-1, size),
                rng.randrange(12, 21),
                None,
            ]
            for _ in range(3)
        ]
        events.append((8 + offset, parents, rng.randrange(4), rng.sample([a, b, c, d, e, f, g, h], 2), edits))
    ids = [0, *sorted(rng.sample(range(10, 900), len(events)))]
    journal = [
        {
            "id": ids[i],
            "day": day,
            "parents": [ids[v] for v in parents],
            "min_live": floor,
            "challenge": barred,
            "edits": edits,
        }
        for i, (day, parents, floor, barred, edits) in enumerate(events, 1)
    ]
    queries = [
        [ids[2], 4, a, [anchor, bridge]],
        [ids[2], 5, a, [anchor, bridge]],
        [ids[3], 4, None, [anchor, gate]],
        [ids[4], 4, None, slots],
        [ids[5], 5, None, [spare, anchor]],
        [ids[6], 6, None, [gate]],
        [ids[7], 9, h, slots],
        [ids[-1], 12, d, slots],
    ]
    rng.shuffle(journal)
    rng.shuffle(queries)
    return {"quorum": 2, "records": records, "journal": journal, "queries": queries}


def generate(seed):
    tasks = []
    helper = inspect.getsource(_signal) + "\n\n" + inspect.getsource(_journal)
    for spec in domain._SPECS:
        identifier = spec["id"]
        rng = seeded(seed, identifier)
        wrapper = (
            "\n\ndef solve(data: str) -> str:\n"
            f"    return json.dumps([_journal(row, _v4_d{identifier[1:]}) "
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
            return _journal(dossier, lambda row: domain._oracle(identifier, row))

        public = [_fixture(identifier, seeded(0, identifier, "sample"), 0)]
        hidden = [_fixture(identifier, rng, 1 + index % 4) for index in range(20)]
        public_expected = [evaluate(row) for row in public]
        hidden_expected = [evaluate(row) for row in hidden]
        for offset in range(0, len(hidden), 5):
            payload = compact({"tests": hidden[offset : offset + 5]})
            truth = compact(hidden_expected[offset : offset + 5])
            if max(len(payload.encode()), len(truth.encode())) > 64000:
                raise ValueError(f"{identifier} exceeds sandbox case bounds")
        title = f"Expiring quorum with recusal: {spec['title']}"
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
                "version": "5.4",
                "seed": seed,
                "difficulty": "expert",
                "prompt": prompt,
                "max_tokens": 22000,
                "timeout": 900,
                "metadata": {
                    "task_type": "full_frontier",
                    "family": "expiring_quorum_recusal",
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
