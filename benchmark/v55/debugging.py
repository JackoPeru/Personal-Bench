"""Repair expiring journals with competing atomic transaction bundles."""

import inspect

from benchmark import debugging as domain
from benchmark.v52.debugging import _signal
from benchmark.v54.debugging import _fixture as prior_fixture, _RULES as prior_rules
from benchmark.v55.common import compact, seeded


def _journal(data, solve):
    from collections import Counter, defaultdict
    from itertools import combinations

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
    dispositions = {0: (True, [])}
    for entry in sorted(data["journal"], key=lambda row: row["id"]):
        day = entry["day"]
        merged = set().union(*(snapshots[i] for i in entry["parents"]))
        before = view(merged, day, None)
        ready = []
        for bundle in entry["bundles"]:
            for slot, issuer, revision, index, expiry, guard in bundle["edits"]:
                if guard is not None:
                    anchor, mod, residue = guard
                    if anchor not in before or len(before[anchor][1]) != 1:
                        break
                    found = before[anchor][1][0]
                    if _signal(records[found]) % mod != residue:
                        break
            else:
                ready.append(bundle)
        ready.sort(key=lambda row: row["id"])
        preferred = []
        for n in range(len(ready) + 1):
            for batch in combinations(ready, n):
                fee = sum(row["fee"] for row in batch)
                if fee > entry["cap"] or len({row["lane"] for row in batch}) != n:
                    continue
                rank = (-sum(row["priority"] for row in batch), fee, tuple(row["id"] for row in batch))
                preferred.append((rank, batch))

        key = entry["id"]
        for rank, batch in sorted(preferred):
            proposed = set(merged)
            for bundle in batch:
                proposed.update(tuple(edit[:5]) for edit in bundle["edits"])
            if all(
                sum(len(values) == 1 for _, values in view(proposed, day, barred).values()) >= entry["min_live"]
                for barred in [None, *entry["challenge"]]
            ):
                snapshots[key] = proposed
                dispositions[key] = True, list(rank[2])
                break
        else:
            snapshots[key] = merged
            dispositions[key] = False, []

    answer = []
    for version, cut, excluded, slots in data["queries"]:
        snapshot = view(snapshots[version], cut, excluded)
        selected, conflicts = {}, []
        for slot in sorted(set(slots)):
            if slot in snapshot:
                revision, values = snapshot[slot]
                if len(values) == 1:
                    index = values[0]
                    selected[slot] = [revision, index, records[index]]
                else:
                    conflicts.append([slot, revision, values])
        sealed, bundles = dispositions[version]
        answer.append({"committed": sealed, "bundles": bundles, "selected": selected, "conflicts": conflicts})
    return answer


_RULES = (
    prior_rules.split("Tentatively add all passing edits.", 1)[0].replace(
        "edits, min_live and challenge.", "bundles, cap, min_live and challenge."
    )
    + """Each bundle has id, lane, priority, fee, edits. All its guards must
pass for the bundle to be eligible. A guard sees the original merged
state, even if a different bundle in the same version changes its anchor.
Discard the entire bundle if any one guard fails. Choose a subset of
eligible bundles, with at most one per lane and sum of fees <= cap.
Apply the chosen postings simultaneously. Require at least min_live
unconflicted effective slots at the version day, both normally and
with each challenge signer excluded separately. Exclusions do not
rewrite the stored history.

Minimize [-sum of priorities,sum of fees,sorted bundle IDs] lexicographically
among feasible subsets. The empty subset may be selected. If there is no
feasible subset, retain only the merged parent history, committed=false.
Otherwise add only the selected bundle postings and report committed=true.

A query [version,cut,excluded,slots] uses the selected history at cut,
which is at least the version day. Null excludes nobody. Return
{"committed":boolean,"bundles":[sorted selected bundle IDs],
"selected":{slot:[revision,index,domain_result]},
"conflicts":[[slot,revision,sorted_indices],...]}. Include only listed
slots, omit absent ones, and sort conflicts by slot. Version 0 uses
an empty bundle list. Answer in query order."""
)


_MUTATIONS = (
    ("expires > cut", "expires >= cut"),
    ("signer != excluded", "True"),
    ('fee > entry["cap"]', 'fee >= entry["cap"]'),
    ('len({row["lane"] for row in batch}) != n', "False"),
    ('[None, *entry["challenge"]]', "[None]"),
    ('-sum(row["priority"] for row in batch)', 'sum(row["priority"] for row in batch)'),
)


def _fixture(identifier, rng, level):
    data = prior_fixture(identifier, rng, level)
    if identifier == "D05":
        for record in data["records"]:
            record["operations"] = record["operations"][:18]
    slots = sorted({edit[0] for entry in data["journal"] for edit in entry["edits"]})
    for entry in data["journal"]:
        postings = entry.pop("edits")
        day = entry["day"]
        signers = sorted({edit[1] for edit in postings})
        pieces = [{"id": "CORE", "lane": 0, "priority": 60, "fee": 5, "edits": postings}]
        for i in range(1, 8 if day in (1, 5) else 2):
            # One expired posting still tests the bundle-selection policy without
            # suppressing the long-lived witness votes on the planted history.
            edits = [
                [rng.choice(slots), rng.choice(signers), 20 + i, rng.randrange(len(data["records"])), day, None]
            ]
            pieces.append(
                {
                    "id": f"B{i}",
                    "lane": 1 + (i % 3),
                    "priority": rng.randrange(2, 20),
                    "fee": rng.randrange(1, 5),
                    "edits": edits,
                }
            )
            if day == 1 and i in (1, 4):
                pieces[-1].update(priority=28 - i // 4, fee=1)
        if day in (1, 5):
            pieces.extend(
                [
                    {"id": "B8", "lane": 1, "priority": 25, "fee": 5, "edits": []},
                    {
                        "id": "B9",
                        "lane": 1,
                        "priority": 31,
                        "fee": 7,
                        "edits": [[slots[0], signers[0], 40, -1, day + 2, [slots[0], 1, 1]]],
                    },
                ]
            )
        rng.shuffle(pieces)
        entry["bundles"] = pieces
        entry["cap"] = 9 + level % 2
        if day == 1:
            data["queries"].append([entry["id"], 1, None, []])
    return data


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
        title = f"Contending atomic bundles: {spec['title']}"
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
                "version": "5.5",
                "seed": seed,
                "difficulty": "expert",
                "prompt": prompt,
                "max_tokens": 22000,
                "timeout": 900,
                "metadata": {
                    "task_type": "full_frontier",
                    "family": "atomic_bundle_arbitration",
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
