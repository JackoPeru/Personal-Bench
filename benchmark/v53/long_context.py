"""Temporal chain-of-title and robust repairs across contested snapshots."""

from collections import defaultdict
from itertools import product

from benchmark.long_context import _SIZES
from benchmark.v52.long_context import _moves
from benchmark.v53.common import compact, grade, reference, seeded, structured


def _snapshots(archive, header):
    history = defaultdict(list)
    transfers = []
    for row in archive:
        if row["scope"] != header["scope"]:
            continue
        if row["kind"] == "transfer":
            transfers.append(row)
        else:
            history[row["kind"], row["key"], row.get("signer")].append(row)
    for rows in history.values():
        rows.sort(key=lambda row: (row["day"], row["seq"]), reverse=True)

    def latest(kind, key, day, signer=None):
        return next((row for row in history[kind, key, signer] if row["day"] <= day), None)

    def canonical(key, day):
        seen = set()
        while not key.startswith("BOOK"):
            if key in seen:
                return None
            seen.add(key)
            alias = latest("alias", key, day)
            if alias is None or alias["value"] is None:
                return None
            key = alias["value"]
        return key

    def view(cutoff, policy, blocked):
        winners = {}
        for transfer in transfers:
            day = transfer["day"]
            if day > cutoff:
                continue
            receipt = transfer["receipt"]
            grant = latest("grant", transfer["issuer"], day)
            slot = canonical(transfer["key"], day)
            if grant is None or grant["value"] <= 0 or slot is None:
                continue
            available = {}
            for signer in header["signers"]:
                if signer == blocked:
                    continue
                approval = latest("review", receipt, cutoff, signer)
                if approval is None or policy not in approval["permits"]:
                    continue
                seat = latest("seat", signer, approval["day"])
                if seat is None or seat["value"] is None:
                    continue
                name = seat["value"]
                evidence = (approval["day"], approval["seq"], signer)
                if name not in available or evidence > available[name]:
                    available[name] = evidence
            if len(available) < 2:
                continue
            rank = (len(available), grant["value"], transfer["revision"], day, receipt)
            if slot not in winners or rank > winners[slot][0]:
                winners[slot] = rank, transfer, sorted(available)

        balances = header["opening"].copy()
        trace = {}
        for slot, (_, row, seats) in winners.items():
            balances[row["source"]] -= row["amount"]
            balances[row["target"]] += row["amount"]
            trace[slot] = [row["receipt"], seats]
        return {"balances": balances, "winners": trace}

    return [
        [view(cut, policy, None), view(cut, policy, blocked)]
        for cut, policy, blocked in zip(header["cutoffs"], header["policies"], header["recusals"])
    ]


def _repair(header, panels):
    def effect(balances, one, two):
        balance = balances.copy()
        for move in [one, two]:
            balance[move["source"]] -= move["amount"]
            balance[move["target"]] += move["amount"]
        return [max(0, floor - balance[key]) for key, floor in header["floors"].items()]

    feasible = []
    for primary in header["primary"]:
        options = [
            [
                backup
                for backup in header["backup"]
                if backup["channel"] not in (closed, primary["channel"]) and backup["crew"] != primary["crew"]
            ]
            for closed in header["closed_channels"]
        ]
        for backups in product(*options):
            if len({move["id"] for move in backups}) != len(backups):
                continue
            fee = primary["fee"] + sum(move["fee"] for move in backups)
            if fee > header["budget"]:
                continue
            branches = [
                [effect(state["balances"], primary, backup) for state in boards]
                for backup, boards in zip(backups, panels)
            ]
            totals = [sum(gaps) for pair in branches for gaps in pair]
            worst = max(max(gaps) for pair in branches for gaps in pair)
            impact = max(abs(totals[i] - totals[i + 1]) for i in range(0, len(totals), 2))
            values = {"worst": worst, "total": sum(totals), "impact": impact, "fee": fee}
            rank = [values[key] for key in header["priorities"]]
            feasible.append((rank, [primary["id"], *(move["id"] for move in backups)], totals))
    if not feasible:
        return None
    rank, moves, totals = min(feasible)
    return {"rank": rank, "moves": moves, "total_gaps": totals}


_RULES = """Use exactly the header scope. Archive lines are unordered. For
each record kind and key, latest means greatest (day,seq) at or before
the specified time. For reviews calculate latest separately for each
(receipt, signer). Other scopes reuse the same names.

For each cutoff and policy build a normal snapshot and a challenged
snapshot. A transfer is considered only when its day <= cutoff. Use the
issuer's latest grant on the TRANSFER day and require positive grant value.
Resolve its key by following alias links, looking up each latest alias at
that SAME transfer day. A key beginning BOOK is final. A missing link, a
null alias value or a repeated key invalidates the transfer.

For each signer in header.signers, take the latest review by the SNAPSHOT
cutoff for the transfer receipt. Count the review only if its permits
include the snapshot policy. Resolve that signer's seat by its latest seat
row on the REVIEW day. A null or missing seat gives no vote. Count distinct
seat IDs, not signers. At least two seats must support the transfer.
In the challenged snapshot, exclude the signer's entire review history
when its name equals the corresponding recusals entry, then repeat every
other rule from scratch. Normal snapshots exclude nobody.

Among eligible transfers resolving to the same final BOOK key, choose
the largest (distinct seat count, grant value, revision, transfer day,
receipt ID), with receipt ordered lexicographically. Start each snapshot
from opening. Apply each winner exactly once as source-to-target amount.
For each of three cutoffs return snapshot_1, snapshot_2, snapshot_3,
respectively. Each is a two-element array [normal,challenged].
A view is {"balances":{...},"winners":{BOOK:[receipt,[sorted_supporting_seats]]}}.

Reserve one common primary move and, for each cutoff, one backup used
in BOTH views at that cutoff. All three backup IDs must differ. Each
backup's channel must differ from the primary channel and that cutoff's
closed channel. Each backup's crew must differ from the primary crew.
Pay all four fees in budget. For every view, apply its primary and backup
to a fresh copy. Gap of an account is max(0,floor-balance) after the moves.
worst = max individual gap across the six views. total = sum of all gaps.
impact = largest absolute difference of gap sums between the two views of
one cutoff. fee = cost of the four reservations. Minimize [metric values
in priorities order], then [primary ID,backup IDs in cutoff order] lexically.
Return repair={rank,moves,total_gaps}. total_gaps is the six view gap sums
in cutoff order, normal first then challenged for each."""


def _archive(rng, scope, accounts, names, signers):
    rows = []
    for index in range(5):
        for day in (0, 12, 24, 35):
            rows.append(
                {
                    "kind": "grant",
                    "key": f"ISS{index}",
                    "day": day + rng.randrange(3),
                    "seq": 0,
                    "value": rng.randrange(0 if day else 1, 8),
                }
            )
    for index, signer in enumerate(signers):
        for day in (0, 17, 29):
            rows.append(
                {
                    "kind": "seat",
                    "key": signer,
                    "day": day + rng.randrange(3),
                    "seq": 0,
                    "value": (
                        f"Seat{index % 4}" if day == 0 else rng.choice([None, *[f"Seat{i}" for i in range(4)]])
                    ),
                }
            )

    for index in range(names):
        primary, alias = f"REF{index:02d}", f"AUX{index:02d}"
        for day in (0, 14, 25):
            rows.extend(
                [
                    {
                        "kind": "alias",
                        "key": primary,
                        "day": day + rng.randrange(2),
                        "seq": 0,
                        "value": f"AUX{(index + rng.randrange(2)) % names:02d}",
                    },
                    {
                        "kind": "alias",
                        "key": alias,
                        "day": day + rng.randrange(2),
                        "seq": 0,
                        "value": f"BOOK{rng.randrange(names):02d}",
                    },
                ]
            )
            if day and rng.random() < 0.25:
                rows.append({**rows[-1], "seq": 1, "value": rng.choice([primary, alias, None])})
        for rev in range(4):
            receipt = f"P{index:02d}{rev}-{rng.randrange(100, 999)}"
            day = 5 + rev * 8 + rng.randrange(6)
            source, target = rng.sample(accounts, 2)
            rows.append(
                {
                    "kind": "transfer",
                    "key": primary,
                    "receipt": receipt,
                    "day": day,
                    "issuer": f"ISS{rng.randrange(5)}",
                    "revision": rev,
                    "source": source,
                    "target": target,
                    "amount": rng.randrange(2, 20),
                }
            )
            for signer in rng.sample(signers, rng.randrange(3, len(signers) + 1)):
                for seq, when in enumerate((day + rng.randrange(1, 4), day + rng.randrange(4, 17))):
                    modes = rng.sample(["P", "Q", "Z"], rng.choice((1, 2, 2, 3)))
                    rows.append(
                        {
                            "kind": "review",
                            "key": receipt,
                            "signer": signer,
                            "day": when,
                            "seq": seq,
                            "permits": modes,
                        }
                    )
    return [{**row, "scope": scope} for row in rows]


def _decoy(row, scope, rng):
    altered = {**row, "scope": scope}
    if row["kind"] == "transfer":
        altered["amount"] = rng.randrange(1, 100)
    elif row["kind"] == "review":
        altered["permits"] = rng.sample(["P", "Q", "Z"], rng.randrange(4))
    elif row["kind"] == "grant":
        altered["value"] = rng.randrange(9)
    elif row["kind"] == "seat":
        altered["value"] = f"Seat{rng.randrange(4)}"
    else:
        altered["value"] = f"BOOK{rng.randrange(10):02d}"
    return altered


def generate(seed):
    tasks = []
    priorities = (
        ("worst", "total", "impact", "fee"),
        ("impact", "worst", "total", "fee"),
        ("total", "impact", "worst", "fee"),
    )
    for index, nominal in enumerate(_SIZES):
        identifier = f"L{index+1:02d}"
        rng = seeded(seed, identifier)
        scope = f"REG-{rng.randrange(1000, 9000)}"
        accounts = list("ABCDE")
        signers = [f"Q{i}" for i in range(5)]
        for _ in range(35):
            relevant = _archive(rng, scope, accounts, 5 + index // 3, signers)
            header = {
                "scope": scope,
                "signers": signers,
                "cutoffs": [18, 30, 43],
                "policies": rng.sample(["P", "Q", "Z"], 3),
                "recusals": rng.sample(signers, 3),
                "opening": {key: rng.randrange(16, 40) for key in accounts},
                "floors": {key: rng.randrange(14, 30) for key in accounts},
                "primary": _moves(rng, "M", 8, accounts),
                "backup": _moves(rng, "B", 11, accounts),
                "closed_channels": rng.sample(range(4), 3),
                "budget": rng.randrange(20, 27),
                "priorities": list(priorities[index // 5]),
            }
            panels = _snapshots(relevant, header)
            if not all(normal["winners"] for normal, _ in panels) or sum(a != b for a, b in panels) < 2:
                continue
            plan = _repair(header, panels)
            if plan is not None and max(plan["total_gaps"]) > 0:
                break
        else:
            raise ValueError(f"No nondegenerate archive for {identifier}/{seed}")

        archive = [compact(row) for row in relevant]
        scopes = [f"{scope[:-1]}{digit}" for digit in range(10) if not scope.endswith(str(digit))]
        count = sum(len(line) + 1 for line in archive)
        target = nominal * 3 - len(_RULES) - len(compact(header))
        while count < target:
            line = compact(_decoy(rng.choice(relevant), rng.choice(scopes), rng))
            archive.append(line)
            count += len(line) + 1
        rng.shuffle(archive)
        answer = {f"snapshot_{i}": pair for i, pair in enumerate(panels, 1)}
        answer["repair"] = plan
        task = structured(
            identifier,
            "long_context",
            seed,
            "Contested archive with time-dependent delegations",
            "multihop_alias_quorum_recusal",
            _RULES,
            header,
            answer,
            max_tokens=20000,
            timeout=900,
            metadata={"target_tokens": nominal, "archive_entries": len(archive)},
        )
        task["prompt"] += "\n\nBEGIN ARCHIVE (one JSON object per line)\n" + "\n".join(archive) + "\nEND ARCHIVE"
        task["metadata"]["document_chars"] = len(task["prompt"])
        tasks.append(task)
    return tasks
