"""Reconcile three archival snapshots and solve a coupled repair problem."""

from itertools import product

from benchmark.long_context import _SIZES
from benchmark.v52.common import compact, grade, reference, seeded, structured


def _chronology(archive, header):
    scope = header["scope"]
    rows = [row for row in archive if row["scope"] == scope]
    amounts = header["opening"]
    snapshots = []
    for cutoff, policy in zip(header["cutoffs"], header["policies"]):

        def latest(kind, key, time):
            return max(
                (row for row in rows if row["kind"] == kind and row["key"] == key and row["day"] <= time),
                key=lambda row: (row["day"], row["seq"]),
                default=None,
            )

        winners = {}
        for row in rows:
            if row["kind"] != "transfer" or row["day"] > cutoff:
                continue
            review = latest("review", row["receipt"], cutoff)
            grant = latest("grant", row["issuer"], row["day"])
            alias = latest("alias", row["key"], row["day"])
            if review is None or policy not in review["permits"]:
                continue
            if grant is None or grant["value"] < 1 or alias is None or alias["value"] is None:
                continue
            rank = (grant["value"], row["revision"], row["day"], row["receipt"])
            canonical = alias["value"]
            if canonical not in winners or rank > winners[canonical][0]:
                winners[canonical] = rank, row

        balance = dict(amounts)
        for _, row in winners.values():
            balance[row["source"]] -= row["amount"]
            balance[row["target"]] += row["amount"]
        snapshots.append(
            {"balances": balance, "winners": {key: pair[1]["receipt"] for key, pair in winners.items()}}
        )
    return snapshots


def _repairs(header, snapshots):
    def effect(state, primary, backup):
        balances = state["balances"].copy()
        for move in (primary, backup):
            balances[move["source"]] -= move["amount"]
            balances[move["target"]] += move["amount"]
        return [max(0, floor - balances[key]) for key, floor in header["floors"].items()]

    outcomes = []
    for primary in header["primary"]:
        options = [
            [
                backup
                for backup in header["backup"]
                if backup["channel"] != primary["channel"]
                and backup["channel"] != blocked
                and primary["crew"] != backup["crew"]
            ]
            for blocked in header["closed_backup_channels"]
        ]
        for backups in product(*options):
            if len({move["id"] for move in backups}) != len(backups):
                continue
            fees = primary["fee"] + sum(move["fee"] for move in backups)
            if fees > header["budget"]:
                continue
            gaps = [effect(state, primary, backup) for state, backup in zip(snapshots, backups)]
            stats = {
                "worst": max(map(max, gaps)),
                "volume": sum(map(sum, gaps)),
                "spread": max(map(sum, gaps)) - min(map(sum, gaps)),
                "fees": fees,
            }
            ids = [primary["id"], *(move["id"] for move in backups)]
            outcomes.append(([stats[key] for key in header["priorities"]], ids))
    if not outcomes:
        return None
    objective, ids = min(outcomes)
    return {"objective": objective, "moves": ids}


_RULES = """Reconstruct three snapshots in header order. Archive lines are unordered.
Use the EXACT scope for all records. Other scopes reuse every identifier.
For grant, alias and review, use the row of the given kind and key with
maximum (day,seq) at or before the specified time. A grant key is an issuer,
an alias key is a transfer key, and a review key is a transfer receipt.

At each cutoff, consider transfers dated by that cutoff. Find the alias and
grant at the TRANSFER day, and the review at the SNAPSHOT cutoff. Require
all three rows, a non-null alias value, a positive grant value and the
snapshot's policy in the review's permits. Group permitted transfers by
canonical ID (alias value). Retain the greatest (grant value, revision,
transfer day, receipt), with lexicographic receipt tie-break. Start each
snapshot from opening and apply its winning transfers source -> target.
Return balances and canonical-ID-to-receipt winners for each snapshot.

Reserve exactly one primary move for all snapshots. Reserve one backup for
each snapshot. All three backup IDs must differ, even though only one is
used per scenario. In each scenario its backup channel must differ from
both the primary channel and that snapshot's closed backup channel.
Its crew must also differ from the primary crew. Total fee for the four
reservations must be at most budget. Fees never change balances.
In each snapshot apply primary and its own backup to a fresh copy. A gap
is max(0, floor-balance) for each account in each repaired snapshot.

Metrics: worst = largest individual gap, volume = sum of all gaps,
spread = largest snapshot gap sum minus smallest snapshot gap sum,
fees = sum of all four reservation fees. Minimize the metric vector
lexicographically in header.priorities order, breaking ties by the
lexicographically smallest move ID vector [primary, backup1, backup2, backup3].
Return {"answer":{"snapshots":[{"balances":{},"winners":{}},...],
"repair":{"moves":[...],"objective":[...]}}}. Archive order carries no evidence."""


def _relevant(rng, scope, accounts, transfers):
    rows = []
    names = [f"ID{i:02d}" for i in range(transfers)]
    for issuer in range(5):
        for day in (0, 13, 23, 34):
            rows.append(
                {
                    "kind": "grant",
                    "key": f"ISS{issuer}",
                    "day": day + rng.randrange(3),
                    "seq": 0,
                    "value": rng.randrange(0 if day else 1, 8),
                }
            )
    for index, name in enumerate(names):
        for day in (0, 16, 29):
            row = {
                "kind": "alias",
                "key": name,
                "day": day + rng.randrange(3),
                "seq": 0,
                "value": f"CASE{(index + rng.randrange(3)) % transfers:02d}",
            }
            rows.append(row)
            if day and rng.randrange(3) == 0:
                rows.append({**row, "seq": 1, "value": None})
        for revision in range(4):
            receipt = f"R{index:02d}-{revision}-{rng.randrange(100, 999)}"
            day = 5 + revision * 8 + rng.randrange(7)
            source, target = rng.sample(accounts, 2)
            rows.append(
                {
                    "kind": "transfer",
                    "key": name,
                    "receipt": receipt,
                    "day": day,
                    "revision": revision,
                    "issuer": f"ISS{rng.randrange(5)}",
                    "source": source,
                    "target": target,
                    "amount": rng.randrange(1, 19),
                }
            )
            for seq, when in enumerate((day + 1, day + rng.randrange(2, 8), day + rng.randrange(7, 16))):
                rows.append(
                    {
                        "kind": "review",
                        "key": receipt,
                        "day": when,
                        "seq": seq,
                        "permits": rng.sample(["P", "Q", "Z"], rng.randrange(4)),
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
    else:
        altered["value"] = f"CASE{rng.randrange(20):02d}"
    return altered


def _moves(rng, prefix, count, accounts):
    moves = []
    for index in range(count):
        source, target = rng.sample(accounts, 2)
        moves.append(
            {
                "id": f"{prefix}{index:02d}",
                "crew": rng.randrange(3),
                "channel": index % 4,
                "source": source,
                "target": target,
                "amount": rng.randrange(2, 17),
                "fee": rng.randrange(1, 10),
            }
        )
    return moves


def generate(seed):
    tasks = []
    priorities = (("worst", "volume", "fees"), ("volume", "spread", "fees"), ("spread", "worst", "volume", "fees"))
    for index, nominal in enumerate(_SIZES):
        identifier = f"L{index+1:02d}"
        rng = seeded(seed, identifier)
        scope = f"REG-{rng.randrange(1000, 9000)}"
        accounts = list("ABCDE")
        for _ in range(20):
            relevant = _relevant(rng, scope, accounts, 7 + index // 3)
            header = {
                "scope": scope,
                "cutoffs": [18, 30, 43],
                "policies": rng.sample(["P", "Q", "Z"], 3),
                "opening": {key: rng.randrange(16, 38) for key in accounts},
                "floors": {key: rng.randrange(13, 30) for key in accounts},
                "primary": _moves(rng, "M", 8, accounts),
                "backup": _moves(rng, "B", 11, accounts),
                "closed_backup_channels": rng.sample(range(4), 3),
                "budget": rng.randrange(19, 26),
                "priorities": list(priorities[index // 5]),
            }
            snapshots = _chronology(relevant, header)
            repair = _repairs(header, snapshots)
            if repair and all(state["winners"] for state in snapshots) and repair["objective"][0] > 0:
                break
        else:
            raise ValueError(f"No nondegenerate archive for {identifier}/{seed}")

        archive = [compact(row) for row in relevant]
        scopes = [f"{scope[:-1]}{digit}" for digit in range(10) if not scope.endswith(str(digit))]
        chars = sum(len(line) + 1 for line in archive)
        target = nominal * 3 - len(_RULES) - len(compact(header))
        while chars < target:
            row = _decoy(rng.choice(relevant), rng.choice(scopes), rng)
            line = compact(row)
            archive.append(line)
            chars += len(line) + 1
        rng.shuffle(archive)
        case = structured(
            identifier,
            "long_context",
            seed,
            "Three-snapshot archive and crew reservations",
            "alias_authority_joint_recourse",
            _RULES,
            header,
            {"snapshots": snapshots, "repair": repair},
            max_tokens=16000,
            timeout=900,
            metadata={"target_tokens": nominal, "archive_entries": len(archive)},
        )
        case["prompt"] += "\n\nBEGIN ARCHIVE (one JSON object per line)\n" + "\n".join(archive) + "\nEND ARCHIVE"
        case["metadata"]["document_chars"] = len(case["prompt"])
        tasks.append(case)
    return tasks
