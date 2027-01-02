"""Reconcile temporal archives with contested evidence and scarce endorsement capacity."""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations

from benchmark.long_context import _SIZES
from benchmark.v52.long_context import _moves
from benchmark.v53.long_context import _archive, _decoy, _repair, _RULES as ARCHIVE_RULES
from benchmark.v54.common import compact, grade, reference, seeded, structured


def _allocate(header, candidates):
    seats = sorted(header["capacity"])
    position = {seat: i for i, seat in enumerate(seats)}
    capacities = tuple(header["capacity"][seat] for seat in seats)
    slots = sorted(candidates)

    @lru_cache(maxsize=None)
    def optimize(index, remaining):
        if index == len(slots):
            return (0, 0, 0, 0), ()
        key = slots[index]
        options = [optimize(index + 1, remaining)]
        for row, approvals, authority in candidates[key]:
            for a, b in combinations(approvals, 2):
                i, j = position[a], position[b]
                if not remaining[i] or not remaining[j]:
                    continue
                updated = list(remaining)
                updated[i] -= 1
                updated[j] -= 1
                rest, chosen = optimize(index + 1, tuple(updated))
                gain = (1, len(approvals), authority, row["revision"])
                rank = tuple(metric - credit for metric, credit in zip(rest, gain))
                options.append((rank, ((key, row["receipt"], a, b),) + chosen))
        return min(options)

    rank, plan = optimize(0, capacities)
    optimize.cache_clear()
    return [-val for val in rank], plan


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
        candidates = defaultdict(list)
        by_receipt = {}
        for transfer in transfers:
            day = transfer["day"]
            if day > cutoff:
                continue
            receipt = transfer["receipt"]
            grant = latest("grant", transfer["issuer"], day)
            slot = canonical(transfer["key"], day)
            if grant is None or grant["value"] <= 0 or slot is None:
                continue
            approvals = set()
            for signer in header["signers"]:
                if signer == blocked:
                    continue
                approval = latest("review", receipt, cutoff, signer)
                if approval is None or policy not in approval["permits"]:
                    continue
                seat = latest("seat", signer, approval["day"])
                if seat is not None and seat["value"] is not None:
                    approvals.add(seat["value"])
            if len(approvals) >= 2:
                candidates[slot].append((transfer, sorted(approvals), grant["value"]))
                by_receipt[receipt] = transfer
        objective, plan = _allocate(header, candidates)
        balances = header["opening"].copy()
        trace = {}
        for book, receipt, a, b in plan:
            row = by_receipt[receipt]
            balances[row["source"]] -= row["amount"]
            balances[row["target"]] += row["amount"]
            trace[book] = [receipt, [a, b]]
        return {"balances": balances, "winners": trace, "rank": objective}

    return [
        [view(cut, policy, None), view(cut, policy, blocked)]
        for cut, policy, blocked in zip(header["cutoffs"], header["policies"], header["recusals"])
    ]


_RESERVATION = "Reserve one common primary move" + ARCHIVE_RULES.split("Reserve one common primary move", 1)[1]
_RULES = (
    ARCHIVE_RULES.split("Among eligible transfers resolving to the same final BOOK key", 1)[0]
    + """Choose the evidence and transfers JOINTLY in each view. Choose at most
one eligible transfer per final BOOK. For every selected transfer, reserve
exactly two distinct supporting seats. One seat can only be reserved for
up to header.capacity[seat] transfers in this view. The same seat has its
full capacity again in every other view. Assigned seats must come from
the counted reviews after the time and recusal filters above.

Maximize in order: number of selected transfers, sum of distinct supporting
seat counts of the selected transfers (including valid unreserved seats),
sum of issuer grant values, then sum of selected revisions. Break ties
lexicographically by the sorted array of [BOOK,receipt,smaller seat,larger seat].
Apply each chosen transfer once, starting from opening. Return snapshot_1,
snapshot_2, snapshot_3. Each is [normal,challenged]. Each view is
{"balances":{},"winners":{BOOK:[receipt,[smaller_seat,larger_seat]]},
"rank":[books,total_support,total_authority,total_revisions]}.

"""
    + _RESERVATION
)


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
        scope = f"REG-{rng.randrange(1000,9000)}"
        accounts = list("ABCDE")
        signers = [f"Q{i}" for i in range(5)]
        names = 5 if nominal == 8000 else 5 + index // 3
        for _ in range(45):
            relevant = _archive(rng, scope, accounts, names, signers)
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
                "capacity": {f"Seat{i}": rng.choice((1, 1, 2, 2, 3)) for i in range(4)},
            }
            panels = _snapshots(relevant, header)
            if not all(normal["winners"] for normal, _ in panels) or sum(a != b for a, b in panels) < 2:
                continue
            unlimited = {**header, "capacity": {seat: names for seat in header["capacity"]}}
            relaxed = _snapshots(relevant, unlimited)
            if all(a["rank"] == b["rank"] for pair, other in zip(panels, relaxed) for a, b in zip(pair, other)):
                continue
            repair = _repair(header, panels)
            if repair is not None and max(repair["total_gaps"]) > 0:
                break
        else:
            raise ValueError(f"No nondegenerate shared-seat archive for {identifier}/{seed}")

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
        answer["repair"] = repair
        case = structured(
            identifier,
            "long_context",
            seed,
            "Contested archives with shared endorsement capacity",
            "archive_capacity",
            _RULES,
            header,
            answer,
            max_tokens=22000,
            timeout=900,
            metadata={"target_tokens": nominal, "archive_entries": len(archive)},
        )
        case["prompt"] += "\n\nBEGIN ARCHIVE (one JSON object per line)\n" + "\n".join(archive) + "\nEND ARCHIVE"
        case["metadata"]["document_chars"] = len(case["prompt"])
        tasks.append(case)
    return tasks
