"""One allocation across six archival views and a common approval inventory."""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations

from benchmark.long_context import _SIZES
from benchmark.v52.long_context import _moves
from benchmark.v53.long_context import _archive, _decoy, _repair, _RULES as ARCHIVE_RULES
from benchmark.v55.common import compact, grade, reference, seeded, structured


def _allocate(header, views):
    seats = sorted(header["capacity"])
    seat_index = {seat: i for i, seat in enumerate(seats)}
    capacities = tuple(header["capacity"][seat] for seat in seats)
    books = sorted({book for view in views for book in view})
    possibilities = defaultdict(list)
    for position, view in enumerate(views):
        for book, rows in view.items():
            for record, support, authority in rows:
                for a, b in combinations(support, 2):
                    gain = header["weights"][position] * (len(support) * 6 + authority) + record["revision"]
                    possibilities[book].append((position, record["receipt"], a, b, gain))

    @lru_cache(maxsize=None)
    def visit(i, limits, totals):
        if i == len(books):
            return ((0, 0), ()) if min(totals) >= header["minimum_per_cutoff"] else None
        book = books[i]
        options = []
        omitted = visit(i + 1, limits, totals)
        if omitted is not None:
            options.append(omitted)
        for panel, receipt, a, b, gain in possibilities[book]:
            when = panel // 2
            left, right = seat_index[a], seat_index[b]
            if not limits[left] or not limits[right] or totals[when] >= header["limit_per_cutoff"][when]:
                continue
            available = list(limits)
            available[left] -= 1
            available[right] -= 1
            used = list(totals)
            used[when] += 1
            suffix = visit(i + 1, tuple(available), tuple(used))
            if suffix is not None:
                rank, plan = suffix
                options.append(((rank[0] - 1, rank[1] - gain), ((book, panel, receipt, a, b),) + plan))
        return min(options) if options else None

    result = visit(0, capacities, (0, 0, 0))
    visit.cache_clear()
    return result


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
        return candidates

    views = []
    for cutoff, policy, blocked in zip(header["cutoffs"], header["policies"], header["recusals"]):
        views.extend([view(cutoff, policy, None), view(cutoff, policy, blocked)])
    return views


def _build_views(header, views, allocation):
    rank, plan = allocation
    panels = [{"balances": header["opening"].copy(), "winners": {}} for _ in views]
    for book, panel, receipt, a, b in plan:
        record = next(row for row, _, _ in views[panel][book] if row["receipt"] == receipt)
        balances = panels[panel]["balances"]
        balances[record["source"]] -= record["amount"]
        balances[record["target"]] += record["amount"]
        panels[panel]["winners"][book] = [receipt, [a, b]]
    return [-rank[0], -rank[1]], [panels[i : i + 2] for i in range(0, len(panels), 2)]


_RESERVATION = "Reserve one common primary move" + ARCHIVE_RULES.split("Reserve one common primary move", 1)[1]
_RULES = (
    ARCHIVE_RULES.split("Among eligible transfers resolving to the same final BOOK key", 1)[0]
    + """Choose ONE allocation across ALL SIX views, ordered [cutoff 1 normal,
cutoff 1 challenged, cutoff 2 normal, cutoff 2 challenged, cutoff 3 normal,
cutoff 3 challenged]. View indices start at zero. Each final BOOK key can
appear in at most one transfer ACROSS the entire allocation. Every selected
candidate must be eligible in its assigned view according to the filters
above. Assign exactly two distinct supporting seats to each selected
transfer, within that view's available supports. A seat can be assigned at
most capacity[seat] times across all six views together. Each cutoff's two
views together must contain at least minimum_per_cutoff and at most its
limit_per_cutoff selected transfers.

Maximize the number selected, then total quality. A transfer assigned to
view p has quality weights[p] * (6 * count_of_all_its_supporting_seats
+ its_grant_value) + its_revision. Count valid but unassigned seats in
quality. Break ties lexicographically by the sorted array of [BOOK,
view_index,receipt,smaller_assigned_seat,larger_assigned_seat]. Apply
only selected transfers starting each view from opening. Return allocation
as [count,total_quality], and snapshot_1, snapshot_2 and snapshot_3.
Each snapshot is [normal,challenged], each view is
{"balances":{},"winners":{BOOK:[receipt,[smaller_seat,larger_seat]]}}.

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
        names = 5 if nominal == 8000 else 6 + index // 3
        for _ in range(60):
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
                "capacity": {f"Seat{i}": rng.choice((2, 2, 3, 3)) for i in range(4)},
                "minimum_per_cutoff": 1,
                "limit_per_cutoff": [2, 2, 3],
                "weights": rng.choices(range(1, 5), k=6),
            }
            views = _snapshots(relevant, header)
            allocation = _allocate(header, views)
            if allocation is None:
                continue
            loosened = {**header, "capacity": {seat: 2 * names for seat in header["capacity"]}}
            relaxed = _allocate(loosened, views)
            if relaxed[0] == allocation[0]:
                continue
            objective, panels = _build_views(header, views, allocation)
            repair = _repair(header, panels)
            if repair is not None and max(repair["total_gaps"]) > 0:
                break
        else:
            raise ValueError(f"No nondegenerate shared archive allocation for {identifier}/{seed}")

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
        answer.update(allocation=objective, repair=repair)
        case = structured(
            identifier,
            "long_context",
            seed,
            "Shared evidence allocation across six archival views",
            "global_archive_allocation",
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
