"""Optimize clearing histories that share a closing order and scarce contingency slots."""

from collections import Counter
from functools import lru_cache
from itertools import combinations, product

from benchmark.v53.instruction_following import _fixture as prior_fixture, _RULES as prior_rules
from benchmark.v54.common import grade, reference, seeded, structured


def _plan(data):
    accounts = sorted(data["accounts"])
    names = {name: index for index, name in enumerate(accounts)}
    floors = [data["accounts"][name]["floor"] for name in accounts]
    base = tuple(data["accounts"][name]["opening"] for name in accounts)
    orders = {}
    for row in data["journal"]:
        name = row["id"]
        if row["state"] != "draft" and (name not in orders or row["revision"] > orders[name]["revision"]):
            orders[name] = row
    active = {name: row for name, row in orders.items() if row["state"] == "posted"}

    def turn(tick, balance, done, scenario):
        rules = data["rounds"][tick - 1]
        finished = set(done)
        consumed = {active[key]["group"] for key in finished} - {None}
        channel_block = None if scenario is None else scenario["blocked"]
        rebate = None if scenario is None else scenario["rebate"]
        if tick == 3 and scenario is not None:
            deposits = balance[names[scenario["account"]]] + scenario["deposit"]
            balance = list(balance)
            balance[names[scenario["account"]]] = deposits
            balance = tuple(balance)
        candidate = sorted(
            name
            for name, row in active.items()
            if name not in finished
            and row["from"] <= tick <= row["until"]
            and row["channel"] != channel_block
            and set(row["after"]) <= finished
            and not set(row["unless"]).intersection(finished)
            and row["group"] not in consumed
        )
        for size in range(len(candidate) + 1):
            for batch in combinations(candidate, size):
                used = Counter(active[key]["channel"] for key in batch)
                if any(count > rules["capacity"].get(channel, 0) for channel, count in used.items()):
                    continue
                groups = [active[key]["group"] for key in batch if active[key]["group"] is not None]
                if len(groups) != len(set(groups)):
                    continue
                outgoing, ordinary, incoming = Counter(), Counter(), Counter()
                fees, high, low = 0, 0, 0
                for key in batch:
                    row = active[key]
                    source, target = names[row["source"]], names[row["target"]]
                    fee = max(0, row["fee"] - int(row["channel"] == rebate) * 2)
                    debit = row["amount"] + fee
                    outgoing[source] += debit
                    incoming[target] += row["amount"]
                    if not row["recycle"]:
                        ordinary[source] += debit
                    fees += fee
                    if row["tier"] == "H":
                        high += row["points"] + rules["bonus"][row["channel"]]
                    else:
                        low += row["points"] + rules["bonus"][row["channel"]]
                if fees > rules["fee_cap"]:
                    continue
                for source, debit in outgoing.items():
                    free = balance[source] - floors[source]
                    credit = min(incoming[source], rules["recycle_cap"][accounts[source]])
                    if ordinary[source] > max(0, free) or debit > free + credit:
                        break
                else:
                    updated = tuple(value + incoming[i] - outgoing[i] for i, value in enumerate(balance))
                    yield (-high, -low, fees), batch, updated, tuple(sorted(finished.union(batch)))

    shared = set(data["closing"])
    metered = {key: 1 << i for i, key in enumerate(data["metered"])}

    @lru_cache(maxsize=None)
    def finish(balance, done, scenario):
        best = {}
        context = data["scenarios"][scenario]
        for score3, batch3, after, accepted in turn(3, balance, done, context):
            for score4, batch4, final, _ in turn(4, after, accepted, context):
                closing = shared.intersection(batch4)
                if len(closing) != 1:
                    continue
                mask = sum(metered.get(key, 0) for key in (*batch3, *batch4))
                total = tuple(a + b for a, b in zip(score3, score4))
                plan = (total, (batch3, batch4), final)
                key = next(iter(closing)), mask
                if key not in best or plan < best[key]:
                    best[key] = plan
        return best

    def evaluate(prefix_score, prefix, choices):
        results = [
            (tuple(a + b for a, b in zip(prefix_score, score)), schedule, final)
            for score, schedule, final in choices
        ]
        totals = [row[0] for row in results]
        rank = (
            max(row[0] for row in totals),
            sum(row[0] for row in totals),
            max(row[1] for row in totals),
            sum(row[1] for row in totals),
            sum(row[2] for row in totals),
        )
        return rank, prefix, tuple(row[1] for row in results), results

    winner = None
    relaxed = None
    for v1, first, before, done in turn(1, base, (), None):
        for v2, second, after, accepted in turn(2, before, done, None):
            prefix_score = tuple(a + b for a, b in zip(v1, v2))
            prefix = first, second
            choices = [finish(after, accepted, scenario) for scenario in range(len(data["scenarios"]))]
            if not all(choices):
                continue
            free = evaluate(prefix_score, prefix, [min(rows.values()) for rows in choices])
            if relaxed is None or free < relaxed:
                relaxed = free
            for closing in sorted(shared):
                options = [
                    [(mask, result) for (key, mask), result in rows.items() if key == closing] for rows in choices
                ]
                for a, b, c in product(*options):
                    if (a[0] & b[0]) or (a[0] & c[0]) or (b[0] & c[0]):
                        continue
                    candidate = evaluate(prefix_score, prefix, [a[1], b[1], c[1]])
                    if winner is None or candidate < winner:
                        winner = candidate
    finish.cache_clear()
    if winner is None:
        return None
    rank, common, _, results = winner
    closing = next(iter(shared.intersection(results[0][1][1])))
    return {
        "rank": rank,
        "common": common,
        "closing": closing,
        "independent_rank": relaxed[0],
        "branches": [
            {
                "batches": batches,
                "totals": [-score[0], -score[1], score[2]],
                "balances": dict(zip(accounts, final)),
            }
            for score, batches, final in results
        ],
    }


_SUBMISSION = """Two additional requirements apply across the three
contingent branches. In tick 4, every branch must execute exactly one ID
from closing, and all three must use the SAME such ID. Consider this
requirement while planning the shared first two ticks. For each ID in
metered, at most ONE of the three hypothetical continuations may execute
it in tick 3 or 4. This is a joint reservation cap, even though only one
scenario actually occurs. The two common earlier ticks remain the same
in all branches, and metered orders are scheduled only at ticks 3 or 4.

Return closing (the common closing ID) and independent_rank as well.
To get independent_rank optimize the full plan again, allowing different
closing IDs in different branches and dropping the metered caps. In this
calculation tick 4 in each branch still requires exactly one closing ID,
and the first two ticks still share a prefix. All other rules are unchanged."""
_RULES = prior_rules + "\n\n" + _SUBMISSION


def _fixture(rng, index):
    data = prior_fixture(rng, index)
    data["rounds"][3]["capacity"]["Z"] = 1
    data["rounds"][3]["bonus"]["Z"] = 0
    data["closing"] = ["K0", "K1", "K2", "K3"]
    earlier = [row["id"] for row in data["journal"] if row["revision"] == 3 and row["from"] <= 2]
    suffix = [row["id"] for row in data["journal"] if row["revision"] == 3 and row["from"] >= 3]
    data["metered"] = sorted(rng.sample(suffix, 5))
    for j, key in enumerate(data["closing"]):
        source, target = rng.sample(list(data["accounts"]), 2)
        data["journal"].append(
            {
                "id": key,
                "revision": 3,
                "state": "posted",
                "from": 4,
                "until": 4,
                "source": source,
                "target": target,
                "amount": 1 if j == 0 else rng.randrange(7, 16),
                "fee": 0 if j == 0 else rng.randrange(1, 5),
                "channel": "Z",
                "tier": "H",
                "points": j * 7 + rng.randrange(1, 5),
                "group": None,
                "after": [] if j < 2 else [rng.choice(earlier)],
                "unless": [],
                "recycle": j % 2 == 0,
            }
        )
    rng.shuffle(data["journal"])
    return data


def generate(seed):
    tasks = []
    for index in range(5):
        identifier = f"I{index+1:02d}"
        rng = seeded(seed, identifier)
        for _ in range(45):
            data = _fixture(rng, index)
            result = _plan(data)
            if result is not None and result["rank"] > result["independent_rank"]:
                break
        else:
            raise ValueError(f"No nondegenerate shared-closing case for {identifier}/{seed}")
        tasks.append(
            structured(
                identifier,
                "instruction_following",
                seed,
                "Coupled clearing with mandatory common closing",
                "shared_closing_quota",
                _RULES,
                data,
                result,
                max_tokens=19000,
                timeout=900,
            )
        )
    return tasks
