"""Plan before branching into three different clearing policies."""

from collections import Counter
from functools import lru_cache
from itertools import combinations

from benchmark.v53.common import grade, reference, seeded, structured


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

    @lru_cache(maxsize=None)
    def finish(tick, balance, done, scenario):
        if tick == 5:
            return (0, 0, 0), (), balance
        branches = []
        for rank, batch, updated, finished in turn(tick, balance, done, data["scenarios"][scenario]):
            tail, schedule, final = finish(tick + 1, updated, finished, scenario)
            branches.append((tuple(a + b for a, b in zip(rank, tail)), (batch,) + schedule, final))
        return min(branches)

    def evaluate(first, second, opening, following, balance, done):
        prefix = tuple(a + b for a, b in zip(opening, following))
        results = []
        for scenario in range(len(data["scenarios"])):
            score, batches, final = finish(3, balance, done, scenario)
            total = tuple(a + b for a, b in zip(prefix, score))
            results.append((total, batches, final))
        costs = [row[0] for row in results]
        rank = (
            max(row[0] for row in costs),
            sum(row[0] for row in costs),
            max(row[1] for row in costs),
            sum(row[1] for row in costs),
            sum(row[2] for row in costs),
        )
        return rank, (first, second), results

    best = None
    greedy = None
    first_turn = list(turn(1, base, (), None))
    greedy_first = min(first_turn, key=lambda row: row[:2])
    for first_rank, first, before, done in first_turn:
        second_turn = list(turn(2, before, done, None))
        for second_rank, second, after, finished in second_turn:
            scored = evaluate(first, second, first_rank, second_rank, after, finished)
            if best is None or scored < best:
                best = scored
        if first == greedy_first[1]:
            second_rank, second, after, finished = min(second_turn, key=lambda row: row[:2])
            greedy = evaluate(first, second, first_rank, second_rank, after, finished)

    rank, common, results = best
    finish.cache_clear()
    return (
        {
            "rank": rank,
            "common": common,
            "branches": [
                {
                    "batches": batches,
                    "totals": [-score[0], -score[1], score[2]],
                    "balances": dict(zip(accounts, final)),
                }
                for score, batches, final in results
            ],
        },
        greedy[0],
    )


_RULES = """Execute an optimized clearing plan across four ticks. All values
are integers. Resolve orders once before tick 1: the highest non-draft
revision per ID wins. A withdrawn winner never executes. No revision
ties exist. Each remaining posted order may execute once between from
and until inclusive. All its after IDs and no unless IDs must have
executed in EARLIER ticks of the same history.

Choose a subset at each tick. The empty subset is legal. Each non-null
group can be used once in an entire history, including within a tick.
Respect the round capacity count per channel. From each source, pay
an order's amount plus its fee, crediting the target with amount only.
The round's sum of fees must fit fee_cap. For each source with a debit,
free = start balance - floor. The sum of outgoing debits with recycle=false
must fit max(0, free). Total outgoing debits must fit free plus the smaller
of recycle_cap for that account and the total amounts incoming to it
in the same batch. Both limits use the original start balances and the
candidate batch. Commit a feasible batch atomically. Points equal order
points plus round bonus for its channel, and accrue to the order's H or L tier.

Select one common schedule for ticks 1 and 2. At the start of tick 3,
one listed scenario is revealed. It makes one deposit to the named
account BEFORE any tick 3 orders. Across ticks 3 and 4, its blocked
channel cannot execute and orders on the rebate channel pay max(0,fee-2).
Both changes apply in all eligibility and accounting tests. Use the same
common prefix, balances and accepted orders when solving each branch.
The scenarios are separate counterfactual histories.

Rank a complete plan by the ascending five-number vector
[-min H,-sum H,-min L,-sum L,sum fees], over the three terminal histories.
Each H, L and fee total includes both shared ticks. Compare tied plans
by the two sorted common batch ID lists, then the sorted batch ID lists
for ticks 3 and 4 of each branch in scenario order, lexicographically.
An order may wait from one eligible tick to a later one. Optimize the
entire plan jointly. Return rank, common (the two batches), and branches,
one per listed scenario, with batches (two), totals [H,L,fees] and
balances (all accounts after tick 4)."""


def _fixture(rng, index):
    names, channels = list("ABCD"), list("VWX")
    order_ids = [f"Q{i:03d}" for i in rng.sample(range(100, 999), 20)]
    data = {
        "accounts": {name: {"opening": rng.randrange(17, 35), "floor": rng.randrange(4, 9)} for name in names},
        "journal": [],
        "rounds": [],
        "scenarios": [],
    }
    for tick in range(1, 5):
        data["rounds"].append(
            {
                "capacity": {key: rng.randrange(1, 3) for key in channels},
                "fee_cap": rng.randrange(6, 12),
                "bonus": {key: rng.randrange(-4, 5) for key in channels},
                "recycle_cap": {name: rng.randrange(5, 15) for name in names},
            }
        )
        earlier = order_ids[: 5 * (tick - 1)]
        for slot, key in enumerate(order_ids[5 * (tick - 1) : 5 * tick]):
            a, b = rng.sample(names, 2)
            row = {
                "id": key,
                "revision": 3,
                "state": "posted",
                "from": tick,
                "until": min(4, tick + int(slot in (2, 4))),
                "source": a,
                "target": b,
                "amount": rng.randrange(5, 18),
                "fee": rng.randrange(1, 6),
                "channel": channels[slot % 3],
                "tier": "H" if (tick + slot + index) % 3 else "L",
                "points": rng.randrange(2, 16),
                "group": f"G{slot}" if slot in (0, 3) and rng.random() < 0.65 else None,
                "after": [rng.choice(earlier)] if earlier and slot == 1 else [],
                "unless": [rng.choice(earlier)] if earlier and slot == 4 else [],
                "recycle": slot % 2 == 0,
            }
            data["journal"].append(row)
            if slot in (0, 2):
                data["journal"].append({**row, "revision": 7, "state": "draft", "points": 90})
            if slot == 1:
                data["journal"].append({**row, "revision": 1, "amount": 1})
            if slot == 3 and (tick + index) % 2 == 0:
                data["journal"].append({**row, "revision": 5, "state": "withdrawn"})
    for blocked in rng.sample(channels, 3):
        data["scenarios"].append(
            {
                "blocked": blocked,
                "rebate": rng.choice([key for key in channels if key != blocked]),
                "account": rng.choice(names),
                "deposit": rng.randrange(7, 18),
            }
        )
    rng.shuffle(data["journal"])
    return data


def generate(seed):
    tasks = []
    for index in range(5):
        identifier = f"I{index+1:02d}"
        rng = seeded(seed, identifier)
        for _ in range(40):
            data = _fixture(rng, index)
            answer, greedy = _plan(data)
            if answer["rank"] < greedy and len({row["batches"] for row in answer["branches"]}) >= 2:
                break
        else:
            raise ValueError(f"No nondegenerate clearing plan for {identifier}/{seed}")
        tasks.append(
            structured(
                identifier,
                "instruction_following",
                seed,
                "Coupled clearing before policy revelation",
                "clearing_with_wait_and_recourse",
                _RULES,
                data,
                answer,
                max_tokens=17000,
                timeout=720,
            )
        )
    return tasks
