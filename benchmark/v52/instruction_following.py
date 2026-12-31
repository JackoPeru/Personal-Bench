"""Simultaneous clearing with policy overrides, reserves and mandatory replays."""

from collections import Counter
from itertools import combinations

from benchmark.v52.common import grade, reference, seeded, structured


def _simulate(data):
    balance = {key: account["opening"] for key, account in data["accounts"].items()}
    accounts = data["accounts"]
    orders = {}
    for row in data["orders"]:
        key = row["id"]
        if row["state"] != "draft" and (key not in orders or row["revision"] > orders[key]["revision"]):
            orders[key] = row
    holds, done, results = {}, set(), []
    total_fees = 0

    for round_ in data["rounds"]:
        tick = round_["tick"]
        holds = {key: row for key, row in holds.items() if row["expires"] > tick}
        holds.update({row["id"]: row for row in data["holds"] if row["starts"] == tick})
        eligible = sorted(
            (
                row
                for row in orders.values()
                if row["tick"] == tick
                and row["state"] == "posted"
                and row["channel"] in round_["capacity"]
                and set(row["after"]) <= done
                and not set(row["unless"]).intersection(done)
            ),
            key=lambda row: row["id"],
        )
        valid = []
        for n in range(len(eligible) + 1):
            for batch in combinations(eligible, n):
                groups = [row["group"] for row in batch if row["group"] is not None]
                release = [row["hold"] for row in batch if row["hold"] is not None]
                if len(groups) != len(set(groups)) or len(release) != len(set(release)):
                    continue
                if any(
                    row["hold"] is not None
                    and (row["hold"] not in holds or holds[row["hold"]]["account"] != row["source"])
                    for row in batch
                ):
                    continue
                load = Counter(row["channel"] for row in batch)
                if any(count > round_["capacity"][key] for key, count in load.items()):
                    continue
                reserve, outgoing, incoming, ordinary = Counter(), Counter(), Counter(), Counter()
                for key, hold in holds.items():
                    if key not in release:
                        reserve[hold["account"]] += hold["units"]
                for row in batch:
                    outgoing[row["source"]] += row["amount"] + row["fee"]
                    incoming[row["target"]] += row["amount"]
                    if not row["recycle"]:
                        ordinary[row["source"]] += row["amount"] + row["fee"]
                if any(
                    ordinary[key] > max(0, balance[key] - accounts[key]["floor"] - reserve[key])
                    or spend
                    > balance[key]
                    + min(incoming[key], round_["recycle_cap"][key])
                    - accounts[key]["floor"]
                    - reserve[key]
                    for key, spend in outgoing.items()
                ):
                    continue
                fees = sum(row["fee"] for row in batch)
                if fees > round_["fee_cap"]:
                    continue
                tiers = Counter()
                for row in batch:
                    tiers[row["tier"]] += row["priority"] + round_["tier_adjustment"][row["channel"]]
                ids = tuple(row["id"] for row in batch)
                rank = (-tiers["H"], -tiers["L"], -len(batch), fees, ids)
                valid.append((rank, outgoing, incoming, release))
        rank, outgoing, incoming, release = min(valid)
        alternate = [entry[0] for entry in valid if round_["barred_in_replay"] not in entry[0][4]]
        replay_rank = min(alternate)
        for key in balance:
            balance[key] += incoming[key] - outgoing[key]
        for key in release:
            del holds[key]
        done.update(rank[4])
        total_fees += rank[3]
        results.append(
            {
                "tick": tick,
                "accepted": list(rank[4]),
                "released": sorted(release),
                "balances": dict(balance),
                "replay": list(replay_rank[4]),
                "replay_priority_loss": [replay_rank[0] - rank[0], replay_rank[1] - rank[1]],
            }
        )
    return {"ticks": results, "total_fees": total_fees, "live_holds": sorted(holds)}


_RULES = """Execute the policy exactly. All amounts are integer. Select the greatest
revision of each order ID among non-draft rows once, before the first tick.
If the winner is withdrawn it never executes. No revision ties exist.
Use rounds in the given order.

At a round remove holds expiring at or before that tick, then open those
starting at this tick. For the next steps use the start balances and the
set of orders already accepted in earlier rounds. Eligible orders are
posted at this tick, on a channel listed in this round's capacity, with
all after IDs and no unless IDs in that earlier set.

Examine subsets of eligible orders. The empty subset is allowed. At most
one order per non-null group and at most capacity[channel] per channel.
A selected order naming a hold must name a live hold on its own source.
Each hold can be released at most once in a subset. Remove all selected
releases provisionally before testing reserves. Each unreleased live hold
reserves its units on its account. Total fees of the subset may not exceed
the round fee_cap.

For each source in the subset compute free = start balance - floor -
unreleased reserves. Each outgoing order costs amount + fee. The sum of
outgoings of orders with recycle=false must fit max(0,free). The sum of
ALL outgoings must fit free + min(recycle_cap for the source, sum of all
amounts it receives in this same subset). Incoming never includes fees.
Apply both tests to every source of a selected order.

For every valid subset, order score is priority + the round's
tier_adjustment for its channel. Prefer largest total H score, then
largest total L score, then most orders, then smallest total fee, then
lexicographically smallest sorted order ID list. The scoring variables
can be negative. Find the winning subset and, independently from the
exact same pre-commit state, the winning replay subset forbidding the
single ID barred_in_replay. The replay has no effect on future rounds.

Commit only the normal winner. Apply all ordinary and recycled debits
and credits, remove released holds and accumulate fees and accepted IDs.
Unselected orders do not roll forward. Include the normal balances after
each commit. For every round return an object with tick, sorted accepted
IDs, sorted released IDs, balances, sorted replay order IDs in replay,
and replay_priority_loss [normal H total minus replay H total, normal L
total minus replay L total]. The latter can contain negative values.
Return answer containing ticks in original order, total_fees, and
live_holds (sorted remaining hold IDs after the final round)."""


def _fixture(rng, index):
    names = list("ABCDE")
    channels = ("V", "W", "X", "Y")
    ids = [f"Q{number:03d}" for number in rng.sample(range(100, 999), 48)]
    accounts = {name: {"opening": rng.randrange(26, 51), "floor": rng.randrange(5, 12)} for name in names}
    orders, holds, rounds = [], [], []
    for tick in range(1, 7):
        start = (tick - 1) * 8
        round_ids = ids[start : start + 8]
        prior_ids = ids[:start]
        capacities = {channel: rng.randrange(1, 4) for channel in channels if (tick + index) % 4 or channel != "X"}
        rounds.append(
            {
                "tick": tick,
                "capacity": capacities,
                "fee_cap": rng.randrange(7, 14),
                "recycle_cap": {name: rng.randrange(4, 17) for name in names},
                "tier_adjustment": {key: rng.randrange(-5, 4) for key in capacities},
                "barred_in_replay": round_ids[0],
            }
        )
        for i, identifier in enumerate(round_ids):
            source, target = rng.sample(names, 2)
            hold = None
            if i < 2:
                hold = f"H{tick}{i}"
                holds.append(
                    {
                        "id": hold,
                        "starts": tick,
                        "expires": tick + rng.randrange(1, 4),
                        "units": rng.randrange(4, 15),
                        "account": source,
                    }
                )
            record = {
                "id": identifier,
                "revision": 4,
                "state": "posted",
                "tick": tick,
                "source": source,
                "target": target,
                "amount": rng.randrange(4, 19),
                "fee": rng.randrange(1, 5),
                "channel": channels[i % 4],
                "tier": "H" if i % 3 == 0 else "L",
                "priority": rng.randrange(2, 20),
                "group": f"G{tick}" if i in (0, 3) else None,
                "recycle": i % 2 == index % 2,
                "hold": hold,
                "after": [rng.choice(prior_ids)] if prior_ids and i == 4 else [],
                "unless": [rng.choice(prior_ids)] if prior_ids and i == 5 else [],
            }
            orders.append(record)
            if i in (2, 5):
                orders.append({**record, "revision": 9, "state": "draft", "priority": 99})
            if i in (1, 5):
                orders.append({**record, "revision": 1, "tick": max(1, tick - 1), "amount": 1})
            if i == 6 and tick % 2:
                orders.append({**record, "revision": 6, "state": "withdrawn"})
    rng.shuffle(orders)
    rng.shuffle(holds)
    return {"accounts": accounts, "rounds": rounds, "orders": orders, "holds": holds}


def generate(seed):
    tasks = []
    for index in range(5):
        identifier = f"I{index+1:02d}"
        rng = seeded(seed, identifier)
        for _ in range(40):
            data = _fixture(rng, index)
            answer = _simulate(data)
            if sum(row["accepted"] != row["replay"] for row in answer["ticks"]) >= 3:
                break
        else:
            raise ValueError(f"No nondegenerate settlement for {identifier}/{seed}")
        tasks.append(
            structured(
                identifier,
                "instruction_following",
                seed,
                "Two-tier clearing with frozen replays",
                "recycled_batch_and_frozen_replay",
                _RULES,
                data,
                answer,
                max_tokens=17000,
                timeout=720,
            )
        )
    return tasks
