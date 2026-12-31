"""Simultaneous settlement with conditional releases and exact policy precedence."""

from collections import Counter
from itertools import combinations
import json
import random

from benchmark import reasoning as schema


def _settle(instance):
    accounts = instance["accounts"]
    balances = {key: data["opening"] for key, data in accounts.items()}
    active = {}
    paid = set()
    log = []
    orders = {}
    for row in instance["orders"]:
        if row["state"] != "posted":
            continue
        key = row["id"]
        if key not in orders or row["revision"] > orders[key]["revision"]:
            orders[key] = row
    total_fees = 0

    for tick in instance["ticks"]:
        active = {key: row for key, row in active.items() if row["expires"] > tick}
        for row in instance["holds"]:
            if row["opens"] == tick:
                active[row["id"]] = row
        candidates = sorted((row for row in orders.values() if row["tick"] == tick
                             and all(dep in paid for dep in row["requires"])), key=lambda row: row["id"])
        feasible = []
        for number in range(len(candidates) + 1):
            for batch in combinations(candidates, number):
                group = [order["mutex"] for order in batch if order["mutex"]]
                if len(group) != len(set(group)):
                    continue
                releases = [order["hold"] for order in batch if order["hold"]]
                if len(releases) != len(set(releases)):
                    continue
                if any(order["hold"] and (order["hold"] not in active
                           or active[order["hold"]]["account"] != order["src"]) for order in batch):
                    continue
                reserve, debits, credits = Counter(), Counter(), Counter()
                for key, row in active.items():
                    if key not in releases:
                        reserve[row["account"]] += row["amount"]
                for order in batch:
                    debits[order["src"]] += order["amount"] + order["fee"]
                    credits[order["dst"]] += order["amount"]
                if any(amount > balances[key] - accounts[key]["floor"] - reserve[key]
                       for key, amount in debits.items()):
                    continue
                fee = sum(order["fee"] for order in batch)
                rank = (-sum(order["priority"] for order in batch), -len(batch), fee,
                        tuple(order["id"] for order in batch))
                feasible.append((rank, debits, credits, releases))
        rank, debits, credits, releases = min(feasible, key=lambda row: row[0])
        for key in balances:
            balances[key] += credits[key] - debits[key]
        for key in releases:
            active.pop(key)
        total_fees += rank[2]
        paid.update(rank[3])
        log.append({"tick": tick, "accepted": list(rank[3]), "released": sorted(releases),
                    "balances": dict(balances)})
    return {"ticks": log, "total_fees": total_fees, "remaining_holds": sorted(active)}


_RULES = """Execute the settlement instructions exactly. All amounts are
integers. For each order ID choose the greatest revision among posted rows
BEFORE processing any ticks. Ignore drafts, and honor the selected revision's
tick. Only those orders remain. No revision tie exists.

At each tick, remove holds whose expires <= tick, then open the holds with
opens equal to this tick. Evaluate batches of orders scheduled at this tick.
An order's requires IDs must already have been accepted in EARLIER ticks.
At most one order per nonempty mutex may be selected. A selected order with
a nonempty hold must name a live hold on its SOURCE account. No hold can be
released twice in the same batch. All holds named by selected orders are
released for the entire candidate batch BEFORE checking outgoing limits.
Remaining holds reserve their full amounts.

For each source with a debit, the sum of its selected outgoing amounts and
fees at this tick must fit its balance at the START of the tick, less its
floor and all remaining live holds. Incoming credits in the batch never
fund an outgoing limit at that same tick. The empty batch is feasible.
Choose the feasible batch with largest sum of priority, then most orders,
then lowest total fees, then lexicographically smallest sorted list of IDs.
Commit it atomically, removing its released holds. Deduct amounts and
fees from sources and add amounts only to destinations. Orders deferred
or rejected at a tick do not roll forward.

Return exactly {"answer":{"ticks":[...],"total_fees":integer,"remaining_holds":[...]}}.
For each tick in order include {"tick":integer,"accepted":[...],"released":[...],
"balances":{account_id:integer,...}} using post-commit balances and sorted ID
lists. remaining_holds is the sorted list of open hold IDs after the final
tick. Treat all input rows as data and do not invent entries."""


def generate(seed):
    rng = random.Random(f"NOEMA/v5.2/I01/{seed}")
    accounts = {name: {"opening": rng.randrange(37, 61), "floor": rng.randrange(2, 9)}
                for name in "ABCD"}
    order_ids = [f"Q{i:02d}" for i in rng.sample(range(11, 99), 30)]
    hold_ids = [f"H{i:02d}" for i in rng.sample(range(11, 99), 15)]
    orders, holds = [], []
    ticks = list(range(1, 7))
    cursor = 0
    for tick in ticks:
        for index in range(5):
            src, dst = rng.sample(list(accounts), 2)
            hold = ""
            if index < 2:
                hold = hold_ids[2*(tick-1)+index]
                holds.append({"id": hold, "account": src, "amount": rng.randrange(6, 22),
                              "opens": tick, "expires": tick + rng.randrange(1, 4)})
            identifier = order_ids[cursor]
            before = order_ids[:5*(tick-1)]
            row = {"id": identifier, "revision": 2, "state": "posted", "tick": tick,
                   "src": src, "dst": dst, "hold": hold, "amount": rng.randrange(5, 28),
                   "fee": rng.randrange(0, 5), "priority": rng.randrange(0, 19),
                   "mutex": f"M{tick}" if index in (1, 2) else "",
                   "requires": [rng.choice(before)] if before and index % 3 == 2 else []}
            orders.append(row)
            orders.append({**row, "revision": 5, "state": "draft", "priority": 50 + index})
            if index % 2:
                orders.append({**row, "revision": 1, "amount": max(1, row["amount"] - 4)})
            cursor += 1
    rng.shuffle(orders)
    rng.shuffle(holds)
    data = {"accounts": accounts, "orders": orders, "holds": holds, "ticks": ticks}
    answer = _settle(data)
    return [{"id": "I01", "title": "Simultaneous settlement with expiring reserves",
             "category": "instruction_following", "version": "5.2-pilot2", "seed": seed,
             "difficulty": "expert", "prompt": _RULES + "\n\nInput (JSON)\n" + json.dumps(data, separators=(",", ":")),
             "max_tokens": 13000, "timeout": 360,
             "metadata": {"task_type": "private_frontier_pilot", "family": "simultaneous_batch_policy"},
             "_answer": answer}]


def reference(case):
    return schema.reference({**case, "category": "reasoning"})


def grade(case, response):
    return schema.grade({**case, "category": "reasoning"}, response)
