"""Plan before two distinct disclosures while enforcing a shared history."""

from functools import lru_cache
from itertools import combinations

from benchmark.v55.common import grade, reference, seeded, structured


def _plan(data):
    accounts = data["inventory_cap"]
    policy = data["schedule"]
    records = {}
    for row in data["journal"]:
        key = row["id"]
        if row["state"] != "draft" and (key not in records or row["revision"] > records[key]["revision"]):
            records[key] = row
    active = {key: row for key, row in records.items() if row["state"] == "posted"}
    by_tick = [sorted(key for key, row in active.items() if row["tick"] == i) for i in range(7)]
    bits = {key: 1 << i for i, key in enumerate(sorted(active))}
    group_bits = {
        name: 1 << i
        for i, name in enumerate(sorted({row["group"] for row in active.values() if row["group"] is not None}))
    }
    masks = {key: sum(bits.get(required, 0) for required in set(row["after"])) for key, row in active.items()}
    suspended = {key for key, row in active.items() if not set(row["after"]) <= active.keys()}

    def turn(tick, state, report=None, world=None):
        x, y, credit, completed, occupied = state
        rule = policy[tick - 1]
        blocked = None if report is None else report["block"]
        fee_lane = None
        fee_delta = 0
        if world is not None:
            blocked, fee_lane, fee_delta = world["block"], world["surcharge_lane"], world["surcharge"]
            if tick == 5:
                x = min(accounts[0], x + world["restock"][0])
                y = min(accounts[1], y + world["restock"][1])
        used_resources = (x, y)
        candidate = [
            key
            for key in by_tick[tick]
            if key not in suspended
            and active[key]["lane"] != blocked
            and masks[key] & ~completed == 0
            and not (group_bits.get(active[key]["group"], 0) & occupied)
        ]
        for size in range(len(candidate) + 1):
            for batch in combinations(candidate, size):
                choices = [active[key] for key in batch]
                bands = [row["lane"] for row in choices]
                groups = [row["group"] for row in choices if row["group"] is not None]
                if len(groups) != len(set(groups)) or any(
                    bands.count(lane) > cap for lane, cap in rule["channel_cap"].items()
                ):
                    continue
                fee = sum(row["fee"] + (fee_delta if row["lane"] == fee_lane else 0) for row in choices)
                if fee > min(rule["fee_cap"], credit):
                    continue
                draw = [sum(row["draw"][i] for row in choices) for i in range(2)]
                if any(amount > stock for amount, stock in zip(draw, used_resources)):
                    continue
                remaining = [
                    min(cap, stock - amount + sum(row["return"][i] for row in choices))
                    for i, (cap, stock, amount) in enumerate(zip(accounts, used_resources, draw))
                ]
                points = sum(row["points"] + rule["points"][row["lane"]] for row in choices)
                done = completed | sum(bits[key] for key in batch)
                flags = occupied | sum(group_bits[group] for group in groups)
                yield (-points, fee), batch, (*remaining, credit - fee, done, flags)

    @lru_cache(maxsize=None)
    def finish(state, world):
        info = data["worlds"][world]
        best = None
        for score5, batch5, after5 in turn(5, state, world=info):
            for score6, batch6, after6 in turn(6, after5, world=info):
                rank = tuple(a + b for a, b in zip(score5, score6))
                proposal = rank, (batch5, batch6), after6[:2]
                if best is None or proposal < best:
                    best = proposal
        return best

    @lru_cache(maxsize=None)
    def middle(state, group):
        report = data["reports"][group]
        ranked = []
        for v3, b3, after3 in turn(3, state, report=report):
            for v4, b4, after4 in turn(4, after3, report=report):
                common = tuple(a + b for a, b in zip(v3, v4))
                outcomes = []
                for i in report["worlds"]:
                    end, batches, final = finish(after4, i)
                    rank = tuple(a + b for a, b in zip(common, end))
                    outcomes.append((rank, batches, final))
                costs = [row[0] for row in outcomes]
                rank = max(row[0] for row in costs), sum(row[0] for row in costs), sum(row[1] for row in costs)
                ranked.append((rank, (b3, b4), outcomes))
        return ranked

    winner, relaxed = None, None
    opening = (*data["opening"], data["budget"], 0, 0)
    for v1, b1, after1 in turn(1, opening):
        for v2, b2, after2 in turn(2, after1):
            gain, fee = (a + b for a, b in zip(v1, v2))
            by_group = [middle(after2, i) for i in range(len(data["reports"]))]
            threshold = max(min(row[0][0] for row in rows) for rows in by_group)
            selected = [
                min(
                    (row for row in rows if row[0][0] <= threshold),
                    key=lambda row: (row[0][1:], row[1], tuple(world[1] for world in row[2])),
                )
                for rows in by_group
            ]
            rank = (
                threshold + gain,
                sum(row[0][1] for row in selected) + gain * 4,
                sum(row[0][2] for row in selected) + fee * 4,
            )
            lexical = tuple((row[1], tuple(world[1] for world in row[2])) for row in selected)
            result = rank, (b1, b2), lexical, gain, fee, selected
            if winner is None or result[:3] < winner[:3]:
                winner = result
            independent = [min(row[2][index] for row in rows)[0] for rows in by_group for index in range(2)]
            free = (
                max(row[0] for row in independent) + gain,
                sum(row[0] for row in independent) + gain * 4,
                sum(row[1] for row in independent) + fee * 4,
            )
            if relaxed is None or free < relaxed:
                relaxed = free

    rank, common, _, gain, fee, groups = winner
    finish.cache_clear()
    middle.cache_clear()
    answer = []
    for _, shared, worlds in groups:
        answer.append(
            {
                "batches": shared,
                "worlds": [
                    {"batches": batches, "score": -value - gain, "fee": cost + fee, "inventory": final}
                    for (value, cost), batches, final in worlds
                ],
            }
        )
    return {"rank": rank, "common": common, "reports": answer, "early_revelation_rank": relaxed}


_RULES = """Plan six ticks before knowing which of four worlds occurs.
Resolve each order ID once to its highest non-draft revision. Ignore any
withdrawn winner. A posted order is eligible only at its own tick and
only when all after IDs were executed in earlier ticks of that history.
All indices start at zero. An order can be executed at most once.
For a non-null group, at most one order in that group can execute
in the entire history, including within a single batch.

At a tick choose a subset of eligible orders. The empty subset is allowed.
Respect the channel_cap and sum fee_cap for this tick. The cash budget
carries forward and never goes negative. For each of the two inventory
types the sum of draws must fit the stock STARTING that tick. Simultaneous
returns never finance that tick's draws. Subtract the draws and add the
returns at commit, capping at the indicated inventory_cap.
Score is order points plus that tick's points adjustment for its lane.

Ticks 1 and 2 have one shared sequence for all four worlds. At tick 3
one report is revealed. It identifies exactly the two worlds in its
worlds list and blocks its named lane in ticks 3 and 4. Choose ONE
sequence of batches for ticks 3 and 4 per report, shared by its worlds.
At tick 5 learn the actual world. Its restock goes into inventory before
tick 5, capped normally. For ticks 5 and 6, use the actual world's blocked
lane instead of the earlier report block. Its surcharge applies to fees
for the surcharge_lane in both ticks. Continue from the exact prefix
state for that report. Points and fees include all six ticks.

Minimize the three-number rank [-minimum world score,-sum of all four
world scores,sum of all four fees] lexicographically. Break ties with the
two common batches, then for each report in order its two batches and
then its two worlds' suffixes in worlds list order. Batches are sorted
ID lists. Return rank, common, and reports. Each report object has batches
and worlds, each world object has batches, score, fee and final inventory.
Also return early_revelation_rank by optimizing again when the specific
world is already known at tick 3. Ticks 1/2 must still be shared, and the
same report and world interventions still take effect at the same ticks."""


def _fixture(rng, index):
    orders = [f"Q{v:03d}" for v in rng.sample(range(100, 999), 18)]
    lanes = list("WXY")
    data = {
        "opening": [rng.randrange(13, 20), rng.randrange(13, 20)],
        "inventory_cap": [21, 21],
        "budget": rng.randrange(19, 27),
        "journal": [],
        "schedule": [],
    }
    for tick in range(1, 7):
        data["schedule"].append(
            {
                "channel_cap": {lane: 1 for lane in lanes},
                "fee_cap": rng.randrange(4, 9),
                "points": {lane: rng.randrange(-3, 4) for lane in lanes},
            }
        )
        earlier = orders[: 3 * (tick - 1)]
        for j, key in enumerate(orders[3 * (tick - 1) : 3 * tick]):
            row = {
                "id": key,
                "tick": tick,
                "revision": 3,
                "state": "posted",
                "lane": lanes[(tick + j + index) % 3],
                "fee": rng.randrange(1, 5),
                "points": rng.randrange(1, 13),
                "draw": rng.choices(range(1, 10), k=2),
                "return": rng.choices(range(1, 9), k=2),
                "group": f"G{j}" if rng.randrange(3) == 0 else None,
                "after": [rng.choice(earlier)] if earlier and j == 2 else [],
            }
            data["journal"].append(row)
            if j == 0:
                data["journal"].append({**row, "revision": 7, "state": "draft", "points": 100})
            elif j == 1:
                data["journal"].append({**row, "revision": 1, "fee": 0})
            elif tick == 5 and index % 2:
                data["journal"].append({**row, "revision": 5, "state": "withdrawn"})
    data["reports"] = [
        {"worlds": [0, 3], "block": rng.choice(lanes)},
        {"worlds": [1, 2], "block": rng.choice(lanes)},
    ]
    data["worlds"] = []
    for _ in range(4):
        block, lane = rng.sample(lanes, 2)
        data["worlds"].append(
            {
                "block": block,
                "surcharge_lane": lane,
                "surcharge": rng.randrange(1, 4),
                "restock": rng.choices(range(2, 11), k=2),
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
            answer = _plan(data)
            if answer["rank"] > answer["early_revelation_rank"]:
                break
        else:
            raise ValueError(f"No nondegenerate contingent history for {identifier}/{seed}")
        tasks.append(
            structured(
                identifier,
                "instruction_following",
                seed,
                "Clearing before two staged disclosures",
                "two_stage_shared_history",
                _RULES,
                data,
                answer,
                max_tokens=19000,
                timeout=900,
                metadata={"raw_assignments": str(2**42)},
            )
        )
    return tasks
