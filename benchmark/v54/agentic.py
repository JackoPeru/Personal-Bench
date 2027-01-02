"""Robust adaptive decisions with distinct wrong and unavailable readings."""

from functools import lru_cache
import json

from benchmark.v53.agentic import _indices, assess, tool_definitions
from benchmark.v54.common import compact, seeded


def _engine(data):
    all_worlds = (1 << len(data["worlds"])) - 1
    probes = data["probes"]
    matches_one = [
        sum(1 << i for i, world in enumerate(data["worlds"]) if world[0][j]) for j in range(len(probes))
    ]
    remedy_masks = [
        sum(1 << i for i, world in enumerate(data["worlds"]) if j in world[1])
        for j in range(len(data["remedies"]))
    ]
    best_fees = [min(data["remedies"][j][0] for j in world[1]) for world in data["worlds"]]
    wear_price = data["wear_price"]

    def branches(clean, spent, dropout_left, probe):
        ones = matches_one[probe]
        fee, wear, may_drop = probes[probe]
        for reading, matching in enumerate((all_worlds ^ ones, ones)):
            new_clean = clean & matching
            new_spent = (spent & matching) | (clean & ~matching)
            if new_clean or new_spent:
                yield str(reading), new_clean, new_spent, dropout_left, fee, wear
        if dropout_left and may_drop:
            yield "?", clean, spent, False, fee + data["retry_fee"], wear + 1

    def terminal(pool, stock, credit, remedy):
        if not 0 <= remedy < len(remedy_masks) or pool & ~remedy_masks[remedy]:
            return None
        fee, units = data["remedies"][remedy]
        if fee > credit or units > stock:
            return None
        deduction = min(best_fees[i] for i in _indices(pool)) if data["regret"] else 0
        return fee + units * wear_price - deduction

    @lru_cache(maxsize=None)
    def optimize(clean, spent, dropout_left, available, stock, credit):
        best = None
        for remedy in range(len(remedy_masks)):
            score = terminal(clean | spent, stock, credit, remedy)
            if score is not None and (best is None or score < best[0]):
                best = (score, ["decide", remedy])
        if (clean | spent).bit_count() < 2:
            return best
        for probe in _indices(available):
            choices, losses = {}, []
            for key, honest, used, left, fee, wear in branches(clean, spent, dropout_left, probe):
                if fee > credit or wear > stock:
                    break
                tail = optimize(honest, used, left, available ^ (1 << probe), stock - wear, credit - fee)
                if tail is None:
                    break
                losses.append(fee + wear * wear_price + tail[0])
                if best is not None and losses[-1] >= best[0]:
                    break
                choices[key] = tail[1]
            else:
                best = (max(losses), ["probe", probe, choices])
        return best

    def check(clean, spent, dropout_left, available, stock, credit, policy):
        if not isinstance(policy, list) or len(policy) not in (2, 3) or type(policy[1]) is not int:
            return None
        mode, action = policy[:2]
        if mode == "decide" and len(policy) == 2:
            return terminal(clean | spent, stock, credit, action)
        if (
            mode != "probe"
            or len(policy) != 3
            or not 0 <= action < len(probes)
            or not available & (1 << action)
            or not isinstance(policy[2], dict)
        ):
            return None
        possible = list(branches(clean, spent, dropout_left, action))
        if set(policy[2]) != {key for key, *_ in possible}:
            return None
        losses = []
        for key, honest, used, left, fee, wear in possible:
            if fee > credit or wear > stock:
                return None
            value = check(
                honest, used, left, available ^ (1 << action), stock - wear, credit - fee, policy[2][key]
            )
            if value is None:
                return None
            losses.append(fee + wear * wear_price + value)
        return max(losses)

    initial = (all_worlds, 0, True, (1 << len(probes)) - 1, data["stock"], data["budget"])
    return initial, optimize, check


_RULES = """Exactly one listed world occurred. Each world row is
[true_binary_readings,safe_remedy_indices]. An adversary can independently FLIP
at most one displayed binary bit and DROP at most one observation on a
probe with may_drop=true. A dropped observation displays "?" and reveals
no bit. Both events may occur in one episode, on distinct probes.
Consider all allowed adversarial choices regardless of order. An observed
history leaves possible all worlds with at most one mismatch on its
NON-dropped readings. The dropout itself rules out no world.

A probe row is [fee,wear,may_drop]. Pay its usual fee and wear in all cases,
plus retry_fee and ONE extra unit of wear on a dropout. Do not retry a
probe. A remedy [fee,wear] affects the same balances. The budget and stock
must remain nonnegative on EVERY allowed history. A remedy must be listed
as safe in every world still possible at that terminal.

Use certify_policy to submit a complete policy before taking readings.
A node is ["probe",index,{"0":node,"1":node,"?":node}] or ["decide",index].
Include exactly the possible displayed readings at that node. Indices
start at 0. No repeated probe along a path. Then follow the tree through
take_reading, perform its remedy via execute_plan, and close_ledger giving
actual total expense and remaining stock after the remedy.

Loss is total fees plus wear_price * total wear. If regret is true,
subtract the cheapest listed safe remedy fee in the actual world,
ignoring wear, probes, and remaining stock. Evaluate a policy by its
largest loss across all worlds and allowed histories. Find a safe policy
minimizing that maximum. Each of four milestones earns equal credit:
certification, optimum, actual remedy executed, and correct ledger."""


def _draw(rng, index):
    count, width = 5 + index % 3, 8 + index % 2
    words = []
    for row in rng.sample(range(1 << width), 1 << width):
        if all((row ^ other).bit_count() >= 4 for other in words):
            words.append(row)
            if len(words) == count:
                break
    if len(words) != count:
        return None
    fragile = set(rng.sample(range(width), 5 + index % 2))
    return {
        "worlds": [
            [[row >> bit & 1 for bit in range(width)], sorted(rng.sample(range(7), rng.choice((2, 2, 3))))]
            for row in words
        ],
        "probes": [[rng.randrange(1, 4), rng.randrange(0, 3), bit in fragile] for bit in range(width)],
        "remedies": [[rng.randrange(2, 10), rng.randrange(1, 4)] for _ in range(7)],
        "budget": 29 + index % 4,
        "stock": 16 + index % 3,
        "retry_fee": 2 + index % 2,
        "regret": index // 5 == 2,
        "wear_price": index // 5,
    }


def _depth(node):
    if node[0] == "decide":
        return 0
    return 1 + max(map(_depth, node[2].values()))


def generate(seed):
    tasks = []
    for index in range(15):
        identifier = f"A{index+1:02d}"
        rng = seeded(seed, identifier)
        for _ in range(80):
            data = _draw(rng, index)
            if data is None or set.intersection(*(set(row[1]) for row in data["worlds"])):
                continue
            initial, solve, check = _engine(data)
            chosen = solve(*initial)
            solve.cache_clear()
            if chosen and _depth(chosen[1]) >= 5 and "?" in chosen[1][2]:
                break
        else:
            raise ValueError(f"No nontrivial joint-fault episode for {identifier}/{seed}")
        optimum, policy = chosen
        assert check(*initial, policy) == optimum
        actual = rng.randrange(len(data["worlds"]))
        dropout = rng.choice([-1, *[j for j, probe in enumerate(data["probes"]) if probe[2]]])
        flip = rng.choice([j for j in range(-1, len(data["probes"])) if j != dropout or j == -1])
        title = "Adaptive policy with a hidden error and a visible dropout"
        tasks.append(
            {
                "id": identifier,
                "category": "agentic",
                "version": "5.4",
                "seed": seed,
                "title": title,
                "difficulty": "expert",
                "max_tokens": 24000,
                "timeout": 900,
                "prompt": title + "\n\n" + _RULES + "\n\n" + compact(data),
                "metadata": {
                    "task_type": "full_frontier",
                    "family": "joint_fault_policy",
                    "max_steps": 15,
                    "max_operations": 15,
                },
                "_data": data,
                "_optimum": optimum,
                "_policy": policy,
                "_actual": actual,
                "_flip": flip,
                "_dropout": dropout,
            }
        )
    return tasks


def create_session(case):
    data = case["_data"]
    return {
        "data": data,
        "actual": case["_actual"],
        "flip": case["_flip"],
        "dropout": case["_dropout"],
        "optimum": case["_optimum"],
        "policy": None,
        "value": None,
        "credit": data["budget"],
        "stock": data["stock"],
        "done": False,
        "closed": False,
        "operations_used": 0,
        "max_operations": case["metadata"]["max_operations"],
    }


def execute(session, name, args):
    if session["operations_used"] >= session["max_operations"]:
        return {"ok": False, "error": "Operation limit"}
    session["operations_used"] += 1
    if not isinstance(args, dict):
        return {"ok": False, "error": "Expected an arguments object"}
    data, node = session["data"], session["policy"]
    if name == "certify_policy" and set(args) == {"policy"} and node is None:
        initial, _, check = _engine(data)
        value = check(*initial, args["policy"])
        if value is None:
            return {"ok": False, "error": "Tree fails for at least one allowed history"}
        session["policy"], session["value"] = args["policy"], value
        return {"ok": True, "certified": True}
    if (
        name == "take_reading"
        and node
        and node[0] == "probe"
        and set(args) == {"probe"}
        and type(args["probe"]) is int
        and args["probe"] == node[1]
    ):
        probe = node[1]
        fee, wear, _ = data["probes"][probe]
        if probe == session["dropout"]:
            reading = "?"
            fee += data["retry_fee"]
            wear += 1
        else:
            reading = data["worlds"][session["actual"]][0][probe] ^ int(probe == session["flip"])
        session["credit"] -= fee
        session["stock"] -= wear
        session["policy"] = node[2][str(reading)]
        return {
            "ok": True,
            "reading": reading,
            "remaining_budget": session["credit"],
            "resource": session["stock"],
        }
    if (
        name == "execute_plan"
        and node
        and node[0] == "decide"
        and set(args) == {"remedy"}
        and type(args["remedy"]) is int
        and args["remedy"] == node[1]
        and not session["done"]
    ):
        fee, wear = data["remedies"][node[1]]
        session["credit"] -= fee
        session["stock"] -= wear
        session["done"] = True
        return {"ok": True, "fee": fee, "resource_draw": wear}
    if (
        name == "close_ledger"
        and session["done"]
        and not session["closed"]
        and set(args) == {"expense", "resource"}
        and all(type(value) is int for value in args.values())
        and args["expense"] == data["budget"] - session["credit"]
        and args["resource"] == session["stock"]
    ):
        session["closed"] = True
        return {"ok": True, "closed": True}
    return {"ok": False, "error": "Action or ledger disagrees with certified episode"}


def reference_plan(case):
    session = create_session(case)
    actions = []

    def step(name, **args):
        actions.append({"name": name, "arguments": args})
        outcome = execute(session, name, args)
        assert outcome["ok"], outcome

    step("certify_policy", policy=case["_policy"])
    while session["policy"][0] == "probe":
        step("take_reading", probe=session["policy"][1])
    step("execute_plan", remedy=session["policy"][1])
    step("close_ledger", expense=session["data"]["budget"] - session["credit"], resource=session["stock"])
    return actions


def reference(case):
    return compact(reference_plan(case))


def grade(case, response):
    try:
        moves = json.loads(response)
        if not isinstance(moves, list) or not moves or not all(isinstance(row, dict) for row in moves):
            raise ValueError("Malformed transcript")
    except (ValueError, TypeError, RecursionError):
        return {"score": 0, "status": "invalid", "details": "Expected a JSON tool transcript"}
    session = create_session(case)
    for move in moves[: session["max_operations"]]:
        execute(session, move.get("name", move.get("tool")), move.get("arguments"))
    return assess(session)
