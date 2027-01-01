"""Safe adaptive action when one observation may have been flipped."""

from functools import lru_cache
import json

from benchmark.agentic import _int, _spec
from benchmark.v53.common import compact, seeded

_TOOLS = {
    "certify_policy": _spec(
        "Submit a decision tree covering every allowed reading history.", policy={"type": "array", "items": {}}
    ),
    "take_reading": _spec("Perform the indicated unused probe.", probe=_int("Probe index", 0, 30)),
    "execute_plan": _spec("Perform the approved safe remedy.", remedy=_int("Remedy index", 0, 30)),
    "close_ledger": _spec(
        "Record total expense and remaining stock after the remedy.",
        expense=_int("Total settled expense", 0, 1000),
        resource=_int("Remaining stock", 0, 1000),
    ),
}


def _indices(mask):
    while mask:
        lowest = mask & -mask
        yield lowest.bit_length() - 1
        mask ^= lowest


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

    def branches(clean, spent, probe):
        ones = matches_one[probe]
        for reading, matching in enumerate((all_worlds ^ ones, ones)):
            new_clean = clean & matching
            new_spent = (spent & matching) | (clean & ~matching)
            if new_clean or new_spent:
                yield reading, new_clean, new_spent

    def terminal(pool, stock, credit, remedy):
        if not 0 <= remedy < len(remedy_masks) or pool & ~remedy_masks[remedy]:
            return None
        fee, units = data["remedies"][remedy]
        if fee > credit or units > stock:
            return None
        penalty = min(best_fees[i] for i in _indices(pool)) if data["regret"] else 0
        return fee + units * wear_price - penalty

    @lru_cache(maxsize=None)
    def optimize(clean, spent, available, stock, credit):
        answers = []
        for remedy in range(len(remedy_masks)):
            score = terminal(clean | spent, stock, credit, remedy)
            if score is not None:
                answers.append((score, 1, remedy, ["decide", remedy]))
        for probe in _indices(available):
            fee, wear = probes[probe]
            if fee > credit or wear > stock:
                continue
            options = {}
            values = []
            for read, honest, used in branches(clean, spent, probe):
                tail = optimize(honest, used, available ^ (1 << probe), stock - wear, credit - fee)
                if tail is None:
                    break
                score, policy = tail
                values.append(score)
                options[str(read)] = policy
            else:
                answers.append((fee + wear * wear_price + max(values), 0, probe, ["probe", probe, options]))
        if answers:
            score, _, _, policy = min(answers, key=lambda row: row[:3])
            return score, policy
        return None

    def check(clean, spent, available, stock, credit, policy):
        if not isinstance(policy, list) or len(policy) not in (2, 3) or type(policy[1]) is not int:
            return None
        mode, index = policy[:2]
        if mode == "decide" and len(policy) == 2:
            return terminal(clean | spent, stock, credit, index)
        if (
            mode != "probe"
            or len(policy) != 3
            or not 0 <= index < len(probes)
            or not available & (1 << index)
            or not isinstance(policy[2], dict)
        ):
            return None
        fee, wear = probes[index]
        possible = list(branches(clean, spent, index))
        if fee > credit or wear > stock or set(policy[2]) != {str(bit) for bit, _, _ in possible}:
            return None
        scores = []
        for reading, honest, used in possible:
            score = check(
                honest, used, available ^ (1 << index), stock - wear, credit - fee, policy[2][str(reading)]
            )
            if score is None:
                return None
            scores.append(score)
        return fee + wear * wear_price + max(scores)

    initial = (all_worlds, 0, (1 << len(probes)) - 1, data["stock"], data["budget"])
    return initial, optimize, check


_RULES = """Exactly one listed world occurred. Each world row is
[true_binary_readings, safe_remedy_indices]. An unreliable instrument can
flip ONE observed bit during the whole episode, or flip none. It can choose
which used probe to flip regardless of previous observations. Start with
all worlds and both the zero-flip and one-flip possibilities. After a history,
a world remains possible iff at most one observed bit differs from that
world's true readings at the probed indices. Once a world has one mismatch,
its future bits must be truthful.

Each probe [fee,wear] deducts fee from the remaining budget and wear from the
stock, even when the displayed reading is flipped. Each remedy [fee,wear]
uses the same accounting. Both balances must stay nonnegative. A remedy
is safe only when listed as safe in EVERY world still possible at that leaf.

Submit the entire tree with certify_policy before touching the instruments.
A node is ["probe",index,{"0":node,"1":node}] or ["decide",remedy_index].
Include exactly the bits possible from at least one world at that history.
No repeated probe along a path. Numeric indices are zero-based. After
certification use take_reading for the tree's specified probe, follow the
displayed result, execute_plan with the specified remedy and close_ledger
with actual total expense and remaining stock. The ledger includes the remedy.

A tree's loss is its largest terminal loss over all possible worlds and
flip histories. Terminal loss = sum of fees paid + wear_price * total wear.
If regret is true, subtract the cheapest LISTED safe remedy fee in the
actual world, irrespective of stock, probes and wear. That deduction is
made separately for each possible world. Minimize the tree's loss and
execute it. Four milestones score valid policy, optimal policy, remedy
executed and ledger closed."""


def _draw(rng, index):
    count = 6 + index % 4
    width = 8 + index % 2
    words = []
    for candidate in rng.sample(range(1 << width), 1 << width):
        if all((word ^ candidate).bit_count() >= 3 for word in words):
            words.append(candidate)
            if len(words) == count:
                break
    if len(words) != count:
        return None
    return {
        "worlds": [
            [[word >> bit & 1 for bit in range(width)], sorted(rng.sample(range(7), rng.choice((2, 2, 3))))]
            for word in words
        ],
        "probes": [[rng.randrange(1, 4), rng.randrange(0, 3)] for _ in range(width)],
        "remedies": [[rng.randrange(2, 10), rng.randrange(1, 4)] for _ in range(7)],
        "budget": 23 + index % 4,
        "stock": 11 + index % 3,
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
        for _ in range(50):
            data = _draw(rng, index)
            if data is None:
                continue
            initial, solve, check = _engine(data)
            chosen = solve(*initial)
            solve.cache_clear()
            if chosen and _depth(chosen[1]) >= 4:
                break
        else:
            raise ValueError(f"No nontrivial noisy probe policy for {identifier}/{seed}")
        optimum, policy = chosen
        assert check(*initial, policy) == optimum
        actual = rng.randrange(len(data["worlds"]))
        # A flip may target an unused probe. The user sees only the displayed history.
        flip = rng.randrange(-1, len(data["probes"]))
        title = "Robust instrument diagnosis with one corrupted observation"
        tasks.append(
            {
                "id": identifier,
                "category": "agentic",
                "version": "5.3",
                "seed": seed,
                "title": title,
                "difficulty": "expert",
                "max_tokens": 22000,
                "timeout": 900,
                "prompt": title + "\n\n" + _RULES + "\n\n" + compact(data),
                "metadata": {
                    "task_type": "full_frontier",
                    "family": "single_flip_robust_policy",
                    "max_steps": 15,
                    "max_operations": 15,
                },
                "_data": data,
                "_optimum": optimum,
                "_policy": policy,
                "_actual": actual,
                "_flip": flip,
            }
        )
    return tasks


def create_session(case):
    data = case["_data"]
    return {
        "data": data,
        "actual": case["_actual"],
        "flip": case["_flip"],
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


def tool_definitions(case):
    return [{"type": "function", "function": {"name": name, **spec}} for name, spec in _TOOLS.items()]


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
        read = data["worlds"][session["actual"]][0][probe] ^ int(probe == session["flip"])
        fee, wear = data["probes"][probe]
        session["credit"] -= fee
        session["stock"] -= wear
        session["policy"] = node[2][str(read)]
        return {"ok": True, "reading": read, "remaining_budget": session["credit"], "resource": session["stock"]}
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


def assess(session):
    marks = {
        "certified": session["policy"] is not None,
        "optimal": session["value"] == session["optimum"],
        "executed": session["done"],
        "closed": session["closed"],
    }
    return {
        "score": sum(marks.values()) / len(marks),
        "status": "graded",
        "details": "pending=" + ",".join(key for key, passed in marks.items() if not passed),
    }


def reference_plan(case):
    session = create_session(case)
    actions = []

    def step(name, **args):
        actions.append({"name": name, "arguments": args})
        outcome = execute(session, name, args)
        assert outcome["ok"], outcome
        return outcome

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
