"""Proof-carrying closed-loop decisions with a shared budget and contingent resources."""

from fractions import Fraction
from functools import lru_cache
import json

from benchmark.agentic import _int, _spec
from benchmark.v52.common import compact, seeded

_TOOLS = {
    "certify_policy": _spec(
        "Certify a decision tree covering every listed world.",
        policy={"type": "array", "items": {}, "description": "Decision or probe node as specified in the prompt"},
    ),
    "take_reading": _spec("Run the next certified measurement.", probe=_int("Probe index", 0, 30)),
    "execute_plan": _spec("Execute the certified terminal action.", remedy=_int("Remedy index", 0, 30)),
    "close_ledger": _spec(
        "Close the case using the final measured costs and resource level.",
        expense=_int("Total settled expense", 0, 1000),
        resource=_int("Remaining resource", 0, 1000),
    ),
}


def _partition(problem, pool, probe):
    parts = {}
    for world in pool:
        value = problem["worlds"][world][0][probe]
        parts.setdefault(value, []).append(world)
    return {key: tuple(ids) for key, ids in sorted(parts.items())}


def _action(problem, state, probe, reading):
    credit, capacity = state
    delta_fee, delta_capacity = problem["probes"][probe][reading]
    return (credit - delta_fee, min(problem["capacity"], capacity + delta_capacity))


def _terminal_values(problem, pool, state, remedy):
    credit, capacity = state
    if not 0 <= remedy < len(problem["remedies"]):
        return None
    fee, draw = problem["remedies"][remedy]
    if fee > credit or draw > capacity or any(remedy not in problem["worlds"][i][1] for i in pool):
        return None
    cost = problem["budget"] - credit + fee
    if problem["objective"] == "regret":
        return max(cost - min(problem["remedies"][r][0] for r in problem["worlds"][i][1]) for i in pool)
    return cost


def _joint(problem, results):
    if problem["objective"] != "expected":
        return max(val for _, val in results)
    masses = [sum(problem["worlds"][i][2] for i in ids) for ids, _ in results]
    return Fraction(sum(mass * val for mass, (_, val) in zip(masses, results)), sum(masses))


def _optimal(problem):
    worlds = problem["worlds"]
    initial = (problem["budget"], problem["initial_resource"])

    @lru_cache(None)
    def solve(pool, unused, state):
        options = []
        for remedy in range(len(problem["remedies"])):
            score = _terminal_values(problem, pool, state, remedy)
            if score is not None:
                options.append((score, 0, remedy, ["decide", remedy]))
        for probe in unused:
            branches = _partition(problem, pool, probe)
            if len(branches) < 2:
                continue
            unused_next = tuple(i for i in unused if i != probe)
            results = []
            policies = {}
            for reading, ids in branches.items():
                target = _action(problem, state, probe, reading)
                if min(target) < 0:
                    break
                out = solve(ids, unused_next, target)
                if out is None:
                    break
                value, policy = out
                results.append((ids, value))
                policies[str(reading)] = policy
            else:
                options.append((_joint(problem, results), 1, probe, ["probe", probe, policies]))
        if not options:
            return None
        score, _, _, policy = min(options, key=lambda row: row[:3])
        return score, policy

    answer = solve(tuple(range(len(worlds))), tuple(range(len(problem["probes"]))), initial)
    solve.cache_clear()
    return answer


def _check(problem, pool, unused, state, policy):
    if not isinstance(policy, list) or len(policy) not in (2, 3) or type(policy[1]) is not int:
        return None
    mode, index = policy[:2]
    if mode == "decide" and len(policy) == 2:
        return _terminal_values(problem, pool, state, index)
    if mode != "probe" or len(policy) != 3 or index not in unused or not isinstance(policy[2], dict):
        return None
    branches = _partition(problem, pool, index)
    if len(branches) < 2 or set(policy[2]) != {str(k) for k in branches}:
        return None
    results = []
    for reading, ids in branches.items():
        target = _action(problem, state, index, reading)
        if min(target) < 0:
            return None
        score = _check(problem, ids, unused - {index}, target, policy[2][str(reading)])
        if score is None:
            return None
        results.append((ids, score))
    return _joint(problem, results)


_RULES = """Exactly one listed world occurred. Its identity is hidden. Each
world row [readings,safe_remedies,weight] gives one reading (0,1 or 2) for
each probe and the set of safe terminal remedies. The starting expense is
0 and the resource level is initial_resource. The resource cannot exceed
capacity. A probe row lists [fee,resource_change] for reading 0,1,2. Pay the
fee and apply the resource change on each possible branch, capping at
capacity. Expenses may never exceed budget and resource must stay >=0.
A remedy has [fee,resource_draw]. It must be safe in every world still
possible, affordable on that branch, and draw at most the available resource.

Before taking readings certify an adaptive decision tree via certify_policy.
Nodes are ["probe",probe_index,{"0":node,"1":node,"2":node}] or
["decide",remedy_index]. Include exactly the possible readings at that
node as keys. A probe must distinguish the remaining worlds and may not
be repeated along the same path. Once certified, perform the indicated
readings in order, follow actual observations, execute the certified
remedy, and close_ledger with total actual expense and remaining resource.
The closure uses expense INCLUDING the remedy. A valid policy must finish
safely in every possible world. Optimality is evaluated over all worlds.
Four state milestones are valid policy, optimal policy, remedy executed and
ledger closed. Tool actions alone affect the state."""


_OBJECTIVES = {
    "worst": "Minimize the largest terminal expense over all worlds.",
    "expected": "Minimize exact expected terminal expense, weighted by the listed world weights. Costs remain capped by budget on every branch.",
    "regret": "Minimize the largest regret over all worlds. For each world subtract the cheapest listed safe remedy fee in that world from the terminal expense, with no deduction for probes.",
}


def generate(seed):
    tasks = []
    labels = (
        "cold-chain inspection",
        "toolroom qualification",
        "freight depot backlog",
        "greenhouse irrigation",
        "instrument reconciliation",
    )
    for index in range(15):
        identifier = f"A{index+1:02d}"
        rng = seeded(seed, identifier)
        objective = ("worst", "expected", "regret")[index // 5]
        for _ in range(90):
            q = 10 + index % 2
            n = 23 + index % 5
            codes = rng.sample(range(3**q), n)
            worlds = [
                [
                    [code // (3**i) % 3 for i in range(q)],
                    sorted(rng.sample(range(8), rng.choice((1, 2, 2, 3)))),
                    rng.randrange(1, 9),
                ]
                for code in codes
            ]
            problem = {
                "worlds": worlds,
                "probes": [[[rng.randrange(1, 6), rng.randrange(-2, 3)] for _ in range(3)] for _ in range(q)],
                "remedies": [[rng.randrange(2, 10), rng.randrange(1, 5)] for _ in range(8)],
                "capacity": 9,
                "initial_resource": rng.randrange(5, 9),
                "budget": 23 + index % 4,
                "objective": objective,
            }
            answer = _optimal(problem)
            if answer is not None and _probe_depth(answer[1]) >= 3:
                break
        else:
            raise ValueError(f"No adaptive task for {identifier}/{seed}")
        optimum, policy = answer
        actual = rng.randrange(n)
        tasks.append(
            {
                "id": identifier,
                "category": "agentic",
                "version": "5.2",
                "seed": seed,
                "title": f"Contingent {labels[index%5]} ({objective})",
                "difficulty": "expert",
                "max_tokens": 15000,
                "timeout": 900,
                "prompt": _RULES + "\n\n" + _OBJECTIVES[objective] + "\n\nPublic world table\n" + compact(problem),
                "metadata": {
                    "task_type": "full_frontier",
                    "family": f"resource_policy_{objective}",
                    "max_steps": 15,
                    "max_operations": 15,
                },
                "_problem": problem,
                "_optimum": str(Fraction(optimum)),
                "_policy": policy,
                "_actual": actual,
            }
        )
    return tasks


def _probe_depth(policy):
    if policy[0] == "decide":
        return 0
    return 1 + max(map(_probe_depth, policy[2].values()))


def create_session(case):
    problem = case["_problem"]
    return {
        "problem": problem,
        "actual": case["_actual"],
        "optimum": Fraction(case["_optimum"]),
        "policy": None,
        "value": None,
        "state": (problem["budget"], problem["initial_resource"]),
        "done": False,
        "verified": False,
        "operations_used": 0,
        "max_operations": case["metadata"]["max_operations"],
    }


def tool_definitions(case):
    return [{"type": "function", "function": {"name": name, **spec}} for name, spec in _TOOLS.items()]


def execute(session, name, args):
    if session["operations_used"] >= session["max_operations"]:
        return {"ok": False, "error": "Operation limit"}
    session["operations_used"] += 1
    problem = session["problem"]
    if not isinstance(args, dict):
        return {"ok": False, "error": "Arguments must be an object"}
    node = session["policy"]
    if name == "certify_policy" and set(args) == {"policy"} and node is None:
        score = _check(
            problem,
            tuple(range(len(problem["worlds"]))),
            set(range(len(problem["probes"]))),
            session["state"],
            args["policy"],
        )
        if score is None:
            return {"ok": False, "error": "The tree is invalid or unsafe somewhere"}
        session["policy"] = args["policy"]
        session["value"] = score
        return {"ok": True, "certified": True}
    if (
        name == "take_reading"
        and node
        and node[0] == "probe"
        and set(args) == {"probe"}
        and type(args["probe"]) is int
        and args["probe"] == node[1]
    ):
        reading = problem["worlds"][session["actual"]][0][node[1]]
        session["state"] = _action(problem, session["state"], node[1], reading)
        session["policy"] = node[2][str(reading)]
        return {
            "ok": True,
            "reading": reading,
            "expense": problem["budget"] - session["state"][0],
            "resource": session["state"][1],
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
        a, b = session["state"]
        fee, draw = problem["remedies"][node[1]]
        session["state"] = (a - fee, b - draw)
        session["done"] = True
        return {"ok": True, "remedy": node[1], "fee": fee, "resource_draw": draw}
    if (
        name == "close_ledger"
        and session["done"]
        and not session["verified"]
        and set(args) == {"expense", "resource"}
        and all(type(value) is int for value in args.values())
        and args["expense"] == problem["budget"] - session["state"][0]
        and args["resource"] == session["state"][1]
    ):
        session["verified"] = True
        return {"ok": True, "closed": True}
    return {"ok": False, "error": "Action or ledger is inconsistent with the certified episode"}


def assess(session):
    marks = {
        "certified": session["policy"] is not None,
        "optimal": session["value"] == session["optimum"],
        "executed": session["done"],
        "closed": session["verified"],
    }
    return {
        "score": sum(marks.values()) / len(marks),
        "status": "graded",
        "details": "pending=" + ",".join(key for key, passed in marks.items() if not passed),
    }


def reference_plan(case):
    session = create_session(case)
    node = case["_policy"]
    moves = [{"name": "certify_policy", "arguments": {"policy": node}}]
    assert execute(session, "certify_policy", moves[0]["arguments"])["ok"]
    while node[0] == "probe":
        move = {"name": "take_reading", "arguments": {"probe": node[1]}}
        outcome = execute(session, move["name"], move["arguments"])
        assert outcome["ok"]
        moves.append(move)
        node = node[2][str(outcome["reading"])]
    move = {"name": "execute_plan", "arguments": {"remedy": node[1]}}
    assert execute(session, move["name"], move["arguments"])["ok"]
    moves.extend(
        [
            move,
            {
                "name": "close_ledger",
                "arguments": {
                    "expense": session["problem"]["budget"] - session["state"][0],
                    "resource": session["state"][1],
                },
            },
        ]
    )
    return moves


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
