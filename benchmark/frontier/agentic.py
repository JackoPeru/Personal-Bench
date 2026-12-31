"""A greenhouse diagnosis workflow with adaptive, certified assay plans."""

from functools import lru_cache
import json
import random

from benchmark.agentic import _spec, _int


_TOOLS = {
    "certify_plan": _spec("Submit a decision tree covering every listed world.",
                          plan={"type": "array", "items": {}, "description": "Recursive [probe,id,zero_branch,one_branch] or [apply,remedy_id] tree"}),
    "perform_probe": _spec("Run the next certified assay once.", probe=_int("Assay index", 0, 100)),
    "apply_remedy": _spec("Apply the safe remedy at the certified leaf.", remedy=_int("Remedy index", 0, 100)),
    "verify_recovery": _spec("Verify the completed remedy and close this incident."),
}


def _optimal(worlds, probe_costs, remedy_costs):
    @lru_cache(None)
    def search(pool, available):
        options = []
        for remedy, fee in enumerate(remedy_costs):
            if all(remedy in worlds[i]["safe"] for i in pool):
                options.append((fee, ("apply", remedy)))
        for probe in available:
            zero, one = _split(worlds, pool, probe)
            if not zero or not one:
                continue
            left = tuple(i for i in available if i != probe)
            a, b = search(zero, left), search(one, left)
            if a is not None and b is not None:
                options.append((probe_costs[probe] + max(a[0], b[0]), ("probe", probe, a[1], b[1])))
        return min(options) if options else None

    return search(tuple(range(len(worlds))), tuple(range(len(probe_costs))))


def _split(worlds, pool, probe):
    return tuple(i for i in pool if worlds[i]["readings"][probe] == 0), tuple(
        i for i in pool if worlds[i]["readings"][probe] == 1)


def _cost(plan, pool, available, session):
    if not isinstance(plan, list) or len(plan) < 2 or type(plan[1]) is not int:
        raise ValueError("Malformed decision node")
    mode, index = plan[:2]
    worlds = session["worlds"]
    if mode == "apply" and len(plan) == 2:
        if index < 0 or index >= len(session["remedy_costs"]) or any(index not in worlds[i]["safe"] for i in pool):
            raise ValueError("Unsafe remedy in at least one reachable world")
        return session["remedy_costs"][index]
    if mode != "probe" or len(plan) != 4 or index not in available:
        raise ValueError("Unknown or repeated probe")
    zero, one = _split(worlds, pool, index)
    if not zero or not one:
        raise ValueError("A probe must distinguish currently possible worlds")
    left = available - {index}
    return session["probe_costs"][index] + max(_cost(plan[2], zero, left, session),
                                               _cost(plan[3], one, left, session))


_RULES = """Recover a greenhouse control system under uncertain diagnosis.
Exactly one of the listed worlds occurred, but its identity is hidden. Each
world row gives the outcomes of numbered diagnostic probes and the set of
safe remedies. Probes reveal a single bit in the actual world. Remedy and
probe costs are listed independently. Minimize the maximum TOTAL cost
(probes plus final remedy) over every possible world. You can adapt to each
revealed bit. A probe cannot be repeated along a path and must split the
worlds still possible on that path. Every leaf remedy must be safe in every
world reaching that leaf. Any decision tree with minimum worst-case cost
is optimal.

First call certify_plan with a JSON array decision tree. A leaf is
["apply",remedy_index], and a branch is ["probe",probe_index,zero_subtree,one_subtree].
Certifying alone does not run anything. Then perform_probe for the probe
in the current node, follow the returned bit, apply_remedy at the selected
leaf, and call verify_recovery. The simulator checks that actions follow the
certified plan. The four evaluated milestones are safe plan, optimal plan,
remedy applied and recovery verified. The final prose is optional. If using a
text protocol, return one JSON tool call with tool and arguments per turn.
All probes, remedies and world labels use zero-based indices."""


def generate(seed):
    rng = random.Random(f"NOEMA/v5.2/A03/{seed}")
    for _ in range(50):
        codes = rng.sample(range(1 << 7), 13)
        worlds = [{"readings": [(code >> i) & 1 for i in range(7)],
                   "safe": sorted(rng.sample(range(6), rng.choice((1, 2, 2, 3))))}
                  for code in codes]
        probe_costs = rng.choices(range(1, 7), k=7)
        remedy_costs = rng.choices(range(3, 10), k=6)
        answer = _optimal(worlds, probe_costs, remedy_costs)
        if answer is not None and answer[1][0] == "probe":
            optimum, plan = answer
            if any(child[0] == "probe" for child in plan[2:]):
                break
    else:
        raise ValueError(f"No adaptive greenhouse episode for seed {seed}")
    known = {"worlds": worlds, "probe_costs": probe_costs, "remedy_costs": remedy_costs}
    return [{"id": "A03", "title": "Adaptive greenhouse diagnosis and recovery",
             "category": "agentic", "version": "5.2-pilot2", "seed": seed,
             "difficulty": "expert",
             "prompt": _RULES + "\n\nPublic world table (JSON)\n" + json.dumps(known, separators=(",", ":")),
             "max_tokens": 13000, "timeout": 720,
             "metadata": {"task_type": "private_frontier_pilot", "family": "adaptive_diagnosis",
                          "max_steps": 14, "max_operations": 14},
             "_public": known, "_actual_world": rng.randrange(len(worlds)),
             "_policy": json.loads(json.dumps(plan)), "_optimal_cost": optimum}]


def create_session(case):
    return {**case["_public"], "actual": case["_actual_world"], "optimum": case["_optimal_cost"],
            "node": None, "cost": None, "applied": False, "closed": False,
            "operations_used": 0, "max_operations": case["metadata"]["max_operations"]}


def tool_definitions(case):
    return [{"type": "function", "function": {"name": name, **spec}} for name, spec in _TOOLS.items()]


def execute(session, name, args):
    if session["operations_used"] >= session["max_operations"]:
        return {"ok": False, "error": "Operation limit"}
    session["operations_used"] += 1
    if not isinstance(args, dict):
        return {"ok": False, "error": "Arguments must be an object"}
    if name == "certify_plan" and set(args) == {"plan"} and session["node"] is None:
        try:
            cost = _cost(args["plan"], tuple(range(len(session["worlds"]))),
                         set(range(len(session["probe_costs"]))), session)
        except (ValueError, RecursionError):
            return {"ok": False, "error": "The submitted plan is malformed or fails safety in a possible world"}
        session["cost"] = cost
        session["node"] = args["plan"]
        return {"ok": True, "worst_cost": cost}
    node = session["node"]
    if (name == "perform_probe" and node and node[0] == "probe" and set(args) == {"probe"}
            and type(args["probe"]) is int and args["probe"] == node[1]):
        result = session["worlds"][session["actual"]]["readings"][node[1]]
        session["node"] = node[2 + result]
        return {"ok": True, "reading": result}
    if (name == "apply_remedy" and node and node[0] == "apply" and set(args) == {"remedy"}
            and type(args["remedy"]) is int and args["remedy"] == node[1] and not session["applied"]):
        session["applied"] = True
        return {"ok": True, "applied": node[1]}
    if name == "verify_recovery" and not args and session["applied"] and not session["closed"]:
        session["closed"] = True
        return {"ok": True, "recovery_verified": True}
    return {"ok": False, "error": "Action does not follow the certified plan"}


def assess(session):
    marks = {"safe_plan": session["node"] is not None, "minimax_plan": session["cost"] == session["optimum"],
             "remedy_applied": session["applied"], "recovery_verified": session["closed"]}
    return {"score": sum(marks.values()) / len(marks), "status": "graded",
            "details": ", ".join(key for key, passed in marks.items() if not passed)}


def reference_plan(case):
    node = case["_policy"]
    out = [{"name": "certify_plan", "arguments": {"plan": node}}]
    readings = case["_public"]["worlds"][case["_actual_world"]]["readings"]
    while node[0] == "probe":
        out.append({"name": "perform_probe", "arguments": {"probe": node[1]}})
        node = node[2+readings[node[1]]]
    out.extend([{"name": "apply_remedy", "arguments": {"remedy": node[1]}},
                {"name": "verify_recovery", "arguments": {}}])
    return out


def reference(case):
    return json.dumps(reference_plan(case), separators=(",", ":"))


def grade(case, response):
    try:
        calls = json.loads(response)
        if not isinstance(calls, list) or not calls or not all(isinstance(row, dict) for row in calls):
            raise ValueError("Expected tool transcript")
    except (ValueError, TypeError, RecursionError):
        return {"score": 0, "status": "invalid", "details": "Expected a JSON tool transcript"}
    session = create_session(case)
    for row in calls[:session["max_operations"]]:
        execute(session, row.get("name", row.get("tool")), row.get("arguments"))
    return assess(session)
