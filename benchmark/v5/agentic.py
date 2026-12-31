"""Simulated recovery and handoff decisions revealed at different times."""

from copy import deepcopy
from itertools import combinations
import json
import random

from benchmark import agentic as domain

TOOLS = {
    "stage_recovery": domain._spec(
        "Select a compatible recovery route and supply lot after reconciling the incident.",
        route_id=domain._str("Route from the revealed recovery board"),
        lot_id=domain._str("Supply lot from the revealed recovery board")),
    "certify_handoff": domain._spec(
        "Certify the least-risk handoff using two independent custodians after finishing the domain work.",
        first=domain._str("First custodian ID, lexicographically"),
        second=domain._str("Second custodian ID, lexicographically")),
}

_RULES = """After the midpoint reconciliation, a separate recovery board is
revealed. Call stage_recovery before proceeding. Choose one open route and
one cleared lot with the same mode, different zones, and at least demand
units. The route cannot use the logistics zone of the PRIMARY team already dispatched
(use team_zones from the recovery board). Route fee + lot fee must fit allowance.
Sum their delay vectors componentwise. Minimize, in order, the largest sum,
the sum of all components, total fee, then (route ID, lot ID). This uses a
separate recovery allowance and does not change domain clock or spending.

After the domain goals are completed, the last domain operation reveals a
custody board. Call certify_handoff before finalize_audit. Choose two
available custodians in different zones, neither from the recovery route's
zone. Their combined skills must cover all required skills, their total
capacity must meet the chosen lot's units, and their shared availability
must span at least the listed overlap ticks. Availability is [start,end).
Combine their risk vectors componentwise. Minimize the largest sum, then
the total fee, then maximize overlap, then take the lexicographically
smallest sorted ID pair. Submit smaller ID first. Custodian fees are used
only for ranking. Recovery and handoff are validated against the revealed
boards and the state from previous successful operations."""


def recovery_choice(board, primary):
    ranked = []
    for route in board["routes"]:
        for lot in board["lots"]:
            fee = route["fee"] + lot["fee"]
            if (not route["open"] or not lot["cleared"] or route["mode"] != lot["mode"]
                    or route["zone"] in (lot["zone"], board["team_zones"][primary])
                    or lot["units"] < board["demand"] or fee > board["allowance"]):
                continue
            delays = [a + b for a, b in zip(route["delay"], lot["delay"])]
            ranked.append((max(delays), sum(delays), fee, route["id"], lot["id"]))
    return min(ranked)[-2:] if ranked else None


def handoff_choice(board, recovery, choice):
    route_id, lot_id = choice
    zone = next(route["zone"] for route in recovery["routes"] if route["id"] == route_id)
    units = next(lot["units"] for lot in recovery["lots"] if lot["id"] == lot_id)
    ranked = []
    for first, second in combinations(sorted(board["custodians"], key=lambda row: row["id"]), 2):
        overlap = min(first["end"], second["end"]) - max(first["start"], second["start"])
        if (not first["available"] or not second["available"]
                or first["zone"] == second["zone"] or zone in (first["zone"], second["zone"])
                or not set(board["skills"]) <= set(first["skills"]) | set(second["skills"])
                or first["capacity"] + second["capacity"] < units or overlap < board["overlap"]):
            continue
        risk = max(a + b for a, b in zip(first["risk"], second["risk"]))
        ranked.append((risk, first["fee"] + second["fee"], -overlap, first["id"], second["id"]))
    return min(ranked)[-2:] if ranked else None


def _boards(rng, incident):
    names = ("amber", "green", "violet", "white")
    modes = ("cart", "van", "rail")
    skills = ("proof", "inspection", "transport", "intake")
    zones = {team["id"]: rng.choice(names) for team in incident["teams"]}
    for _ in range(120):
        recovery = {
            "demand": rng.randint(8, 12), "allowance": rng.randint(13, 19), "team_zones": zones,
            "routes": [{"id": f"R{x:02d}", "open": rng.random() < .9,
                        "mode": rng.choice(modes), "zone": rng.choice(names),
                        "fee": rng.randint(3, 10), "delay": rng.choices(range(2, 15), k=3)}
                       for x in rng.sample(range(11, 99), 9)],
            "lots": [{"id": f"L{x:02d}", "cleared": rng.random() < .85, "mode": rng.choice(modes),
                      "zone": rng.choice(names), "fee": rng.randint(3, 10), "units": rng.randint(8, 16),
                      "delay": rng.choices(range(2, 15), k=3)} for x in rng.sample(range(11, 99), 9)],
        }
        pair = recovery_choice(recovery, domain._responders(incident)[0])
        if pair is None:
            continue
        handoff = {
            "skills": rng.sample(skills, 3), "overlap": rng.randint(3, 6),
            "custodians": [{"id": f"C{x:02d}", "available": rng.random() < .9,
                            "zone": rng.choice(names), "fee": rng.randint(2, 13),
                            "capacity": rng.randint(4, 10), "start": rng.randint(1, 8),
                            "end": rng.randint(10, 16), "skills": rng.sample(skills, rng.randint(1, 3)),
                            "risk": rng.choices(range(1, 13), k=3)}
                           for x in rng.sample(range(11, 99), 11)],
        }
        custodians = handoff_choice(handoff, recovery, pair)
        if custodians is not None:
            return recovery, handoff, pair, custodians
    raise ValueError("No feasible incident recovery and custody handoff")


def generate(seed):
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    mixed_seed = random.Random(f"NOEMA/v5/agentic/domain/{seed}").getrandbits(63)
    result = []
    for base in domain.generate(mixed_seed):
        rng = random.Random(f"NOEMA/v5/agentic/{seed}/{base['id']}")
        recovery, handoff, (route, lot), (first, second) = _boards(rng, base["_incident"])
        plan = list(base["_reference_plan"])
        checkpoint = next(i for i, action in enumerate(plan) if action["name"] == "reconcile_checkpoint")
        plan.insert(checkpoint + 1, {"name": "stage_recovery", "arguments": {"route_id": route, "lot_id": lot}})
        plan.insert(-1, {"name": "certify_handoff", "arguments": {"first": first, "second": second}})
        old = base["metadata"]
        operations, steps = old["max_operations"] + 2, old["max_steps"] + 3
        world = deepcopy(base["_initial_world"])
        world["workflow"].update({"recovery_board": None, "handoff_board": None,
                                  "recovery_selection": None, "custodians": None})
        before = json.dumps(base["_initial_world"], sort_keys=True, ensure_ascii=False)
        after = json.dumps(world, sort_keys=True, ensure_ascii=False)
        prompt = base["prompt"].replace(before, after, 1)
        prompt = prompt.replace(f"Maximum {old['max_steps']} turns and {old['max_operations']} tool operations.",
                                f"Maximum {steps} turns and {operations} tool operations.", 1)
        result.append({
            **base, "seed": seed, "version": "5.0", "prompt": prompt + "\n\n" + _RULES,
            "metadata": {**old, "version": "5.0", "max_operations": operations, "max_steps": steps,
                         "initial_state": deepcopy(world)},
            "_initial_world": world, "_reference_plan": plan,
            "_v5_events": {"recovery": recovery, "handoff": handoff},
        })
    return result


reference = domain.reference
grade = domain.grade
create_session = domain.create_session
tool_definitions = domain.tool_definitions
execute = domain.execute
assess = domain.assess
reference_plan = domain.reference_plan
