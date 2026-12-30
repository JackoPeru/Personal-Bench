"""Reconcile a nominal instance with two counterfactual boards."""

from fractions import Fraction
from itertools import permutations
import json
import random

from benchmark import reasoning as domain

# Orient a meaningful, public result field in each domain as the main decision metric.
_METRICS = (
    ("robust_count", 1), ("regret", -1), ("worst_total", -1), ("base", -1),
    ("count", 1), ("control_cost", -1), ("repair_count", 1), ("distance", 1),
    ("regret", -1), ("largest_bucket", -1), ("power", -1), ("regret", -1),
    ("campaign_cost", -1), ("test_loss", -1), ("worst_remaining", -1),
    ("repair_cost", -1), ("robust_reward", 1), ("repair_count", 1),
    ("swaps", -1), ("audit_count", 1),
)
_ENDING = '\nReturn only valid JSON with the key "answer"; do not include explanation.'


def _number(value):
    if value is None:
        return None
    if type(value) is int or (type(value) is str and "/" in value):
        return Fraction(value)
    raise ValueError(f"Unsupported decision metric {value!r}")


def _selection(boards, metric, direction, fees, weights, crews, disruptions, cap):
    measures = {label: _number(board[metric]) for label, board in boards.items()}
    ranked = []
    for left, right in (("A", "B"), ("A", "C"), ("B", "C")):
        if measures[left] is None or measures[right] is None:
            continue
        scores = {label: direction * measures[label] * weights[label] - fees[label]
                  for label in (left, right)}
        provisional = []
        for unavailable in disruptions:
            feasible = []
            for first, second in permutations(crews, 2):
                if (first["id"] in unavailable or second["id"] in unavailable
                        or left not in first["bonus"] or right not in second["bonus"]
                        or first["zone"] == second["zone"] or first["fee"] + second["fee"] > cap):
                    continue
                x = scores[left] + first["bonus"][left] - first["fee"]
                y = scores[right] + second["bonus"][right] - second["fee"]
                feasible.append((-min(x, y), -(x + y), first["fee"] + second["fee"],
                                 first["id"], second["id"]))
            if not feasible:
                break
            provisional.append(min(feasible))
        if len(provisional) == len(disruptions):
            floor = max(row[0] for row in provisional)
            ranked.append((floor, sum(row[1] for row in provisional), fees[left] + fees[right],
                           left + right, [list(row[3:]) for row in provisional]))
    if not ranked:
        return None
    worst, _, _, pair, schedule = min(ranked)
    exact = -worst
    return {"pair": pair, "floor": f"{exact.numerator}/{exact.denominator}", "schedule": schedule}


def generate(seed):
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    rnd = random.Random(f"NOEMA/v5/reasoning/{seed}")
    source = [domain.generate(rnd.getrandbits(63)) for _ in range(3)]
    result = []
    for (a, b, c), (metric, direction) in zip(zip(*source), _METRICS):
        # Give each board its own complete specification because generated
        # constraints and constants can differ in addition to the data.
        boards = dict(zip("ABC", (a, b, c)))
        fees = {k: rnd.randrange(0, 9) for k in boards}
        weights = {k: rnd.randrange(1, 4) for k in boards}
        answers = {k: board["_answer"] for k, board in boards.items()}
        crews = []
        for position, identifier in enumerate(rnd.sample(range(11, 99), 7)):
            eligible = (list(boards) if position < 3 else rnd.sample(list(boards), rnd.randint(1, 3)))
            crews.append({"id": f"T{identifier}", "zone": position % 3,
                          "fee": rnd.randrange(1, 7), "bonus": {k: rnd.randrange(-9, 17) for k in eligible}})
        cap = rnd.randrange(9, 13)
        disruptions = [[crew["id"], rnd.choice(crews[3:])["id"]] for crew in crews[:3]]
        if rnd.randrange(2):
            disruptions.append(rnd.sample([crew["id"] for crew in crews], 2))
        rnd.shuffle(crews)
        rnd.shuffle(disruptions)
        selected = _selection(answers, metric, direction, fees, weights, crews, disruptions, cap)
        detail = "\n\n".join(f"BOARD {k}\n{board['prompt'].removesuffix(_ENDING)}"
                             for k, board in boards.items())
        prompt = (
            f"Three versions of {a['title']}. Each board has its own complete rules and data. "
            "Solve all three; labels and variables are local to the board. Previous references "
            "to an answer object mean the result under the matching board key.\n\n"
            f"{detail}\n\n"
            f"Choose a two-board portfolio using field {metric!r}. A null metric makes a board "
            "ineligible; a/b strings are exact rationals. A board's initial utility is "
            f"{direction} * metric * weight - board fee. Weights: {json.dumps(weights)}. "
            f"Board fees: {json.dumps(fees)}. Crew fee cap: {cap}. Crews: {json.dumps(crews)}. "
            f"Disruptions (disabled crew IDs for each world): {json.dumps(disruptions)}. "
            "Select the same pair of boards for every disruption, but choose crews separately "
            "for each disruption. Two available crews in different zones are needed, one per "
            "board. A crew is eligible for a board only if it has a bonus for that board. "
            "The two crew fees together must fit the cap. Utility for an assigned board is "
            "initial utility plus its crew bonus minus that crew's fee. For a fixed pair and "
            "disruption maximize the smaller assigned utility, then their sum, then minimize "
            "the crew fees combined, then take the lexicographically smallest ordered crew ID "
            "pair (crew for the earlier board first). Reject a board pair if ANY disruption "
            "has no feasible assignment. Among the remaining pairs maximize the worst "
            "(smallest) smaller utility across all disruptions; next maximize the sum of "
            "assigned utilities across all disruptions under the selected assignments. Next "
            "minimize combined board fees; finally prefer AB over AC over BC. "
            'Return only {"answer":{"A":board_A,"B":board_B,"C":board_C,"portfolio":plan}}. '
            'plan has {"pair":"AB","floor":"a/b","schedule":[["crew1","crew2"],...]} with '
            "the chosen board pair, its worst utility in reduced fraction form (include /1), "
            "and the chosen ordered crew pair for each disruption in input order. Use null "
            "for portfolio if no board pair is eligible."
        )
        result.append({
            **a, "seed": seed, "version": "5.0", "prompt": prompt,
            "max_tokens": min(8000, max(3600, a["max_tokens"] * 2)), "timeout": max(240, a["timeout"]),
            "metadata": {**a["metadata"], "task_type": "three_board_fallback"},
            "_answer": {**answers, "portfolio": selected},
        })
    return result


reference = domain.reference
def grade(case, response):
    from backend.core.catalog import _json_output_limit_violation

    if isinstance(response, str):
        violation = _json_output_limit_violation(response)
        if violation:
            return {"score": 0.0, "status": "invalid", "details": violation}
    try:
        actual = json.loads(response, object_pairs_hook=domain._no_duplicate_keys,
                            parse_constant=domain._reject_nonfinite, parse_float=domain._finite_float)
        if type(actual) is not dict or set(actual) != {"answer"}:
            raise ValueError("Invalid answer object")
    except (ValueError, TypeError, RecursionError):
        return {"score": 0.0, "status": "invalid", "details": "Expected one JSON answer with board results"}
    expected, actual = case["_answer"], actual["answer"]
    if type(actual) is not dict:
        return {"score": 0.0, "status": "graded", "details": "Incorrect answer"}
    if actual.keys() - expected.keys():
        return {"score": 0.0, "status": "invalid", "details": "Answer contains unexpected fields"}
    scores = []
    for key in ("A", "B", "C"):
        if key not in actual:
            scores.append(0)
            continue
        board = actual[key]
        target = expected[key]
        if type(board) is not dict or board.keys() - target.keys():
            scores.append(0)
        else:
            scores.append(sum(field in board and domain._equal(board[field], value)
                              for field, value in target.items()) / len(target))
    selected = "portfolio" in actual and domain._equal(actual["portfolio"], expected["portfolio"])
    return {"score": round((sum(scores) + selected) / 4, 8), "status": "graded",
            "details": "Three domain results and the robust recourse schedule evaluated"}
