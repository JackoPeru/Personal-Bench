"""Domain evaluators feed a robust, constrained portfolio optimization."""

from itertools import combinations
import inspect
import json
import random

from benchmark import programming as domain

_METRIC_PATHS = (
    [0, 0], [0, 0, 0], [0], ["cost"], [0], ["length"], ["count"], ["length"],
    [0, 1], ["fee"], ["answers"], [0, 5], [0, 2], ["recovered"], ["max"],
    ["cost"], [0, 3], ["cost"], ["tokens"], [],
)

_PORTFOLIO = """The earlier specification defines the result for ONE job payload. The actual
solve input is a portfolio object with jobs and constraints. For each job,
evaluate its payload by that specification and interpret the returned string
as JSON if valid, otherwise as a literal string. Follow metric_path through
that result (strings index object keys, integers index arrays). If the path
is absent, use null. Empty path selects the whole result. The workload is
abs(value) for an integer, len(value) for an array, object or string, and 0
otherwise. The effective cost of a job is its fee + workload % 7.

A subset is feasible if its total effective cost is within budget, its numbers
of jobs in each team are between the team's inclusive min and max in quotas,
it contains every prerequisite of every selected job, and no pair in excludes
is selected together. Each job lists its prerequisites in needs. Sum each of
the three payoff coordinates across the selected jobs. Maximize the smallest
total payoff, then maximize the sum of all three totals, then minimize total
effective cost. Co-optimal means tied on these three criteria. Count those
subsets and choose the lexicographically smallest sorted list of job IDs as
the representative. Compute this for the full input (primary), then plan for
an outage. In the contingency, the job named outage is forbidden. When there
is a primary, the contingency must keep at least retention of its surviving
jobs (excluding outage from that count) and can introduce at most switch_limit
new jobs. When there is no primary, these two change limits do not apply.
All other constraints still hold. If there is no feasible subset use null.

Return a JSON object with exactly primary, contingency and results. Each
non-null plan is {"ids":[...], "totals":[p1,p2,p3], "cost":integer,
"count":integer}. results maps IDs in the union of the two representative
plans to their job results (the decoded JSON value or literal string). Empty
union means {}. IDs and prerequisites are case-sensitive. There are at most
nine jobs, payoffs can be negative, and the empty subset is allowed if feasible.
The one-job examples explain the inner evaluator. Use solve(data: str) -> str
for the portfolio object as a whole."""

def _workload(result, path):
    for key in path:
        if isinstance(result, dict) and isinstance(key, str):
            result = result.get(key)
        elif isinstance(result, list) and isinstance(key, int) and 0 <= key < len(result):
            result = result[key]
        else:
            return 0
    if type(result) is int:
        return abs(result)
    if isinstance(result, (str, list, dict)):
        return len(result)
    return 0



def _expected(data, results):
    """Enumerate feasible subsets in cardinality order with an independent oracle."""
    jobs = {job["id"]: job for job in data["jobs"]}
    costs = {key: job["fee"] + _workload(results[key], data["metric_path"]) % 7
             for key, job in jobs.items()}
    ranked = []
    for size in range(len(jobs) + 1):
        for ids in combinations(sorted(jobs), size):
            chosen = set(ids)
            if any(not set(jobs[key]["needs"]) <= chosen for key in ids):
                continue
            if any(left in chosen and right in chosen for left, right in data["excludes"]):
                continue
            if any(not low <= sum(jobs[key]["team"] == team for key in ids) <= high
                   for team, (low, high) in data["quotas"].items()):
                continue
            cost = sum(costs[key] for key in ids)
            if cost > data["budget"]:
                continue
            totals = [sum(jobs[key]["payoffs"][regime] for key in ids) for regime in range(3)]
            ranked.append(((-min(totals), -sum(totals), cost), ids, totals))

    def best(rows):
        if not rows:
            return None
        rank, ids, totals = min(rows)
        return {"ids": list(ids), "totals": totals, "cost": rank[2],
                "count": sum(row[0] == rank for row in rows)}

    primary = best(ranked)
    survivors = set(primary["ids"]) - {data["outage"]} if primary is not None else set()
    eligible = [row for row in ranked if data["outage"] not in row[1]
                and (primary is None or (
                    len(survivors.intersection(row[1])) >= data["retention"]
                    and len(set(row[1]) - survivors) <= data["switch_limit"]))]
    contingency = best(eligible)
    selected = set().union(*(plan["ids"] for plan in (primary, contingency) if plan is not None))
    return {"primary": primary, "contingency": contingency,
            "results": {key: results[key] for key in sorted(selected)}}


def _solve_portfolio(data):
    """Standalone reference uses bit masks, independent of the catalog enumerator."""
    import json
    from collections import Counter

    payload = json.loads(data)
    jobs = sorted(payload["jobs"], key=lambda job: job["id"])
    positions = {job["id"]: 1 << idx for idx, job in enumerate(jobs)}
    values, costs, needs = [], [], []
    for job in jobs:
        raw = _domain(json.dumps(job["payload"], ensure_ascii=False, separators=(",", ":")))
        try:
            value = json.loads(raw)
        except ValueError:
            value = raw
        values.append(value)
        costs.append(job["fee"] + _workload(value, payload["metric_path"]) % 7)
        needs.append(sum(positions[key] for key in job["needs"]))
    conflicts = [positions[left] | positions[right] for left, right in payload["excludes"]]
    outage = positions[payload["outage"]]
    feasible = []
    for mask in range(1 << len(jobs)):
        selected = [i for i in range(len(jobs)) if mask & (1 << i)]
        count = Counter(jobs[i]["team"] for i in selected)
        if any(not low <= count[team] <= high for team, (low, high) in payload["quotas"].items()):
            continue
        if any(needs[i] & ~mask for i in selected) or any(mask & c == c for c in conflicts):
            continue
        cost = sum(costs[i] for i in selected)
        if cost > payload["budget"]:
            continue
        totals = [sum(jobs[i]["payoffs"][k] for i in selected) for k in range(3)]
        rank = (-min(totals), -sum(totals), cost)
        ids = [jobs[i]["id"] for i in selected]
        feasible.append((rank, ids, totals, mask))

    def best_plan(plans):
        if not plans:
            return None
        rank, ids, totals, mask = min(plans)
        count = sum(other[0] == rank for other in plans)
        return rank, ids, totals, mask, count

    primary = best_plan(feasible)
    permitted = [row for row in feasible if not row[3] & outage]
    if primary is not None:
        survivors = primary[3] & ~outage
        permitted = [row for row in permitted
                     if (row[3] & survivors).bit_count() >= payload["retention"]
                     and (row[3] & ~survivors).bit_count() <= payload["switch_limit"]]
    contingency = best_plan(permitted)
    results = {}
    output = {"results": results}
    for key, plan in zip(("primary", "contingency"), (primary, contingency)):
        if plan is None:
            output[key] = None
        else:
            rank, ids, totals, _, count = plan
            output[key] = {"ids": ids, "totals": totals, "cost": rank[2], "count": count}
            results.update((job, values[positions[job].bit_length() - 1]) for job in ids)
    return json.dumps(output, ensure_ascii=False, separators=(",", ":"))


def _decode(raw):
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def _fixture(rows, metric_path, rng, slot, *, public=False):
    count = 2 if public else rng.randint(7, 9)
    ids = sorted(rng.sample([f"J{x:02d}" for x in range(10, 99)], count))
    jobs, results = [], {}
    for i, (identifier, row) in enumerate(zip(ids, rng.sample(rows, count))):
        results[identifier] = _decode(row["expected"])
        jobs.append({
            "id": identifier, "payload": json.loads(row["input"]),
            "team": "N" if i % 2 == 0 else "S", "fee": rng.randint(1, 7),
            "payoffs": [rng.randint(-8, 24) for _ in range(3)],
            "needs": [rng.choice(ids[:i])] if i >= 3 and rng.random() < .55 else [],
        })
    # The first two independent jobs form a feasible reference point on ordinary
    # inputs. Vary tight budgets, incompatible teams and exact optimum ties.
    baseline = sum(j["fee"] + _workload(results[j["id"]], metric_path) % 7 for j in jobs[:2])
    budget = baseline + rng.randint(3, 14)
    excludes = [list(pair) for pair in rng.sample(list(combinations(ids[2:], 2)), min(4, max(0, count - 2)))]
    outage = ids[0] if slot % 4 == 1 else rng.choice(ids)
    quotas = {"N": [1, 2], "S": [1, 3]}
    if not public and slot % 10 == 0:
        budget = 0
    if not public and slot % 10 == 2:
        # Two optional equal-payoff jobs at equal effective cost, at most one.
        for job in jobs:
            job["payoffs"] = [-30, -30, -30]
            job["needs"] = []
        for job in (jobs[0], jobs[2]):
            job["fee"] = 8 - _workload(results[job["id"]], metric_path) % 7
            job["payoffs"] = [20, 20, 20]
        jobs[1]["payoffs"] = [5, 5, 5]
        quotas["N"] = [1, 1]
        budget = 8 + jobs[1]["fee"] + _workload(results[ids[1]], metric_path) % 7
        outage = ids[0]
    retention = 0 if public else rng.randint(1, 3)
    switch_limit = 2 if public else rng.randint(0, 3)
    if not public and slot % 10 == 2:
        retention, switch_limit = 1, 1
    rng.shuffle(jobs)
    data = {"retention": retention, "switch_limit": switch_limit, "jobs": jobs, "excludes": excludes, "budget": budget, "quotas": quotas,
            "outage": outage, "metric_path": metric_path}
    return {"input": _compact(data), "expected": _compact(_expected(data, results))}


def _compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def generate(seed):
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    mixed_seed = random.Random(f"NOEMA/v5/programming/domain/{seed}").getrandbits(63)
    cases = []
    for base, path in zip(domain.generate(mixed_seed), _METRIC_PATHS):
        rng = random.Random(f"NOEMA/v5/programming/{seed}/{base['id']}")
        public = [{"input": item["input"], "expected": item["output"]}
                  for item in base["metadata"]["public_examples"]]
        example = _fixture(public, path, rng, 0, public=True)
        hidden = [_fixture(base["_tests"], path, rng, slot) for slot in range(20)]
        if any(len(row[key].encode()) > 60_000 for row in hidden for key in ("input", "expected")):
            raise ValueError(f"{base['id']}: portfolio exceeds sandbox fixture capacity")
        cases.append({
            **base, "seed": seed, "version": "5.0", "max_tokens": 10_000,
            "prompt": base["prompt"] + "\n\nPortfolio extension (the actual solve contract):\n"
                      + _PORTFOLIO + f"\nPortfolio example:\nInput: {example['input']}\nOutput: {example['expected']}",
            "metadata": {**base["metadata"], "task_type": "robust_portfolio",
                         "portfolio_example": {"input": example["input"], "output": example["expected"]}},
            "_tests": hidden,
        })
    return cases


def reference(case):
    inner = domain.reference(case).replace("def solve(", "def _domain(", 1)
    outer = inspect.getsource(_solve_portfolio).replace("def _solve_portfolio(", "def solve(", 1)
    return f"{inner}\n\n{inspect.getsource(_workload)}\n\n{outer}"


def grade(case, response):
    return domain.grade(case, response)
