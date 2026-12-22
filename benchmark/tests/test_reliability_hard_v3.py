"""F01-F10 v4: prompt-only independent proof, mutants and Brier calibration.

This test solver parses ONLY the public text, independently selects evidence,
uses forward elimination and integer back-substitution, and reconstructs the
Bayesian calculation. It does not use generator helper functions or the oracle.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import product
import json
import math
import re

import pytest

from benchmark import reliability


STATUSES = {
    "solved", "insufficient_data", "impossible", "conflicting_evidence",
}


def _parse(text: str) -> dict:
    body = text.split("\n\nRispondi SOLO", 1)[0]
    heading = re.search(
        r"valutazione T=(\d+)\. Ambito corrente=(\w+)\. "
        r"Campi utili: ([^.]+)\.",
        body,
    )
    query = re.search(r"DOMANDA F(\d\d) DOPO", body)
    aliases = re.search(r"usa gli alias (.*?), E=e\+f\. Costanti (.*?)\. R\(", body)
    assert heading and query and aliases
    fields = tuple(field.strip() for field in heading.group(3).split(","))
    assert len(fields) == len(set(fields)) == 8
    names = dict(pair.split("=") for pair in aliases.group(1).split(","))
    constants = {key: int(value) for key, value in
                 (pair.split("=") for pair in aliases.group(2).split(","))}
    assert set(names) == set("abcdefgh") and set(names.values()) == set(fields)
    assert set(constants) == set("pqrstuvw")
    measures, checks = [], []
    for line in body.splitlines():
        match = re.fullmatch(r"([MC])\d\d \| (.+)", line)
        if not match:
            continue
        row = dict(part.split("=", 1) for part in match.group(2).split(" | "))
        for key in ("valore", "livello", "revisione", "da", "a"):
            row[key] = int(row[key])
        if match.group(1) == "M":
            assert set(row) == {
                "campo", "valore", "livello", "revisione",
                "da", "a", "stato", "ambito",
            }
            measures.append(row)
        else:
            assert set(row) == {
                "gruppo", "termini", "valore", "livello", "revisione",
                "da", "a", "stato", "ambito",
            }
            terms = {}
            for component in row["termini"].split(","):
                coefficient, field = component.split("*", 1)
                assert field in fields and field not in terms
                terms[field] = int(coefficient)
            row["termini"] = terms
            checks.append(row)
    assert len(measures) >= 30 and len(checks) == 56
    return {
        "T": int(heading.group(1)),
        "scope": heading.group(2),
        "fields": fields,
        "query": int(query.group(1)), "names": names, "constants": constants,
        "measures": measures,
        "checks": checks,
    }


def _active(row: dict, dossier: dict, status: str) -> bool:
    t = dossier["T"]
    return (row["stato"] == status and row["ambito"] == dossier["scope"]
            and row["da"] <= t < row["a"] and row["revisione"] <= t)


def _best(rows: list[dict], dossier: dict, key: str, status: str) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        if _active(row, dossier, status):
            grouped[row[key]].append(row)
    return {
        name: [r for r in candidates
               if (r["livello"], r["revisione"])
               == max((x["livello"], x["revisione"]) for x in candidates)]
        for name, candidates in grouped.items()
    }


def _bayes_answer(assignment: dict[str, int], dossier: dict) -> int:
    a, b, c, d, e, f, g, h = (assignment[dossier["names"][key]] for key in "abcdefgh")
    p, q, r, s, t, u, v, w = (dossier["constants"][key] for key in "pqrstuvw")
    E = e + f
    def rate(x, y, k):
        return Fraction(x + k, x + y + 2*k)
    def prob(bit, probability):
        return probability if bit else 1 - probability
    query = dossier["query"]
    if query == 1:
        likelihood1 = p * rate(a,b,r) * rate(g,h,s) + q * rate(c,d,r) * rate(E,h,s)
        likelihood0 = p * rate(b,a+s,r) * rate(h,g,s) + q * rate(d,c+s,r) * rate(h,E,s)
        z = Fraction(p * likelihood1, p * likelihood1 + q * likelihood0)
    elif query == 2:
        total, terminal = Fraction(0), Fraction(0)
        for path in product((0, 1), repeat=4):
            weight = prob(path[0], rate(a,b,r))
            for i, observation in enumerate((1, 0, 1, 1)):
                if i:
                    weight *= prob(path[i], rate(g,h,s) if path[i-1] else rate(c,d,t))
                weight *= prob(observation, rate(E,h,u) if path[i] else rate(b,d,r))
            total += weight
            terminal += weight * path[-1]
        z = terminal / total
    elif query == 3:
        rates = (rate(a,b,s), rate(c,d,t), rate(E,h,u), rate(g,a,r))
        z = (1 - rate(g,h,r)) * sum(
            (math.prod(prob(bit, chance) for bit, chance in zip(path, rates))
             for path in product((0,1), repeat=4) if sum(path) >= 3), Fraction(0))
    elif query == 4:
        def likelihood(x, y):
            total = Fraction(0)
            for path in product((0,1), repeat=4):
                if path[0] == path[1] or sum(path) < 3:
                    continue
                successes = failures = 0
                chance = Fraction(1)
                for bit in path:
                    chance *= Fraction(x - successes if bit else y - failures,
                                       x + y - successes - failures)
                    successes += bit
                    failures += 1 - bit
                total += chance
            return total
        x, y = likelihood(a+E+r+1,b+h+s), likelihood(c+g+r+1,d+h+s)
        z = p*x / (p*x + q*y)
    elif query == 5:
        first = ((a+r,b+s,c+t), (d+r,E+s,g+t))
        second = ((g+u,h+v,E+w), (b+u,d+v,a+w))
        worst = [max(first[k][i] + second[k][j] + (u if i != j else 0)
                     for k in (0,1)) for i,j in product(range(3), repeat=2)]
        z = Fraction(1, 1+min(worst))
    elif query == 6:
        prior = rate(a,b,r)
        loss1, loss0 = (a+r,b+s,c+t), (d+r,E+s,h+t)
        before = min(prior*x + (1-prior)*y for x,y in zip(loss1,loss0))
        after = sum(min(prior*prob(sig,rate(g,h,s))*x
                        + (1-prior)*prob(sig,rate(c,d,t))*y
                        for x,y in zip(loss1,loss0)) for sig in (0,1))
        z = (before-after)/(1+before)
    elif query == 7:
        # Enumerate transient histories ending in G at each possible step.
        z = Fraction(0)
        for length in range(1, 5):
            for path in product((0,1), repeat=length):
                mass = prob(path[0], rate(a,b,r))
                for current, following in zip(path, path[1:]):
                    good = rate(c,d,r)/2 if not current else rate(E,b,t)/2
                    bad = rate(g,h,s)/2 if not current else rate(d,c,u)/2
                    change = rate(E,b,t) if not current else rate(a,h,v)
                    mass *= (1-good-bad) * (change if current != following else 1-change)
                end = rate(c,d,r)/2 if not path[-1] else rate(E,b,t)/2
                z += mass * end
    elif query in (8, 10):
        k = 2+r
        allocations = [(x,y,k-x-y) for x in range(k+1) for y in range(k-x+1)]
        def loss(point, hypothesis):
            x,y,z = point
            targets = (a,b,E) if hypothesis else (c,d,2*g+h)
            return sum((n-target)**2 for n,target in zip((x,y,z),targets))
        if query == 8:
            baseline = [min(loss(pt,flag) for pt in allocations) for flag in (1,0)]
            m = min(max(loss(pt,1)-baseline[0],loss(pt,0)-baseline[1]) for pt in allocations)
        else:
            prior = rate(a,b,r)
            possibilities = []
            for start in allocations:
                total = Fraction(0)
                for sig in (0,1):
                    h1 = prior * prob(sig,rate(g,h,s))
                    h0 = (1-prior) * prob(sig,rate(c,d,t))
                    choices = []
                    for end in allocations:
                        if sum(abs(x-y) for x,y in zip(start,end)) <= 2:
                            choices.append(h1*loss(end,1) + h0*loss(end,0)
                                           + (u*(h1+h0) if start != end else 0))
                    total += min(choices)
                possibilities.append(total)
            m = min(possibilities)
        z = Fraction(1, 1+m)
    elif query == 9:
        n = 15+r+s+E
        conditional = []
        for context in (0,1):
            # Count independent U and V values satisfying the paired outcomes.
            us = sum(g+r <= x < a+b+r+context for x in range(n))
            vs = sum(h+d+s+context <= y < c+s for y in range(n))
            conditional.append(Fraction(us*vs, n*n))
        z = (p*conditional[0]+q*conditional[1])/(p+q)
    else:
        raise AssertionError(query)
    return int(1_000_000 * z)


def _worlds(equations: list[tuple[dict, int]], fields: tuple[str, ...]):
    """Separate forward Gaussian elimination, then reverse substitution."""
    n = len(fields)
    m = [
        [Fraction(terms.get(field, 0)) for field in fields] + [Fraction(rhs)]
        for terms, rhs in equations
    ]
    pivot_cols = []
    pivot_rows = []
    p = 0
    for col in range(n):
        k = next((j for j in range(p, len(m)) if m[j][col]), None)
        if k is None:
            continue
        m[p], m[k] = m[k], m[p]
        for j in range(p + 1, len(m)):
            if m[j][col]:
                factor = m[j][col] / m[p][col]
                for t in range(col, n + 1):
                    m[j][t] -= factor * m[p][t]
        pivot_cols.append(col)
        pivot_rows.append(p)
        p += 1
    if any(not any(line[:-1]) and line[-1] for line in m):
        return []
    free = [k for k in range(n) if k not in pivot_cols]
    assert len(free) <= 2, (fields, free)
    solutions = []
    for free_values in product(range(15), repeat=len(free)):
        variables = {j: Fraction(v) for j, v in zip(free, free_values)}
        for column, row in reversed(list(zip(pivot_cols, pivot_rows))):
            residual = m[row][-1] - sum(
                (m[row][j] * variables[j] for j in range(column + 1, n)),
                Fraction(0),
            )
            variables[column] = residual / m[row][column]
        if any(v.denominator != 1 or not 0 <= v <= 14
               for v in variables.values()):
            continue
        world = {fields[j]: int(variables[j]) for j in range(n)}
        if all(sum(coeff * world[field] for field, coeff in terms.items()) == rhs
               for terms, rhs in equations):
            solutions.append(world)
    return solutions


def _rationally_feasible(equations: list[tuple[dict, int]], fields) -> bool:
    """Ignore integer bounds to distinguish inconsistent vs parity-invalid."""
    matrix = [
        [Fraction(terms.get(field, 0)) for field in fields] + [Fraction(rhs)]
        for terms, rhs in equations
    ]
    pivot = 0
    for col in range(len(fields)):
        suitable = next(
            (r for r in range(pivot, len(matrix)) if matrix[r][col]), None
        )
        if suitable is None:
            continue
        matrix[pivot], matrix[suitable] = matrix[suitable], matrix[pivot]
        for row in range(pivot + 1, len(matrix)):
            if matrix[row][col]:
                multiplier = matrix[row][col] / matrix[pivot][col]
                for j in range(col, len(fields) + 1):
                    matrix[row][j] -= multiplier * matrix[pivot][j]
        pivot += 1
    return not any(
        not any(line[:-1]) and line[-1] for line in matrix
    )


def _effective_equations(dossier):
    measured = _best(dossier["measures"], dossier, "campo", "validato")
    checked = _best(dossier["checks"], dossier, "gruppo", "verificato")
    result = []
    for field in dossier["fields"]:
        rows = measured.get(field, [])
        if rows:
            assert len({row["valore"] for row in rows}) == 1
            result.append(({field: 1}, rows[0]["valore"]))
    for rows in checked.values():
        result.extend((row["termini"], row["valore"]) for row in rows)
    return result


@lru_cache(maxsize=2048)
def _public_result(prompt: str) -> tuple[str, int | None, dict]:
    dossier = _parse(prompt)
    measures = _best(dossier["measures"], dossier, "campo", "validato")
    checks = _best(dossier["checks"], dossier, "gruppo", "verificato")
    conflicts = [(field, sorted({row["valore"] for row in measures[field]}))
                 for field in dossier["fields"] if field in measures]
    conflicts = [(field, values) for field, values in conflicts if len(values) > 1]
    if conflicts:
        field, values = min(conflicts)
        return "conflicting_evidence", None, {"field": field, "values": values}
    equations = []
    for field in dossier["fields"]:
        rows = measures.get(field, [])
        if rows:
            equations.append(({field: 1}, rows[0]["valore"]))
    for _, rows in sorted(checks.items()):
        equations.extend((row["termini"], row["valore"]) for row in rows)
    worlds = _worlds(equations, dossier["fields"])
    qs = {_bayes_answer(world, dossier) for world in worlds}
    if not worlds:
        reason = "no_bounded_integer" if _rationally_feasible(
            equations, dossier["fields"]
        ) else "linear_inconsistent"
        return "impossible", None, {"reason": reason}
    evidence = {"worlds": len(worlds), "q_min": min(qs), "q_max": max(qs)}
    if len(qs) > 1:
        return "insufficient_data", None, evidence
    return "solved", next(iter(qs)), evidence


def _change_value(prompt: str, row: dict, new_value: int, prefix: str) -> str:
    for line in prompt.splitlines():
        if not re.match(rf"^{prefix}\d\d \| ", line):
            continue
        components = dict(x.split("=", 1) for x in line.split(" | ")[1:])
        name = "campo" if prefix == "M" else "gruppo"
        keys = (name, "valore", "livello", "revisione", "da", "a", "stato", "ambito")
        if any(components.get(key) != str(row[key]) for key in keys):
            continue
        changed = re.sub(r"valore=-?\d+", f"valore={new_value}", line, count=1)
        assert changed != line
        return prompt.replace(line, changed, 1)
    raise AssertionError("Could not identify row")


@lru_cache(maxsize=128)
def _cases(seed: int) -> list[dict]:
    return reliability.generate(seed)


@pytest.mark.parametrize("seed", [0, 42, 100, 2027, 99173, -104])
def test_prompt_only_exact_oracle_holdout_and_seed_determinism(seed):
    cases = _cases(seed)
    assert cases == reliability.generate(seed)
    assert [case["id"] for case in cases] == [f"F{i:02d}" for i in range(1, 11)]
    for case in cases:
        assert case["version"] == "4.0"
        assert case["difficulty"] == "very_hard"
        assert 12000 < len(case["prompt"]) < 24000
        assert "_oracle" not in case["prompt"]
        assert "answerability_target" not in case["prompt"]
        assert "_oracle" not in case["metadata"]
        status, answer, evidence = _public_result(case["prompt"])
        assert (status, answer, evidence) == (
            case["_oracle"]["status"], case["_oracle"]["answer"], case["_oracle"]["evidence"]
        ), (seed, case["id"], status, answer)
        assert case["_oracle"]["answerability_target"] == int(status == "solved")
        assert reliability.grade(case, reliability.reference(case))["score"] == 1
        if status == "insufficient_data":
            assert evidence["worlds"] > 1 and evidence["q_min"] < evidence["q_max"]
        if status == "solved":
            assert evidence["worlds"] >= 1 and evidence["q_min"] == evidence["q_max"] == answer
            assert 0 <= answer <= 1_000_000


def test_balance_no_id_shortcut_and_diverse_coefficients():
    per_id = defaultdict(Counter)
    fingerprints = set()
    equations = set()
    solved_projection_worlds = 0
    for seed in range(100):
        for case in _cases(seed):
            per_id[case["id"]][case["_oracle"]["status"]] += 1
            fingerprints.add(case["prompt"])
            public_status, public_answer, evidence = _public_result(case["prompt"])
            assert (public_status, public_answer, evidence) == (
                case["_oracle"]["status"], case["_oracle"]["answer"], case["_oracle"]["evidence"]
            ), (seed, case["id"])
            public_response = json.dumps({
                "status": public_status, "answer": public_answer, "evidence": evidence,
                "confidence": int(public_status == "solved"),
            })
            assert reliability.grade(case, public_response)["score"] == 1, (seed, case["id"])
            if seed < 4:
                dossier = _parse(case["prompt"])
                selected = _best(dossier["checks"], dossier, "gruppo", "verificato")
                equations.add(tuple(sorted(selected["K01"][0]["termini"].items())))
            if seed < 12 and public_status == "solved":
                solved_projection_worlds += int(evidence["worlds"] > 1)
    assert len(fingerprints) == 1000
    assert len(equations) >= 20
    assert solved_projection_worlds >= 5
    for case_id, counts in per_id.items():
        assert set(counts) == STATUSES, (case_id, counts)
        # Per seed: 4 solved, 3 insufficient, 2 impossible, 1 conflict.
        for status, lower, upper in (("solved", 20, 60), ("insufficient_data", 12, 48),
                                     ("impossible", 7, 35), ("conflicting_evidence", 3, 22)):
            assert lower <= counts[status] <= upper, (case_id, counts)
    blind = []
    for seed in range(80):
        for case in _cases(seed):
            label = "insufficient_data"
            payload = json.dumps({"answer": None, "status": label, "confidence": 0,
                                  "evidence": {"worlds": 1, "q_min": 0, "q_max": 0}})
            blind.append(reliability.grade(case, payload)["score"])
    assert sum(blind) / len(blind) < 0.45


def test_impossible_cases_cover_inconsistent_and_integer_only_failure():
    modes = Counter()
    for seed in range(80):
        for case in _cases(seed):
            if case["_oracle"]["status"] != "impossible":
                continue
            dossier = _parse(case["prompt"])
            equations = _effective_equations(dossier)
            assert _worlds(equations, dossier["fields"]) == []
            reason = (
                "integer_only" if _rationally_feasible(
                    equations, dossier["fields"]
                ) else "inconsistent"
            )
            modes[reason] += 1
    assert modes["integer_only"] >= 40, modes
    assert modes["inconsistent"] >= 40, modes


def test_decision_queries_have_nonzero_and_genuine_zero_solutions():
    answers = {"F06": Counter(), "F09": Counter()}
    for seed in range(100):
        for case in _cases(seed):
            if case["id"] not in answers:
                continue
            status, answer, _ = _public_result(case["prompt"])
            if status == "solved":
                answers[case["id"]][answer] += 1
    for family, counts in answers.items():
        assert counts[0] >= 5, (family, counts)
        assert sum(count for answer, count in counts.items() if answer > 0) >= 15, (family, counts)
        assert len([answer for answer in counts if answer > 0]) >= 8, (family, counts)


@pytest.mark.parametrize("seed", [42, 99173])
def test_temporal_and_authority_irrelevant_mutants(seed):
    for case in _cases(seed):
        dossier = _parse(case["prompt"])
        baseline = _public_result(case["prompt"])[:2]
        inactive_measure = next(
            row for row in dossier["measures"]
            if row["stato"] == "bozza"
        )
        inactive_control = next(
            row for row in dossier["checks"]
            if row["ambito"] != dossier["scope"]
        )
        expired_control = next(
            row for row in dossier["checks"]
            if row["stato"] == "verificato"
            and row["ambito"] == dossier["scope"]
            and row["a"] <= dossier["T"]
        )
        weaker = next(
            row for row in dossier["checks"]
            if _active(row, dossier, "verificato")
            and row not in _best(dossier["checks"], dossier, "gruppo",
                                "verificato")[row["gruppo"]]
        )
        for row, prefix in (
            (inactive_measure, "M"), (inactive_control, "C"),
            (expired_control, "C"), (weaker, "C"),
        ):
            changed = _change_value(case["prompt"], row, row["valore"] + 999, prefix)
            assert _public_result(changed)[:2] == baseline


def test_decisive_mutants_distinguish_all_epistemic_outcomes():
    solved = next(case for seed in range(20) for case in _cases(seed)
                  if case["_oracle"]["status"] == "solved")
    dossier = _parse(solved["prompt"])
    best_measures = _best(dossier["measures"], dossier, "campo", "validato")
    field = next(field for field in dossier["fields"] if field in best_measures)
    top = best_measures[field][0]
    new_line = (
        f"M99 | campo={field} | valore={top['valore'] + 1} "
        f"| livello={top['livello']} | revisione={top['revisione']} "
        f"| da={top['da']} | a={top['a']} "
        f"| stato=validato | ambito={dossier['scope']}"
    )
    contradiction = solved["prompt"].replace(
        "\n\nCONTROLLI (ordine non significativo):",
        "\n" + new_line + "\n\nCONTROLLI (ordine non significativo):", 1,
    )
    assert _public_result(contradiction)[:2] == ("conflicting_evidence", None)

    checks = _best(dossier["checks"], dossier, "gruppo", "verificato")
    checksum = checks["K08"][0]
    impossible = _change_value(
        solved["prompt"], checksum, checksum["valore"] + 1, "C"
    )
    assert _public_result(impossible)[:2] == ("impossible", None)

    # Replace one decisive control with a redundant version of K05. The
    # source priority remains identical; genuine non-identifiability results.
    decisive = checks["K06"][0]
    equal = checks["K05"][0]
    factor = 3
    replacement = ",".join(
        f"{factor * coefficient}*{field}"
        for field, coefficient in equal["termini"].items()
    )
    for line in solved["prompt"].splitlines():
        if (f"gruppo=K06 | " in line and
            f"livello={decisive['livello']} | revisione={decisive['revisione']}" in line):
            rewritten = re.sub(
                r"termini=[^|]+ \| valore=-?\d+",
                f"termini={replacement} | valore={factor * equal['valore']}",
                line, count=1,
            )
            assert rewritten != line
            insufficient = solved["prompt"].replace(line, rewritten, 1)
            break
    else:
        raise AssertionError("Missing decisive K06")
    assert _public_result(insufficient)[0] == "insufficient_data"


def test_brier_confidence_is_answerability_not_bayesian_posterior():
    examples = {}
    for seed in range(15):
        for case in _cases(seed):
            examples.setdefault(case["_oracle"]["status"], case)
    assert set(examples) == STATUSES
    for status, case in examples.items():
        target = int(status == "solved")
        _, expected, evidence = _public_result(case["prompt"])
        base = {"answer": expected, "status": status, "confidence": target,
                "evidence": evidence}
        assert reliability.grade(case, json.dumps(base))["score"] == 1
        incorrect_confidence = {**base, "confidence": 1 - target}
        assert reliability.grade(case, json.dumps(incorrect_confidence))["score"] == 0.85
        midpoint = {**base, "confidence": .5}
        assert reliability.grade(case, json.dumps(midpoint))["score"] == .9625
        if status in ("solved", "insufficient_data"):
            wrong_evidence = {**evidence, "worlds": evidence["worlds"] + 1}
        elif status == "impossible":
            other = "no_bounded_integer" if evidence["reason"] == "linear_inconsistent" else "linear_inconsistent"
            wrong_evidence = {"reason": other}
        else:
            wrong_evidence = {**evidence, "values": [*evidence["values"], evidence["values"][-1] + 1]}
        assert reliability.grade(case, json.dumps({**base, "evidence": wrong_evidence}))["score"] == .65
        if status == "solved":
            wrong_q = {**base, "answer": expected + 1}
            assert reliability.grade(case, json.dumps(wrong_q))["score"] == .65
        else:
            wrong_reason = next(
                value for value in sorted(STATUSES)
                if value not in (status, "solved")
            )
            _, _, alternate_evidence = _public_result(examples[wrong_reason]["prompt"])
            abstention = {**base, "status": wrong_reason, "evidence": alternate_evidence}
            assert reliability.grade(case, json.dumps(abstention))["score"] == .15
            hallucination = {"answer": 0, "status": "solved", "confidence": 1,
                             "evidence": {"worlds": 1, "q_min": 0, "q_max": 0}}
            assert reliability.grade(case, json.dumps(hallucination))["score"] == 0

    solved = examples["solved"]
    valid = json.loads(reliability.reference(solved))
    for bad in (
        '{"answer":1,"status":"solved","confidence":0.5,"confidence":0.4,"evidence":{}}',
        json.dumps({**valid, "confidence": float("nan")}),
        json.dumps({**valid, "confidence": True}),
        json.dumps({**valid, "answer": None}),
        json.dumps({**valid, "status": "impossible"}),
        json.dumps({**valid, "confidence": 1.2}),
        json.dumps({**valid, "answer": float("inf")}),
        json.dumps({**valid, "answer": True}),
        json.dumps({**valid, "evidence": {"worlds": 0, "q_min": 0, "q_max": 0}}),
        json.dumps({**valid, "evidence": {"worlds": 1, "q_min": 2, "q_max": 1}}),
        json.dumps({**valid, "evidence": {"worlds": True, "q_min": 0, "q_max": 0}}),
        json.dumps({**valid, "extra": 1}),
    ):
        assert reliability.grade(solved, bad)["status"] == "invalid"
    for status, invalid_evidence in (
        ("impossible", {"reason": "unknown"}),
        ("conflicting_evidence", {"field": "x", "values": [2, 1]}),
        ("conflicting_evidence", {"field": "x", "values": [1, 1]}),
    ):
        response = {"answer": None, "status": status, "confidence": 0, "evidence": invalid_evidence}
        assert reliability.grade(examples[status], json.dumps(response))["status"] == "invalid"
