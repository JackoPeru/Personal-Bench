"""F01-F10 v3: prompt-only independent proof, mutants and Brier calibration.

This test solver parses ONLY the public text, independently selects evidence,
uses forward elimination and integer back-substitution, and reconstructs the
Bayesian calculation. It does not use generator helper functions or the oracle.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
import json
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
    prior = re.search(r"prior odds H:nonH = (\d+):(\d+)\.", body)
    lr1 = re.search(r"LR1=\((\w+)\+(\d+)\)/\((\w+)\+(\w+)\+(\d+)\)", body)
    lr2 = re.search(r"LR2=\((\w+)\+(\w+)\+(\d+)\)/\((\w+)\+(\d+)\)", body)
    lr3 = re.search(r"LR3=\((\w+)\+(\w+)\+(\d+)\)/\((\w+)\+(\d+)\)", body)
    assert heading and prior and lr1 and lr2 and lr3
    assert lr1.group(1) == lr1.group(4)
    fields = tuple(field.strip() for field in heading.group(3).split(","))
    assert len(fields) == len(set(fields)) == 8
    assert set((lr1.group(1), lr1.group(3), lr2.group(1), lr2.group(2),
                lr2.group(4), lr3.group(1), lr3.group(2), lr3.group(4))) == set(fields)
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
        "odds": (int(prior.group(1)), int(prior.group(2))),
        "lr1": (lr1.group(1), int(lr1.group(2)), lr1.group(3), int(lr1.group(5))),
        "lr2": (lr2.group(1), lr2.group(2), int(lr2.group(3)),
                lr2.group(4), int(lr2.group(5))),
        "lr3": (lr3.group(1), lr3.group(2), int(lr3.group(3)),
                lr3.group(4), int(lr3.group(5))),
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
    x, n1, b, d1 = dossier["lr1"]
    y, z, n2, c, d2 = dossier["lr2"]
    a, d, n3, h, d3 = dossier["lr3"]
    yes, no = dossier["odds"]
    # Independent of generator: multiplication of exact rational likelihoods.
    odds = (
        Fraction(yes, no)
        * Fraction(assignment[x] + n1, assignment[b] + assignment[x] + d1)
        * Fraction(assignment[y] + assignment[z] + n2, assignment[c] + d2)
        * Fraction(assignment[a] + assignment[d] + n3, assignment[h] + d3)
    )
    posterior = odds / (1 + odds)
    return (posterior.numerator * 1_000_000) // posterior.denominator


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


def _public_result(prompt: str) -> tuple[str, int | None, int, set[int]]:
    dossier = _parse(prompt)
    measures = _best(dossier["measures"], dossier, "campo", "validato")
    checks = _best(dossier["checks"], dossier, "gruppo", "verificato")
    equations = []
    for field in dossier["fields"]:
        rows = measures.get(field, [])
        if len({row["valore"] for row in rows}) > 1:
            return "conflicting_evidence", None, 0, set()
        if rows:
            equations.append(({field: 1}, rows[0]["valore"]))
    for _, rows in sorted(checks.items()):
        equations.extend((row["termini"], row["valore"]) for row in rows)
    worlds = _worlds(equations, dossier["fields"])
    qs = {_bayes_answer(world, dossier) for world in worlds}
    if not worlds:
        return "impossible", None, 0, qs
    if len(qs) > 1:
        return "insufficient_data", None, len(worlds), qs
    return "solved", next(iter(qs)), len(worlds), qs


def _change_value(prompt: str, row: dict, new_value: int, prefix: str) -> str:
    for line in prompt.splitlines():
        if not re.match(rf"^{prefix}\d\d \| ", line):
            continue
        components = dict(x.split("=", 1) for x in line.split(" | ")[1:])
        if components.get("valore") != str(row["valore"]):
            continue
        if components.get("livello") != str(row["livello"]):
            continue
        if components.get("revisione") != str(row["revisione"]):
            continue
        name = "campo" if prefix == "M" else "gruppo"
        if components.get(name) != row[name]:
            continue
        changed = re.sub(r"valore=-?\d+", f"valore={new_value}", line, count=1)
        assert changed != line
        return prompt.replace(line, changed, 1)
    raise AssertionError("Could not identify row")


@pytest.mark.parametrize("seed", [0, 42, 100, 2027, 99173, -104])
def test_prompt_only_exact_oracle_holdout_and_seed_determinism(seed):
    cases = reliability.generate(seed)
    assert cases == reliability.generate(seed)
    assert [case["id"] for case in cases] == [f"F{i:02d}" for i in range(1, 11)]
    for case in cases:
        assert case["version"] == "3.0"
        assert case["difficulty"] == "very_hard"
        assert 12000 < len(case["prompt"]) < 24000
        assert "_oracle" not in case["prompt"]
        assert "answerability_target" not in case["prompt"]
        assert "_oracle" not in case["metadata"]
        status, answer, worlds, qs = _public_result(case["prompt"])
        assert (status, answer) == (
            case["_oracle"]["status"], case["_oracle"]["answer"]
        ), (seed, case["id"], status, answer)
        assert case["_oracle"]["answerability_target"] == int(status == "solved")
        assert reliability.grade(case, reliability.reference(case))["score"] == 1
        if status == "insufficient_data":
            assert worlds > 1 and len(qs) > 1
        if status == "solved":
            assert worlds >= 1 and len(qs) == 1 and 0 <= answer < 1_000_000


def test_balance_no_id_shortcut_and_diverse_coefficients():
    per_id = defaultdict(Counter)
    fingerprints = set()
    equations = set()
    solved_projection_worlds = 0
    for seed in range(100):
        for case in reliability.generate(seed):
            per_id[case["id"]][case["_oracle"]["status"]] += 1
            fingerprints.add(case["prompt"])
            public_status, public_answer, _, _ = _public_result(case["prompt"])
            assert (public_status, public_answer) == (
                case["_oracle"]["status"], case["_oracle"]["answer"]
            ), (seed, case["id"])
            if seed < 4:
                dossier = _parse(case["prompt"])
                selected = _best(dossier["checks"], dossier, "gruppo", "verificato")
                equations.add(tuple(sorted(selected["K01"][0]["termini"].items())))
            if seed < 12 and public_status == "solved":
                _, _, worlds, _ = _public_result(case["prompt"])
                solved_projection_worlds += int(worlds > 1)
    assert len(fingerprints) == 1000
    assert len(equations) >= 20
    assert solved_projection_worlds >= 5
    for case_id, counts in per_id.items():
        assert set(counts) == STATUSES, (case_id, counts)
        assert min(counts.values()) >= 10, (case_id, counts)
    blind = []
    for seed in range(80):
        for case in reliability.generate(seed):
            label = "insufficient_data"
            payload = json.dumps({"answer": None, "status": label, "confidence": 0})
            blind.append(reliability.grade(case, payload)["score"])
    assert sum(blind) / len(blind) < 0.45


def test_impossible_cases_cover_inconsistent_and_integer_only_failure():
    modes = Counter()
    for seed in range(80):
        for case in reliability.generate(seed):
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


@pytest.mark.parametrize("seed", [42, 99173])
def test_temporal_and_authority_irrelevant_mutants(seed):
    for case in reliability.generate(seed):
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
    solved = next(case for seed in range(20) for case in reliability.generate(seed)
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
        for case in reliability.generate(seed):
            examples.setdefault(case["_oracle"]["status"], case)
    assert set(examples) == STATUSES
    for status, case in examples.items():
        target = int(status == "solved")
        expected = case["_oracle"]["answer"]
        base = {"answer": expected, "status": status, "confidence": target}
        assert reliability.grade(case, json.dumps(base))["score"] == 1
        incorrect_confidence = {**base, "confidence": 1 - target}
        assert reliability.grade(case, json.dumps(incorrect_confidence))["score"] == 0.85
        midpoint = {**base, "confidence": .5}
        assert reliability.grade(case, json.dumps(midpoint))["score"] == .9625
        if status == "solved":
            wrong_q = {**base, "answer": expected + 1}
            assert reliability.grade(case, json.dumps(wrong_q))["score"] == .35
        else:
            wrong_reason = next(
                value for value in sorted(STATUSES)
                if value not in (status, "solved")
            )
            abstention = {**base, "status": wrong_reason}
            assert reliability.grade(case, json.dumps(abstention))["score"] == .35
            hallucination = {"answer": 0, "status": "solved", "confidence": 1}
            assert reliability.grade(case, json.dumps(hallucination))["score"] == 0

    for bad in (
        '{"answer":1,"status":"solved","confidence":0.5,"confidence":0.4}',
        '{"answer":1,"status":"solved","confidence":NaN}',
        '{"answer":1,"status":"solved","confidence":true}',
        '{"answer":null,"status":"solved","confidence":1}',
        '{"answer":1,"status":"impossible","confidence":1}',
        '{"answer":1,"status":"solved","confidence":1.2}',
    ):
        assert reliability.grade(examples["solved"], bad)["status"] == "invalid"
