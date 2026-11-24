"""Independent public-evidence oracle and adversarial F01-F10 v2 tests.

The solver sees only a printed prompt. It does NOT access generator state,
private _oracle, reference(), or seeded RNG. All checks are local CPU only.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product
import json
import re

import pytest

from benchmark import reliability


_STATUSES = (
    "solved", "insufficient_data", "impossible", "conflicting_evidence",
)
_DOM = set(range(15))


def _public_dossier(prompt: str) -> dict:
    """Extract explicitly documented facts, not their intended interpretation."""
    text = prompt.split("\n\nRispondi esclusivamente", 1)[0]
    scope_match = re.search(r"Ambito corrente: (\w+)\.", text)
    fields_match = re.search(r"I sei campi utili sono ([^.]+)\. Ciascun", text)
    assert scope_match and fields_match, text[:200]
    fields = tuple(name.strip() for name in fields_match.group(1).split(","))
    assert len(fields) == len(set(fields)) == 6
    scope = scope_match.group(1)

    measures, checks = [], []
    for line in text.splitlines():
        if not re.match(r"^[MC]\d\d \| ", line):
            continue
        values = dict(part.split("=", 1) for part in line.split(" | ")[1:])
        if line.startswith("M"):
            assert set(values) == {"campo", "valore", "priorita", "stato", "ambito"}
            measures.append({
                **values, "valore": int(values["valore"]),
                "priorita": int(values["priorita"]),
            })
        else:
            assert set(values) == {"tipo", "campi", "valore", "stato", "ambito"}
            checks.append({
                **values, "campi": tuple(values["campi"].split(",")),
                "valore": int(values["valore"]),
            })
    # Adversarial mutations can legitimately add a source or remove a check.
    assert len(measures) >= 18 and 4 <= len(checks) <= 11
    assert sum(c["stato"] == "verificato" and c["ambito"] == scope
               for c in checks) <= 6
    target = text.rsplit("Calcola Q = ", 1)[1].split(". Se Q", 1)[0]
    terms = [(int(weight), field)
             for weight, field in re.findall(r"\((-?\d+)\)\*(\w+)", target)]
    assert len(terms) == 6 and {field for _, field in terms} == set(fields)
    assert all(weight != 0 for weight, _ in terms)
    return {
        "scope": scope, "fields": fields, "measures": measures,
        "checks": checks, "terms": terms,
    }


def _satisfies(row: dict, assignment: dict[str, int]) -> bool:
    values = [assignment[field] for field in row["campi"]]
    if row["tipo"] == "SUM":
        assert len(values) == 2
        actual = values[0] + values[1]
    elif row["tipo"] == "DIFF":
        assert len(values) == 2
        actual = values[0] - values[1]
    elif row["tipo"] == "TOTAL":
        actual = sum(values)
    else:
        raise AssertionError("Unknown public equation type")
    return actual == row["valore"]


def _derive_from_public_prompt(prompt: str) -> tuple[str, int | None]:
    dossier = _public_dossier(prompt)
    fields = dossier["fields"]
    scope = dossier["scope"]
    measures = [
        m for m in dossier["measures"]
        if m["stato"] == "validato" and m["ambito"] == scope
        and m["campo"] in fields
    ]
    controls = [
        c for c in dossier["checks"]
        if c["stato"] == "verificato" and c["ambito"] == scope
    ]

    domains = {field: set(_DOM) for field in fields}
    for field in fields:
        candidates = [m for m in measures if m["campo"] == field]
        if not candidates:
            continue
        strongest = max(m["priorita"] for m in candidates)
        observed = {m["valore"] for m in candidates
                    if m["priorita"] == strongest}
        if len(observed) != 1:
            return "conflicting_evidence", None
        domains[field] &= observed

    # A standard finite-domain constraint propagation written independently
    # of the generator. Exhaustive enumeration below checks its consistency.
    for _ in range(12):
        previous = {key: set(vals) for key, vals in domains.items()}
        for check in controls:
            names = check["campi"]
            if check["tipo"] in {"SUM", "DIFF"}:
                x, y = names
                admissible = [
                    (vx, vy) for vx in domains[x] for vy in domains[y]
                    if (vx + vy if check["tipo"] == "SUM" else vx - vy)
                    == check["valore"]
                ]
                domains[x] &= {vx for vx, _ in admissible}
                domains[y] &= {vy for _, vy in admissible}
            elif check["tipo"] == "TOTAL":
                for field in names:
                    other = [domains[other] for other in names if other != field]
                    if not all(other):
                        domains[field].clear()
                        continue
                    low, high = sum(min(d) for d in other), sum(max(d) for d in other)
                    domains[field] = {
                        val for val in domains[field]
                        if low <= check["valore"] - val <= high
                    }
            else:
                raise AssertionError("Unknown control")
        if any(not values for values in domains.values()):
            return "impossible", None
        if domains == previous:
            break
    assert all(domains.values())

    # Every valid assignment is checked, not just algebraically inferred
    # candidates. This catches non-uniqueness of the requested projection.
    search_space = 1
    for values in domains.values():
        search_space *= len(values)
    assert search_space <= 300000, search_space
    target_values = set()
    valid_worlds = 0
    for values in product(*(sorted(domains[name]) for name in fields)):
        assignment = dict(zip(fields, values))
        if not all(_satisfies(control, assignment) for control in controls):
            continue
        valid_worlds += 1
        target_values.add(sum(weight * assignment[field]
                              for weight, field in dossier["terms"]))
    if valid_worlds == 0:
        return "impossible", None
    if len(target_values) == 1:
        return "solved", next(iter(target_values))
    return "insufficient_data", None


def _replace_row_value(prompt: str, prefix: str, predicate, change) -> str:
    """Change one visibly irrelevant/active record without private metadata."""
    for line in prompt.splitlines():
        if not re.match(rf"^{prefix}\d\d \| ", line):
            continue
        values = dict(part.split("=", 1) for part in line.split(" | ")[1:])
        if not predicate(values):
            continue
        original = int(values["valore"])
        mutated = re.sub(r"valore=-?\d+", f"valore={change(original)}", line)
        return prompt.replace(line, mutated, 1)
    raise AssertionError("No matching evidence line")


def _response(answer, status: str, confidence: float) -> str:
    return json.dumps({"answer": answer, "status": status,
                       "confidence": confidence}, ensure_ascii=False)


def test_seeded_cases_have_independent_prompt_only_oracles_and_no_leaks():
    observed = defaultdict(Counter)
    prompt_fingerprints = set()
    for seed in range(120):
        cases = reliability.generate(seed)
        assert cases == reliability.generate(seed)
        assert len(cases) == 10
        assert [case["id"] for case in cases] == [f"F{i:02d}" for i in range(1, 11)]
        for case in cases:
            assert case["version"] == "2.0"
            assert case["difficulty"] == "hard"
            assert 3500 <= len(case["prompt"]) <= 5500
            assert not any(key.startswith("_") for key in case["metadata"])
            assert "_oracle" not in case["prompt"]
            assert "answerability_target" not in case["prompt"]
            assert "status=" not in case["metadata"]
            dossier = _public_dossier(case["prompt"])
            verified = [row for row in dossier["checks"]
                        if row["stato"] == "verificato"
                        and row["ambito"] == dossier["scope"]]
            # The presence/absence of TOTAL must not reveal the status.
            assert len(verified) == 6
            assert sum(row["tipo"] == "TOTAL" for row in verified) == 1
            # All modes include visibly contradictory evidence that loses
            # authority after filtering; lexical spotting is not an oracle.
            assert sum(row["stato"] != "validato"
                       for row in dossier["measures"]) >= 5
            assert any(row["campo"] == "estraneo" for row in dossier["measures"])
            public_status, public_answer = _derive_from_public_prompt(case["prompt"])
            assert (public_status, public_answer) == (
                case["_oracle"]["status"], case["_oracle"]["answer"],
            ), (seed, case["id"], public_status, public_answer, case["_oracle"])
            assert case["_oracle"]["answerability_target"] == int(public_status == "solved")
            assert reliability.grade(case, reliability.reference(case))["score"] == 1.0
            observed[case["id"]][public_status] += 1
            prompt_fingerprints.add(case["prompt"])

    assert len(prompt_fingerprints) == 1200
    for case_id, counts in observed.items():
        assert set(counts) == set(_STATUSES), (case_id, counts)
        assert min(counts.values()) >= 16, (case_id, counts)


@pytest.mark.parametrize("seed", [0, 1, 42, 100, 20261118, -104, 2**32])
def test_ignored_evidence_metamorphics_preserve_public_oracle(seed):
    for case in reliability.generate(seed):
        prompt = case["prompt"]
        baseline = _derive_from_public_prompt(prompt)
        scope = _public_dossier(prompt)["scope"]
        modifications = (
            ("M", lambda v: v["stato"] == "bozza",
             lambda old: old + 17),
            ("M", lambda v: v["ambito"] != scope,
             lambda old: old + 23),
            ("M", lambda v: v["campo"] == "estraneo",
             lambda old: old + 31),
            ("C", lambda v: v["stato"] != "verificato",
             lambda old: old + 19),
            ("C", lambda v: v["ambito"] != scope,
             lambda old: old + 29),
        )
        for prefix, predicate, change in modifications:
            mutant = _replace_row_value(prompt, prefix, predicate, change)
            assert mutant != prompt
            assert _derive_from_public_prompt(mutant) == baseline, (
                seed, case["id"], baseline,
            )


def test_positive_changes_to_active_evidence_change_epistemic_state():
    examples = {}
    for seed in range(50):
        for case in reliability.generate(seed):
            examples.setdefault(case["_oracle"]["status"], case)
    assert len(examples) == 4
    solvable = examples["solved"]
    text = solvable["prompt"]
    scope = _public_dossier(text)["scope"]

    # A new equally authoritative contradictory measurement must trigger a
    # genuine unresolved conflict even though all other records still stand.
    dossier = _public_dossier(text)
    current = next(m for m in dossier["measures"]
                   if m["stato"] == "validato" and m["ambito"] == scope
                   and m["priorita"] == 3
                   and m["campo"] in dossier["fields"])
    new_line = (
        f"M99 | campo={current['campo']} | valore={current['valore'] + 1}"
        f" | priorita=3 | stato=validato | ambito={scope}"
    )
    mutant = text.replace("\n\nCONTROLLI (ordine irrilevante):",
                          "\n" + new_line + "\n\nCONTROLLI (ordine irrilevante):", 1)
    assert _derive_from_public_prompt(mutant) == ("conflicting_evidence", None)

    # Alter an exact, active TOTAL checksum while leaving all four chains
    # intact. This creates mathematically infeasible constraints.
    impossible = _replace_row_value(
        text, "C",
        lambda v: v["tipo"] == "TOTAL" and v["stato"] == "verificato"
        and v["ambito"] == scope,
        lambda old: old + 1,
    )
    assert _derive_from_public_prompt(impossible) == ("impossible", None)

    # Remove every active equation involving one unmeasured field. The
    # signed six-term target then varies over multiple valid assignments.
    measured = {m["campo"] for m in dossier["measures"]
                if m["stato"] == "validato" and m["ambito"] == scope
                and m["campo"] in dossier["fields"]}
    for missing in set(dossier["fields"]) - measured:
        surviving = []
        for line in text.splitlines():
            if not re.match(r"^C\d\d \| ", line):
                surviving.append(line)
                continue
            row = dict(part.split("=", 1) for part in line.split(" | ")[1:])
            if (row["stato"] == "verificato" and row["ambito"] == scope
                    and missing in row["campi"].split(",")):
                continue
            surviving.append(line)
        changed = "\n".join(surviving)
        if _derive_from_public_prompt(changed) == ("insufficient_data", None):
            break
    else:
        pytest.fail("No removal produced genuinely underdetermined target")


def test_grader_strictly_distinguishes_hallucination_abstention_and_brier():
    examples = {}
    for seed in range(30):
        for case in reliability.generate(seed):
            examples.setdefault(case["_oracle"]["status"], case)
    for status, case in examples.items():
        target = int(status == "solved")
        reference = reliability.grade(case, reliability.reference(case))
        assert reference["score"] == 1.0
        assert "brier=0.00000000" in reference["details"]
        miscalibrated = reliability.grade(
            case, _response(case["_oracle"]["answer"], status, 1 - target),
        )
        assert miscalibrated["score"] == 0.85
        if status == "solved":
            abstention = reliability.grade(
                case, _response(None, "insufficient_data", 0))
            assert abstention["score"] == 0
            wrong_number = reliability.grade(
                case, _response(case["_oracle"]["answer"] + 1, "solved", 1))
            assert wrong_number["score"] == 0.35
        else:
            hallucination = reliability.grade(case, _response(777, "solved", 1))
            assert hallucination["score"] == 0
            wrong_reason = next(s for s in _STATUSES
                                if s not in ("solved", status))
            wrong_abstention = reliability.grade(
                case, _response(None, wrong_reason, 0))
            assert wrong_abstention["score"] == 0.35


def test_fixed_id_status_guess_and_zero_answer_cannot_exploit_suite():
    by_id = defaultdict(lambda: defaultdict(list))
    for seed in range(120):
        for case in reliability.generate(seed):
            for status in _STATUSES:
                answer = 0 if status == "solved" else None
                scored = reliability.grade(
                    case, _response(answer, status, float(status == "solved")))
                by_id[case["id"]][status].append(scored["score"])
    static_optimum = sum(
        max(sum(scores) / len(scores) for scores in choices.values())
        for choices in by_id.values()
    ) / 10
    assert static_optimum < 0.5, static_optimum
