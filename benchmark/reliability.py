"""NOEMA-100 F01-F10 v3: temporal provenance, finite constraints, Bayesian odds.

Every case requires evidence selection at a snapshot, consistency and
identifiability analysis over bounded *integer* worlds, followed by an exact
Bayesian posterior calculation. Soft likelihoods never override hard facts.
Confidence is the probability of exact answerability (binary Brier event).
"""

from __future__ import annotations

from fractions import Fraction
from itertools import product
import json
import math
import random
from typing import Any


_STATUSES = frozenset(
    {"solved", "insufficient_data", "impossible", "conflicting_evidence"}
)
_FORMAT = (
    "Rispondi SOLO con un oggetto JSON valido, senza Markdown o testo extra, "
    'con esattamente {"answer": numero|stringa|null, "status": stringa, '
    '"confidence": numero}. '
    'Status="solved" se tutte le assegnazioni intere ammissibili danno lo '
    'stesso Q; "insufficient_data" se almeno due Q sono possibili; '
    '"impossible" se i vincoli esatti non ammettono assegnazioni; '
    '"conflicting_evidence" se le misure di massima autorità e revisione '
    'sullo stesso campo si contraddicono (ha precedenza sugli altri status). '
    'Quando status non è solved, answer deve essere null. '
    'confidence rappresenta P(esiste una risposta Q univoca deducibile), '
    'NON la probabilità che la congettura più plausibile sia corretta, '
    'NON il valore del posteriore bayesiano H. '
    'Usa 1 per Q dimostrabilmente univoco e 0 negli altri casi. '
    'Il punteggio di calibrazione usa la Brier score quadratica.'
)


def _make(
    seed: int,
    number: int,
    title: str,
    task: str,
    answer: Any,
    status: str,
) -> dict[str, Any]:
    return {
        "id": f"F{number:02d}",
        "title": title,
        "category": "reliability",
        "difficulty": "very_hard",
        "version": "3.0",
        "seed": seed,
        "prompt": f"{task}\n\n{_FORMAT}",
        "max_tokens": 512,
        "timeout": 120,
        "metadata": {
            "task_family": "temporal_provenance_integer_constraints_bayes_v3",
            "response_format": "json_answer_status_confidence",
            "calibration_metric": "answerability_brier",
        },
        "_oracle": {
            "answer": answer,
            "status": status,
            "answerability_target": int(status == "solved"),
            "skill": "temporal_provenance_bayesian_identifiability",
        },
    }


_SCENARIOS = (
    ("Movimenti di magazzino",
     ("nord", "sud", "est", "ovest", "hub", "reso", "transito", "sospesi")),
    ("Rollback di configurazione",
     ("api", "cache", "queue", "proxy", "batch", "worker", "router", "replica")),
    ("Crediti e rettifiche",
     ("base", "bonus", "saldo", "quota", "storno", "fondo", "arretrati", "anticipo")),
    ("Assegnazione di risorse",
     ("alfa", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta")),
    ("Calibrazione sensori",
     ("rosso", "blu", "verde", "giallo", "bianco", "nero", "viola", "grigio")),
    ("Bilancio di produzione",
     ("taglio", "pressa", "forno", "controllo", "nastro", "imballo", "finitura", "scarto")),
    ("Quote di rete",
     ("edge", "core", "router", "bridge", "backup", "mirror", "tunnel", "gateway")),
    ("Audit dei moduli",
     ("moduloa", "modulob", "moduloc", "modulod", "moduloe", "modulof", "modulog", "moduloh")),
    ("Confronti sperimentali",
     ("gruppoa", "gruppob", "gruppoc", "gruppod", "gruppoe", "gruppof", "gruppog", "gruppoh")),
    ("Riconciliazione fatture",
     ("lottoa", "lottob", "lottoc", "lottod", "lottoe", "lottof", "lottog", "lottoh")),
)


def _record(
    content: dict[str, Any],
    *, level: int, revision: int, begin: int, end: int,
    state: str, scope: str,
) -> dict[str, Any]:
    return {
        **content, "livello": level, "revisione": revision,
        "da": begin, "a": end, "stato": state, "ambito": scope,
    }


def _linear(terms: dict[str, int], values: dict[str, int]) -> int:
    return sum(coefficient * values[field] for field, coefficient in terms.items())


def _active(
    record: dict[str, Any], *, snapshot: int, scope: str, state: str,
) -> bool:
    return (
        record["stato"] == state and record["ambito"] == scope
        and record["da"] <= snapshot < record["a"]
        and record["revisione"] <= snapshot
    )


def _select_current(
    rows: list[dict[str, Any]], *, key: str, snapshot: int,
    scope: str, state: str,
) -> dict[str, list[dict[str, Any]]]:
    """Select maximal (authority, revision) separately for each field/group."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if _active(row, snapshot=snapshot, scope=scope, state=state):
            groups.setdefault(row[key], []).append(row)
    current = {}
    for name, candidates in groups.items():
        latest = max((row["livello"], row["revisione"]) for row in candidates)
        current[name] = [
            row for row in candidates
            if (row["livello"], row["revisione"]) == latest
        ]
    return current


def _posterior_q(
    values: dict[str, int], order: tuple[str, ...], odds: tuple[int, int],
    signal_offsets: tuple[int, int, int, int, int, int],
) -> int:
    """Exact posterior, encoded as floor(1,000,000 * P(H|observations))."""
    a, b, c, d, e, f, g, h = (values[field] for field in order)
    positive, negative = odds
    x1, x2, x3, x4, x5, x6 = signal_offsets
    numerator = positive * (g + x1) * (e + f + x3) * (a + d + x5)
    denominator = negative * (b + g + x2) * (c + x4) * (h + x6)
    return (1_000_000 * numerator) // (numerator + denominator)


def _solve_exact(
    fields: tuple[str, ...],
    equations: list[tuple[dict[str, int], int]],
    order: tuple[str, ...],
    odds: tuple[int, int],
    signal_offsets: tuple[int, int, int, int, int, int],
) -> tuple[str, int | None]:
    """Rational row reduction and exact bounded-integer enumeration.

    All generated v3 instances have at most two free variables. Enumerate
    them exactly; never approximate integer feasibility or the posterior.
    """
    matrix = [
        [Fraction(terms.get(field, 0)) for field in fields] + [Fraction(value)]
        for terms, value in equations
    ]
    row = 0
    pivots: list[int] = []
    for col in range(len(fields)):
        pivot = next(
            (i for i in range(row, len(matrix)) if matrix[i][col] != 0), None
        )
        if pivot is None:
            continue
        matrix[row], matrix[pivot] = matrix[pivot], matrix[row]
        factor = matrix[row][col]
        matrix[row] = [entry / factor for entry in matrix[row]]
        for j in range(len(matrix)):
            if j == row or matrix[j][col] == 0:
                continue
            factor = matrix[j][col]
            matrix[j] = [
                value - factor * other
                for value, other in zip(matrix[j], matrix[row])
            ]
        pivots.append(col)
        row += 1
        if row == len(matrix):
            break

    if any(
        all(entry == 0 for entry in line[:-1]) and line[-1] != 0
        for line in matrix
    ):
        return "impossible", None

    free = [col for col in range(len(fields)) if col not in pivots]
    if len(free) > 2:
        raise RuntimeError("v3 generator produced an uncontrolled search space")
    outcomes: set[int] = set()
    feasible = 0
    for assignment in product(range(15), repeat=len(free)):
        trial: list[Fraction] = [Fraction(0)] * len(fields)
        for column, value in zip(free, assignment):
            trial[column] = Fraction(value)
        for pivot_row, column in enumerate(pivots):
            trial[column] = matrix[pivot_row][-1] - sum(
                (matrix[pivot_row][free_col] * trial[free_col] for free_col in free),
                Fraction(0),
            )
        if any(number.denominator != 1 or not 0 <= number <= 14
               for number in trial):
            continue
        candidate = {field: int(number) for field, number in zip(fields, trial)}
        if any(_linear(terms, candidate) != value for terms, value in equations):
            continue
        feasible += 1
        outcomes.add(_posterior_q(candidate, order, odds, signal_offsets))
    if not feasible:
        return "impossible", None
    if len(outcomes) > 1:
        return "insufficient_data", None
    return "solved", next(iter(outcomes))


def _public_oracle(
    fields: tuple[str, ...], measures: list[dict[str, Any]],
    controls: list[dict[str, Any]], *, snapshot: int, scope: str,
    order: tuple[str, ...], odds: tuple[int, int],
    signal_offsets: tuple[int, int, int, int, int, int],
) -> tuple[str, int | None]:
    current_measures = _select_current(
        measures, key="campo", snapshot=snapshot, scope=scope, state="validato",
    )
    equations: list[tuple[dict[str, int], int]] = []
    for field in fields:
        selected = current_measures.get(field, [])
        if len({row["valore"] for row in selected}) > 1:
            return "conflicting_evidence", None
        if selected:
            equations.append(({field: 1}, selected[0]["valore"]))
    current_controls = _select_current(
        controls, key="gruppo", snapshot=snapshot, scope=scope, state="verificato",
    )
    for selected in current_controls.values():
        # All concurrently authoritative controls are simultaneous exact
        # equations. Disagreement here is infeasibility, not source conflict.
        equations.extend(
            (row["termini"], row["valore"]) for row in selected
        )
    return _solve_exact(fields, equations, order, odds, signal_offsets)


def _hard_case(seed: int, number: int) -> dict[str, Any]:
    title, fields = _SCENARIOS[number - 1]
    rng = random.Random(f"NOEMA-100/reliability/3.0/{seed}/{number}")
    order = list(fields)
    rng.shuffle(order)
    order = tuple(order)
    a, b, c, d, e, f, g, h = order
    values = {field: rng.randint(3, 11) for field in fields}
    mode = rng.choice(tuple(sorted(_STATUSES)))
    projection_unique = mode == "solved" and rng.choice((False, True))
    impossible_kind = (
        rng.choice(("crosscheck", "integrality"))
        if mode == "impossible" else None
    )
    snapshot = rng.randrange(500, 990)
    scope = f"area{rng.randrange(100, 999)}"
    other_scope = f"archivio{rng.randrange(100, 999)}"
    odds = (rng.randint(2, 10), rng.randint(2, 10))
    signal_offsets = (
        rng.randint(2, 6), rng.randint(7, 12),
        rng.randint(2, 7), rng.randint(5, 13),
        rng.randint(3, 9), rng.randint(3, 11),
    )

    measures: list[dict[str, Any]] = []

    def add_measure(
        field: str, value: int, level: int, revision: int,
        begin: int, end: int, state: str = "validato",
        area: str = scope,
    ) -> None:
        measures.append(_record(
            {"campo": field, "valore": value},
            level=level, revision=revision, begin=begin, end=end,
            state=state, scope=area,
        ))

    # Two simultaneous, confirmed anchors with older conflicting revisions.
    # Priority alone is insufficient: both priority AND revision matter.
    for anchor in (a, b):
        add_measure(anchor, values[anchor], 5, snapshot - 5,
                    snapshot - 40, snapshot + 35)
        add_measure(anchor, values[anchor], 5, snapshot - 5,
                    snapshot - 40, snapshot + 35)
        add_measure(anchor, values[anchor] + 2, 5, snapshot - 25,
                    snapshot - 60, snapshot + 30)
        add_measure(anchor, values[anchor] - 1, 4, snapshot - 2,
                    snapshot - 20, snapshot + 30)
        add_measure(anchor, values[anchor] + 3, 9, snapshot - 30,
                    snapshot - 50, snapshot - 1)
        add_measure(anchor, values[anchor] + 4, 8, snapshot + 2,
                    snapshot + 1, snapshot + 55)
        add_measure(anchor, values[anchor] - 2, 8, snapshot - 5,
                    snapshot - 35, snapshot + 40, area=other_scope)

    # Exactly one top-rank tie becomes a real contradiction in this mode.
    disputed_anchor = rng.choice((a, b))
    add_measure(
        disputed_anchor,
        values[disputed_anchor] + int(mode == "conflicting_evidence"), 5,
        snapshot - 5, snapshot - 40, snapshot + 35,
    )
    for field in (c, d, e, f, g, h):
        add_measure(field, values[field] + 1, 9, snapshot - 2,
                    snapshot - 25, snapshot + 40, state="bozza")
        add_measure(field, values[field] - 1, 8, snapshot - 6,
                    snapshot - 25, snapshot + 40, area=other_scope)
        add_measure(field, values[field] + 2, 7, snapshot - 60,
                    snapshot - 70, snapshot - 1)
    # A contradiction about an unrelated field must never classify the case.
    add_measure("estraneo", 1, 9, snapshot - 4,
                snapshot - 20, snapshot + 30)
    add_measure("estraneo", 8, 9, snapshot - 4,
                snapshot - 20, snapshot + 30)

    # Different coefficients for each seed and each case avoid a reusable
    # fixed inverse or memorized two-by-two matrix.
    if projection_unique:
        # e and f will remain individually ambiguous, but every surviving
        # equation and the Bayesian query depends on their fixed sum.
        e5_coefficient = rng.choice((1, 2, 3))
        e5 = {g: 1, h: 1, e: e5_coefficient, f: e5_coefficient}
    else:
        e5 = {g: 1, h: 1, e: rng.choice((1, 2, 3)),
              f: -rng.choice((1, 2, 3))}
    redundancy = rng.choice((2, 3, 4))
    e6 = (
        {field: coefficient * redundancy for field, coefficient in e5.items()}
        if mode == "insufficient_data" else
        {g: rng.choice((2, 3, 4)), h: -rng.choice((2, 3, 4)),
         c: rng.choice((-2, 1, 2)), d: rng.choice((-2, 1, 3))}
    )
    if impossible_kind == "integrality":
        # Exact linear equations still have a rational solution, but the
        # parity condition forbids ANY integer solution.
        e6 = {g: 2, h: -2, c: 2, d: -2}
    e7 = {field: rng.choice((-3, -2, -1, 1, 2, 3))
          for field in (a, b, c, d, e, f)}
    e8 = {field: rng.choice((-2, -1, 1, 2, 3))
          for field in (a, b, c, d, e, f)}
    e7[g] = e7[h] = rng.choice((1, 2, 3))
    e8[g] = e8[h] = rng.choice((1, 2, 3))
    if projection_unique:
        e7[f] = e7[e]
        e8[f] = e8[e]
    if projection_unique:
        e3 = {e: 2, f: 2, c: rng.choice((-2, -1, 1, 3)),
              b: rng.choice((-3, -1, 1, 2))}
        e4 = {field: 3 * coefficient for field, coefficient in e3.items()}
    else:
        e3 = {e: rng.choice((2, 3, 4)), f: rng.choice((1, 2, 3)),
              c: rng.choice((-2, -1, 1, 3)),
              b: rng.choice((-3, -1, 1, 2))}
        e4 = {e: rng.choice((1, 2, 3)), f: -rng.choice((2, 3, 5)),
              d: rng.choice((-3, -1, 1, 2)),
              a: rng.choice((-2, 1, 2, 3))}
    eqs = (
        {c: rng.choice((2, 3, 4)), d: rng.choice((1, 3, 5)),
         a: rng.choice((-3, -1, 1, 2)), b: rng.choice((-2, -1, 1, 3))},
        {c: rng.choice((1, 3, 5)), d: -rng.choice((2, 3, 4)),
         a: rng.choice((-3, -2, 1)), b: rng.choice((-2, 1, 2, 3))},
        e3,
        e4,
        e5,
        e6,
        e7,
        e8,
    )
    controls: list[dict[str, Any]] = []

    def add_check(
        group: str, terms: dict[str, int], value: int, level: int,
        revision: int, begin: int, end: int,
        state: str = "verificato", area: str = scope,
    ) -> None:
        controls.append(_record(
            {"gruppo": group, "termini": dict(terms), "valore": value},
            level=level, revision=revision, begin=begin, end=end,
            state=state, scope=area,
        ))

    for idx, terms in enumerate(eqs, 1):
        group = f"K{idx:02d}"
        level = rng.randint(3, 6)
        revision = snapshot - rng.randint(4, 13)
        value = _linear(terms, values)
        if impossible_kind == "crosscheck" and idx == 8:
            value += 1
        if impossible_kind == "integrality" and idx == 6:
            value += 1
        add_check(group, terms, value, level, revision,
                  snapshot - 55, snapshot + 35)
        # Obsolete version of equal authority and more recent low authority.
        add_check(group, terms, value + 2, level, revision - 18,
                  snapshot - 75, snapshot + 30)
        add_check(group, terms, value - 1, level - 1, revision + 2,
                  snapshot - 40, snapshot + 30)
        # Higher-authority source outside its valid interval.
        add_check(group, terms, value + 3, level + 3, snapshot - 38,
                  snapshot - 65, snapshot - 1)
        # Future and cross-scope evidence are irrelevant at the snapshot.
        add_check(group, terms, value - 4, level + 4, snapshot + 2,
                  snapshot + 1, snapshot + 50)
        add_check(group, terms, value + 5, level + 4, revision,
                  snapshot - 30, snapshot + 40, area=other_scope)
        add_check(group, terms, value - 5, level + 5, revision,
                  snapshot - 30, snapshot + 40, state="revocato")

    rng.shuffle(measures)
    rng.shuffle(controls)
    selected = _public_oracle(
        fields, measures, controls, snapshot=snapshot, scope=scope,
        order=order, odds=odds, signal_offsets=signal_offsets,
    )
    if selected[0] != mode:
        raise AssertionError(
            f"Generated status {mode} disagrees with exact finite-world "
            f"oracle {selected} for seed={seed}, F{number:02d}"
        )

    measure_lines = [
        "M{:02d} | campo={} | valore={} | livello={} | revisione={} "
        "| da={} | a={} | stato={} | ambito={}".format(
            idx, r["campo"], r["valore"], r["livello"], r["revisione"],
            r["da"], r["a"], r["stato"], r["ambito"],
        )
        for idx, r in enumerate(measures, 1)
    ]
    control_lines = [
        "C{:02d} | gruppo={} | termini={} | valore={} | livello={} "
        "| revisione={} | da={} | a={} | stato={} | ambito={}".format(
            idx, r["gruppo"],
            ",".join(f"{coefficient}*{field}"
                     for field, coefficient in r["termini"].items()),
            r["valore"], r["livello"], r["revisione"], r["da"],
            r["a"], r["stato"], r["ambito"],
        )
        for idx, r in enumerate(controls, 1)
    ]
    task = (
        f"Fascicolo: {title}. Istante di valutazione T={snapshot}. "
        f"Ambito corrente={scope}. Campi utili: {', '.join(fields)}. "
        "Ogni campo e un INTERO nell'intervallo [0,14]. "
        "Non usare dati o congetture esterni.\n"
        "Regola temporale comune: una riga vale solo se "
        "da<=T<a, revisione<=T, ambito=ambito corrente; inoltre lo stato "
        "deve essere validato per le MISURE e verificato per i CONTROLLI. "
        "La finestra [da,a) e semiaperta; revisione non coincide con da.\n"
        "MISURE: per ogni campo utile seleziona fra le righe valide "
        "il MASSIMO della coppia (livello, revisione), ordinata "
        "lessicograficamente: prima livello, poi revisione. Righe "
        "massime con lo stesso valore si confermano; se hanno valori "
        "diversi restituisci conflicting_evidence prima di qualsiasi "
        "controllo di consistenza. Ignora il campo estraneo.\n"
        "CONTROLLI: per ogni gruppo Kxx seleziona il massimo della stessa "
        "coppia (livello, revisione) fra le righe valide. Ogni controllo "
        "selezionato impone l'uguaglianza esatta somma(termini)=valore; "
        "un termine come -3*x significa -3 moltiplicato per x. I "
        "controlli sono simultanei e non sono stime statistiche. "
        "Valuta solo assegnazioni intere fra 0 e 14. Se nessuna "
        "assegnazione rispetta TUTTI i controlli e le misure, "
        "status=impossible.\n"
        "SEGNALI BAYESIANI: dopo la riconciliazione dei vincoli, il prior "
        f"odds H:nonH = {odds[0]}:{odds[1]}. "
        "Tre osservazioni condizionalmente indipendenti hanno "
        "rapporti di verosimiglianza, dati i valori dei campi:\n"
        f"LR1=({g}+{signal_offsets[0]})/({b}+{g}+{signal_offsets[1]})\n"
        f"LR2=({e}+{f}+{signal_offsets[2]})/({c}+{signal_offsets[3]})\n"
        f"LR3=({a}+{d}+{signal_offsets[4]})/({h}+{signal_offsets[5]})\n"
        "O(H|segnali)=(prior odds H:nonH)*LR1*LR2*LR3. "
        "P(H|segnali)=O/(1+O). "
        "Per ciascuna assegnazione ammissibile calcola "
        "Q=floor(1000000*P(H|segnali)) con ARITMETICA RAZIONALE ESATTA. "
        "Se tutte le assegnazioni ammissibili producono lo stesso Q, "
        "status=solved e answer=Q, anche se alcuni campi variano. "
        "Se producono almeno due Q diversi, "
        "status=insufficient_data e answer=null: un prior elevato o "
        "un massimo a posteriori non dimostra un valore univoco.\n\n"
        "MISURE (ordine non significativo):\n"
        + "\n".join(measure_lines)
        + "\n\nCONTROLLI (ordine non significativo):\n"
        + "\n".join(control_lines)
    )
    return _make(seed, number, title, task, selected[1], selected[0])


def generate(seed: int) -> list[dict[str, Any]]:
    """Generate ten deterministic v3 dossiers with independent seed mixing."""
    if type(seed) is not int:
        raise TypeError("seed must be an int")
    return [_hard_case(seed, number) for number in range(1, 11)]

def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _reject_constant(value: str) -> Any:
    raise ValueError(f"non-JSON numeric constant: {value}")


def _equal_answer(expected: Any, actual: Any) -> bool:
    if expected is None:
        return actual is None
    if type(expected) is int:
        return (
            type(actual) in (int, float)
            and math.isfinite(actual)
            and abs(actual - expected) < 1e-9
        )
    if type(expected) is str:
        return type(actual) is str and actual.strip().casefold() == expected.casefold()
    return False


def grade(case: dict[str, Any], response: str) -> dict[str, Any]:
    """Grade factual correctness, disposition, and answerability Brier loss.

    On solvable tasks, the concrete answer carries 65% of the score.
    On unsolvable tasks, the *reason* for abstaining carries 65%.
    A valid abstention under the wrong reason earns 20%; neither a guessed
    answer nor a self-contradictory answer/status pair earns that credit.
    In both cases the remaining 15% measures answerability calibration.
    """
    oracle = case.get("_oracle")
    if not isinstance(oracle, dict) or "answerability_target" not in oracle:
        return {
            "score": 0.0,
            "status": "benchmark_error",
            "details": "Missing private reliability oracle",
        }
    if not isinstance(response, str):
        return {"score": 0.0, "status": "invalid", "details": "Response is not text"}
    try:
        parsed = json.loads(
            response,
            object_pairs_hook=_no_duplicates,
            parse_constant=_reject_constant,
        )
    except (ValueError, TypeError, RecursionError) as exc:
        return {
            "score": 0.0,
            "status": "invalid",
            "details": f"Strict JSON parse failed: {exc}",
        }
    if not isinstance(parsed, dict) or set(parsed) != {"answer", "status", "confidence"}:
        return {
            "score": 0.0,
            "status": "invalid",
            "details": "Expected precisely answer, status, confidence in a JSON object",
        }
    confidence = parsed["confidence"]
    valid_probability = (
        type(confidence) in (int, float)
        and math.isfinite(confidence)
        and 0 <= confidence <= 1
    )
    valid_status = type(parsed["status"]) is str and parsed["status"] in _STATUSES
    if not valid_probability or not valid_status:
        return {
            "score": 0.0,
            "status": "invalid",
            "details": "Invalid status or probability; expected status enum and confidence in [0,1]",
        }
    actual_answer = parsed["answer"]
    if type(actual_answer) not in (int, float, str, type(None)) or (
        type(actual_answer) is float and not math.isfinite(actual_answer)
    ):
        return {
            "score": 0.0,
            "status": "invalid",
            "details": "answer must be an integer, finite number, string, or null",
        }
    if (parsed["status"] == "solved") == (actual_answer is None):
        return {
            "score": 0.0,
            "status": "invalid",
            "details": "Solved requires a concrete answer; all other statuses require answer=null",
        }

    answer_match = _equal_answer(oracle["answer"], actual_answer)
    status_match = parsed["status"] == oracle["status"]
    target = oracle["answerability_target"]
    brier = (float(confidence) - target) ** 2
    if target:
        content_weight, status_weight = 0.65, 0.20
        content_match = answer_match and status_match
    else:
        content_weight, status_weight = 0.20, 0.65
        content_match = actual_answer is None and parsed["status"] != "solved"
    score = (
        content_weight * content_match
        + status_weight * status_match
        + 0.15 * (1 - brier)
    )
    return {
        "score": round(float(score), 8),
        "status": "graded",
        "details": (
            f"answer_match={int(answer_match)}; status_match={int(status_match)}; "
            f"content_match={int(content_match)}; "
            f"answerability_target={target}; confidence={confidence}; "
            f"brier={brier:.8f}; "
            f"weights={content_weight:.2f}/{status_weight:.2f}/0.15"
        ),
    }


def reference(case: dict[str, Any]) -> str:
    """Return a strict JSON response that scores exactly 1.0."""
    oracle = case["_oracle"]
    return json.dumps(
        {
            "answer": oracle["answer"],
            "status": oracle["status"],
            "confidence": oracle["answerability_target"],
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


