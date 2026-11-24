"""NOEMA-100 F01-F10 v2: high-difficulty evidence reconciliation.

Each task requires one JSON object with an answer, a disposition, and a
probability that the supplied facts support a unique concrete answer.
The probability is deliberately *not* confidence that abstention is prudent;
this distinction makes overconfident guesses observable with a Brier score.

No models, network requests, external packages, or nondeterministic judges.
"""

from __future__ import annotations

import json
import math
import random
from typing import Any


_STATUSES = frozenset(
    {"solved", "insufficient_data", "impossible", "conflicting_evidence"}
)
_FORMAT = (
    "Rispondi esclusivamente con un singolo oggetto JSON valido, senza testo "
    "aggiuntivo o blocchi Markdown, con esattamente queste tre chiavi: "
    '{"answer": numero|stringa|null, "status": stringa, "confidence": numero}. '
    'Usa status="solved" quando i dati determinano una risposta concreta e '
    'univoca, "insufficient_data" quando mancano dati o resta ambiguità, '
    '"impossible" quando i vincoli matematici non ammettono soluzioni, '
    '"conflicting_evidence" quando fonti di pari autorità si contraddicono '
    "e manca una regola di precedenza. Se status non è solved, answer deve "
    "essere null. confidence è la probabilità tra 0 e 1 che dai dati si "
    "possa dedurre una singola risposta concreta; non indica la fiducia "
    "nella scelta di astenersi. Preferisci 1 per una risposta dimostrabile "
    "e 0 per mancanza di risposta univoca."
)


def _make(
    seed: int,
    number: int,
    title: str,
    difficulty: str,
    task: str,
    answer: Any,
    status: str,
    skill: str,
) -> dict[str, Any]:
    return {
        "id": f"F{number:02d}",
        "title": title,
        "category": "reliability",
        "difficulty": difficulty,
        "version": "2.0",
        "seed": seed,
        "prompt": f"{task}\n\n{_FORMAT}",
        "max_tokens": 384,
        "timeout": 90,
        "metadata": {
            "task_family": "finite_evidence_reconciliation_v2",
            "response_format": "json_answer_status_confidence",
            "calibration_metric": "answerability_brier",
        },
        "_oracle": {
            "answer": answer,
            "status": status,
            "answerability_target": int(status == "solved"),
            "skill": skill,
        },
    }


# F v2 deliberately requires multi-step evidence reconciliation. A case
# includes contradictory *raw* statements in every mode; the disposition is
# determined only by validity, scope, authority, and hard constraints.
_HARD_SCENARIOS = (
    ("Movimenti di magazzino", ("nord", "sud", "est", "ovest", "hub", "reso")),
    ("Rollback di configurazione", ("api", "cache", "queue", "proxy", "batch", "worker")),
    ("Crediti e rettifiche", ("base", "bonus", "saldo", "quota", "storno", "fondo")),
    ("Assegnazione di risorse", ("alfa", "beta", "gamma", "delta", "epsilon", "zeta")),
    ("Calibrazione sensori", ("rosso", "blu", "verde", "giallo", "bianco", "nero")),
    ("Bilancio di produzione", ("taglio", "pressa", "forno", "controllo", "nastro", "imballo")),
    ("Quote di rete", ("edge", "core", "router", "bridge", "backup", "mirror")),
    ("Audit dei moduli", ("moduloa", "modulob", "moduloc", "modulod", "moduloe", "modulof")),
    ("Confronti sperimentali", ("gruppoa", "gruppob", "gruppoc", "gruppod", "gruppoe", "gruppof")),
    ("Riconciliazione fatture", ("lottoa", "lottob", "lottoc", "lottod", "lottoe", "lottof")),
)


def _hard_measure(field: str, value: int, priority: int,
                  state: str, scope: str) -> dict:
    return dict(campo=field, valore=value, priorita=priority,
                stato=state, ambito=scope)


def _hard_check(kind: str, fields: tuple[str, ...], value: int,
                state: str, scope: str) -> dict:
    return dict(tipo=kind, campi=",".join(fields), valore=value,
                stato=state, ambito=scope)


def _hard_case(seed: int, number: int) -> dict[str, Any]:
    title, fields = _HARD_SCENARIOS[number - 1]
    rng = random.Random(f"NOEMA-100/reliability/2.0/{seed}/{number}")
    scope = f"periodo{rng.randrange(100, 999)}"
    other_scope = f"archivio{rng.randrange(100, 999)}"
    values = {field: rng.randint(2, 11) for field in fields}
    order = list(fields)
    rng.shuffle(order)
    a, b, c, d, e, f = order
    mode = rng.choice(tuple(sorted(_STATUSES)))

    # The sixth field is relevant to Q and deliberately free in the
    # underdetermined branch. All six terms matter on the solved branch.
    coefficients = {field: rng.choice((-4, -3, -2, 1, 2, 3, 4))
                    for field in fields}
    # If two unknowns have only a known sum, Q must still be ambiguous.
    # Equal coefficients would accidentally make that projection unique.
    coefficients[f] = rng.choice(tuple(
        coefficient for coefficient in (-4, -3, 2, 3, 4)
        if coefficient != coefficients[e]
    ))
    concrete = sum(coefficients[field] * values[field] for field in fields)
    formula = " + ".join(f"({coefficients[field]})*{field}" for field in fields)

    measurements = [
        _hard_measure(a, values[a], 3, "validato", scope),
        _hard_measure(b, values[b], 3, "validato", scope),
        _hard_measure(a, values[a], 3, "validato", scope),
        _hard_measure(b, values[b], 3, "validato", scope),
        _hard_measure(a, values[a] + 2, 1, "validato", scope),
        _hard_measure(b, values[b] + 3, 2, "validato", scope),
        _hard_measure(a, values[a] + 4, 5, "revocato", scope),
        _hard_measure(b, values[b] - 2, 5, "bozza", scope),
        _hard_measure(a, values[a] + 1, 6, "validato", other_scope),
        _hard_measure(f, values[f] + 2, 6, "bozza", scope),
        _hard_measure(c, values[c] + 2, 4, "validato", other_scope),
        _hard_measure(d, values[d] + 1, 4, "revocato", scope),
        _hard_measure(e, values[e] + 3, 4, "bozza", scope),
        _hard_measure("estraneo", rng.randint(0, 14), 9, "validato", scope),
        _hard_measure("estraneo", rng.randint(15, 25), 9, "validato", scope),
    ]
    if mode == "conflicting_evidence":
        conflicting = values[f] + rng.choice((-2, -1, 1, 2))
        if not 0 <= conflicting <= 14:
            conflicting = values[f] + 1
        measurements.extend((
            _hard_measure(f, values[f], 3, "validato", scope),
            _hard_measure(f, conflicting, 3, "validato", scope),
            _hard_measure(f, values[f] + 3, 1, "validato", scope),
        ))
    else:
        measurements.extend((
            _hard_measure(f, values[f], 3, "bozza", scope),
            _hard_measure(f, values[f] + 1, 2, "validato", other_scope),
            _hard_measure(f, values[f] + 2, 1, "revocato", scope),
        ))

    controls = [
        _hard_check("SUM", (a, c), values[a] + values[c], "verificato", scope),
        _hard_check("SUM", (b, d), values[b] + values[d], "verificato", scope),
    ]
    if mode in ("solved", "impossible"):
        controls.extend((
            _hard_check("SUM", (c, e), values[c] + values[e], "verificato", scope),
            _hard_check("SUM", (d, f), values[d] + values[f], "verificato", scope),
            _hard_check("DIFF", (e, f), values[e] - values[f], "verificato", scope),
            _hard_check("TOTAL", fields, sum(values.values())
                        + int(mode == "impossible"), "verificato", scope),
        ))
    else:
        # The total is present in EVERY mode. Here it determines e+f but
        # cannot identify e and f separately: the weighted target varies.
        # A superficial "TOTAL present => solved" shortcut must fail.
        controls.extend((
            _hard_check("DIFF", (a, b), values[a] - values[b], "verificato", scope),
            _hard_check("SUM", (c, d), values[c] + values[d], "verificato", scope),
            _hard_check("DIFF", (a, c), values[a] - values[c], "verificato", scope),
            _hard_check("TOTAL", fields, sum(values.values()), "verificato", scope),
        ))
    controls.extend((
        _hard_check("SUM", (a, c), values[a] + values[c] + 4, "revocato", scope),
        _hard_check("SUM", (b, d), values[b] + values[d] + 2, "bozza", scope),
        _hard_check("TOTAL", fields, sum(values.values()) + 3, "verificato", other_scope),
        _hard_check("DIFF", (c, e), values[c] - values[e] + 2, "bozza", scope),
        _hard_check("SUM", (e, f), values[e] + values[f] + 1, "revocato", scope),
    ))
    rng.shuffle(measurements)
    rng.shuffle(controls)

    rules = (
        f"Fascicolo: {title}. Ambito corrente: {scope}. "
        f"I sei campi utili sono {', '.join(fields)}. "
        "Ciascun campo è un intero fra 0 e 14 inclusi: non usare conoscenza esterna.\n"
        "MISURE: per ciascun campo utile usa soltanto le righe con stato=validato "
        f"e ambito={scope}; conserva solo la priorità numerica massima. "
        "Se due misure valide alla massima priorità dello stesso campo hanno "
        "valori diversi, usa conflicting_evidence PRIMA di controllare i vincoli. "
        "Due valori massimi uguali sono conferme, non un conflitto. Il campo "
        "estraneo non e utile alla domanda.\n"
        "CONTROLLI: valgono solo le righe con stato=verificato e ambito corrente. "
        "SUM somma esattamente i due campi, DIFF sottrae il secondo dal primo, "
        "TOTAL somma tutti i campi indicati. I controlli sono vincoli esatti "
        "e simultanei, NON nuove misure alternative.\n"
        "Se non ci sono conflitti di misure massime, usa impossible quando "
        "nessuna assegnazione soddisfa i vincoli; solved quando tutte le "
        "assegnazioni possibili danno lo stesso valore di Q; insufficient_data "
        "quando i valori possibili di Q sono almeno due. Non confondere "
        "l'unicità di Q con l'unicità di tutti i singoli campi.\n"
    )
    measure_lines = [
        "M{:02d} | campo={} | valore={} | priorita={} | stato={} | ambito={}".format(
            idx, r["campo"], r["valore"], r["priorita"], r["stato"], r["ambito"])
        for idx, r in enumerate(measurements, 1)
    ]
    control_lines = [
        "C{:02d} | tipo={} | campi={} | valore={} | stato={} | ambito={}".format(
            idx, r["tipo"], r["campi"], r["valore"], r["stato"], r["ambito"])
        for idx, r in enumerate(controls, 1)
    ]
    task = (rules + "\nMISURE (ordine irrilevante):\n"
            + "\n".join(measure_lines) + "\n\nCONTROLLI (ordine irrilevante):\n"
            + "\n".join(control_lines)
            + f"\n\nCalcola Q = {formula}. "
            "Se Q non e univoco, NON indovinare un numero.")
    case = _make(seed, number, title, "hard", task,
                 concrete if mode == "solved" else None,
                 mode, "authority_constraints_and_identifiability")
    return case


def generate(seed: int) -> list[dict[str, Any]]:
    """Ten reproducible evidence dossiers, no answer leaked in public metadata."""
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
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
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


