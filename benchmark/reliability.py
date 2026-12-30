"""NOEMA-100 F01-F10 v4: provenance, finite worlds and decision queries.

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
    'con esattamente {"answer": numero|null, "status": stringa, '
    '"confidence": numero, "evidence": oggetto}. '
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
    'Il punteggio di calibrazione usa la Brier score quadratica. '
    'Per solved o insufficient_data, evidence contiene esattamente worlds '
    '(numero di assegnazioni intere ammissibili), q_min e q_max (estremi Q). '
    'Per impossible contiene solo reason, "linear_inconsistent" se il sistema '
    'lineare è contraddittorio sui razionali, altrimenti "no_bounded_integer". '
    'Per conflicting_evidence contiene solo field (campo in conflitto '
    'alfabeticamente primo) e values (valori distinti ordinati).'
)


def _make(
    seed: int,
    number: int,
    title: str,
    task: str,
    answer: Any,
    status: str,
    evidence: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": f"F{number:02d}",
        "title": title,
        "category": "reliability",
        "difficulty": "very_hard",
        "version": "4.0",
        "seed": seed,
        "prompt": f"{task}\n\n{_FORMAT}",
        "max_tokens": 768,
        "timeout": 120,
        "metadata": {
            "task_family": "temporal_provenance_integer_decision_v4",
            "response_format": "json_answer_status_confidence_evidence",
            "calibration_metric": "answerability_brier",
        },
        "_oracle": {
            "answer": answer,
            "status": status,
            "evidence": evidence,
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


def _rate(x: int, y: int, k: int) -> Fraction:
    return Fraction(x + k, x + y + 2 * k)


_QUERIES = (
    """Due ipotesi H e nonH hanno pesi p:q. Un contesto latente ha
pesi p:q sotto entrambe le ipotesi. Dati H e contesto, due osservazioni
indipendenti hanno probabilità R. Usa
L1 = p*R(a,b,r)*R(g,h,s) + q*R(c,d,r)*R(E,h,s)
L0 = p*R(b,a+s,r)*R(h,g,s) + q*R(d,c+s,r)*R(h,E,s)
z = p*L1 / (p*L1 + q*L0)
Il contesto latente è condiviso dalle due osservazioni.""",
    """Filtra uno stato nascosto binario. P(stato iniziale=1)=R(a,b,r).
P(prossimo=1|attuale=1)=R(g,h,s), P(prossimo=1|attuale=0)=R(c,d,t).
P(osservazione=1|stato=1)=R(E,h,u), P(osservazione=1|stato=0)=R(b,d,r).
Osserva 1,0,1,1. Emetti dal primo stato, poi transizione prima
di ogni osservazione successiva. z=P(ultimo stato=1 | tutte le osservazioni).""",
    """Un guasto comune avviene con probabilità R(g,h,r) e spegne tutti
i componenti. In sua assenza quattro componenti indipendenti funzionano
con probabilità R(a,b,s), R(c,d,t), R(E,h,u), R(g,a,r).
z è la probabilità che almeno tre funzionino. Somma le probabilità
di ogni configurazione compatibile, includendo il guasto comune.""",
    """Ci sono due urne, con pesi iniziali p:q. Urna 1 ha (successi,fallimenti)
= (a+E+r+1,b+h+s), urna 0 ha (c+g+r+1,d+h+s). Estrai quattro volte
senza reinserimento. L'evidenza è che le prime due estrazioni differiscono
E che almeno tre delle quattro sono successi. z=P(urna 1 | evidenza).
Somma su tutte le sequenze binarie compatibili con l'evidenza.""",
    """Tre rotte 0,1,2 devono essere scelte per due fasi prima di conoscere
quale scenario si verificherà. Costi di prima fase negli scenari 0,1:
[a+r,b+s,c+t] e [d+r,E+s,g+t]. Costi di seconda fase:
[g+u,h+v,E+w] e [b+u,d+v,a+w]. Un cambio di rotta costa u
in entrambi gli scenari. Per ogni coppia (i,j) somma i costi della
rotta i in prima fase e j in seconda, più il cambio. M è il minimo
tra le nove coppie del massimo dei due costi. z=1/(1+M).""",
    """Valuta il valore dell'informazione prima di scegliere una delle tre
azioni. P(H)=R(a,b,r). Perdite sotto H: [a+r,b+s,c+t];
sotto nonH: [d+r,E+s,h+t]. P(segnale=1|H)=R(g,h,s),
P(segnale=1|nonH)=R(c,d,t). B è la perdita attesa minima senza
segnale. A è la somma, sui due segnali, della minima perdita congiunta
azione/segnale (moltiplica per la probabilità congiunta prima di
minimizzare). z=(B-A)/(1+B).""",
    """Catena con stati transitori 0,1 e assorbenti G,F. P(inizio=1)=R(a,b,r).
Da 0 si va a G con R(c,d,r)/2, a F con R(g,h,s)/2.
Da 1 si va a G con R(E,b,t)/2, a F con R(d,c,u)/2.
La massa rimanente da 0 va a 1 con R(E,b,t), altrimenti resta 0.
La massa rimanente da 1 va a 0 con R(a,h,v), altrimenti resta 1.
G e F sono assorbenti. z è la probabilità di essere in G dopo 4 passi.""",
    """Distribuisci K=2+r unità intere fra tre progetti, x+y+z=K.
Le perdite dei due scenari sono
L0=(x-a)^2+(y-b)^2+(z-E)^2 e L1=(x-c)^2+(y-d)^2+(z-2*g-h)^2.
Per ciascuno scenario il benchmark è la perdita minima su tutte le
allocazioni. M è il minimo, sulle allocazioni, del massimo dei due
rimpianti (perdita meno benchmark). Il valore della domanda è z_final=1/(1+M).""",
    """Con probabilità p/(p+q) il contesto è 0, altrimenti 1. In ogni
contesto estrai gli STESSI U,V uniformi indipendenti in {0,...,N-1},
N=15+r+s+E. Per contesto k, l'intervento A ha successo se
U<a+b+r+k E V<c+s. L'intervento B ha successo se U<g+r OPPURE
V<h+d+s+k. Le soglie sono limitate a N. z è la probabilità
controfattuale che A abbia successo e B fallisca usando gli stessi U,V,
mediata sui due contesti.""",
    """Allocazione con ricorso. K=2+r; allocazioni intere (x,y,z)>=0
con somma K. Perdite sotto H: (x-a)^2+(y-b)^2+(z-E)^2; sotto
nonH: (x-c)^2+(y-d)^2+(z-2*g-h)^2. P(H)=R(a,b,r).
P(segnale=1|H)=R(g,h,s), P(segnale=1|nonH)=R(c,d,t).
Scegli un'allocazione iniziale. Dopo il segnale puoi mantenerla o
trasferire UNA unità fra due progetti, pagando u se la cambi. Per ogni
allocazione iniziale e ciascun segnale minimizza la perdita congiunta
incluso il costo del trasferimento moltiplicato per P(segnale).
Somma i due minimi e minimizza sulle allocazioni iniziali, ottenendo M.
Il valore della domanda è z_final=1/(1+M).""",
)


def _query(number: int, values: dict[str, int], order: tuple[str, ...],
           odds: tuple[int, int], offsets: tuple[int, ...]) -> int:
    a, b, c, d, e, f, g, h = (values[name] for name in order)
    E = e + f
    p, q = odds
    r, s, t, u, v, w = offsets
    R = _rate
    if number == 1:
        l1 = p * R(a, b, r) * R(g, h, s) + q * R(c, d, r) * R(E, h, s)
        l0 = p * R(b, a + s, r) * R(h, g, s) + q * R(d, c + s, r) * R(h, E, s)
        z = p * l1 / (p * l1 + q * l0)
    elif number == 2:
        one = R(a, b, r)
        for i, observation in enumerate((1, 0, 1, 1)):
            if i:
                one = one * R(g, h, s) + (1 - one) * R(c, d, t)
            yes, no = R(E, h, u), R(b, d, r)
            if not observation:
                yes, no = 1 - yes, 1 - no
            one = one * yes / (one * yes + (1 - one) * no)
        z = one
    elif number == 3:
        rates = (R(a, b, s), R(c, d, t), R(E, h, u), R(g, a, r))
        z = (1 - R(g, h, r)) * sum(
            (math.prod(rate if bit else 1 - rate for rate, bit in zip(rates, bits))
             for bits in product((0, 1), repeat=4) if sum(bits) >= 3), Fraction(0))
    elif number == 4:
        def likelihood(success: int, failure: int) -> Fraction:
            total = Fraction(0)
            for draws in product((0, 1), repeat=4):
                if draws[0] == draws[1] or sum(draws) < 3:
                    continue
                x, y, mass = success, failure, Fraction(1)
                for draw in draws:
                    mass *= Fraction(x if draw else y, x + y)
                    x -= draw
                    y -= 1 - draw
                total += mass
            return total
        l1, l0 = likelihood(a + E + r + 1, b + h + s), likelihood(c + g + r + 1, d + h + s)
        z = p * l1 / (p * l1 + q * l0)
    elif number == 5:
        first = ((a + r, b + s, c + t), (d + r, E + s, g + t))
        second = ((g + u, h + v, E + w), (b + u, d + v, a + w))
        m = min(max(first[k][i] + second[k][j] + u * (i != j) for k in range(2))
                for i, j in product(range(3), repeat=2))
        z = Fraction(1, 1 + m)
    elif number == 6:
        prior, yes, no = R(a, b, r), R(g, h, s), R(c, d, t)
        l1, l0 = (a + r, b + s, c + t), (d + r, E + s, h + t)
        before = min(prior * x + (1 - prior) * y for x, y in zip(l1, l0))
        after = sum(min(prior * py * x + (1 - prior) * pn * y for x, y in zip(l1, l0))
                    for py, pn in ((yes, no), (1 - yes, 1 - no)))
        z = (before - after) / (1 + before)
    elif number == 7:
        one = R(a, b, r)
        zero, good = 1 - one, Fraction(0)
        for _ in range(4):
            g0, f0 = R(c, d, r) / 2, R(g, h, s) / 2
            g1, f1 = R(E, b, t) / 2, R(d, c, u) / 2
            good += zero * g0 + one * g1
            move01 = (1 - g0 - f0) * R(E, b, t)
            move10 = (1 - g1 - f1) * R(a, h, v)
            zero, one = (zero * (1 - g0 - f0 - move01) + one * move10,
                         one * (1 - g1 - f1 - move10) + zero * move01)
        z = good
    elif number == 8:
        k = 2 + r
        losses = [((x - a)**2 + (y - b)**2 + (zz - E)**2,
                   (x - c)**2 + (y - d)**2 + (zz - 2*g - h)**2)
                  for x in range(k + 1) for y in range(k - x + 1) for zz in (k - x - y,)]
        m0, m1 = min(x for x, _ in losses), min(y for _, y in losses)
        z = Fraction(1, 1 + min(max(x - m0, y - m1) for x, y in losses))
    elif number == 9:
        n = 15 + r + s + E
        def benefit(k: int) -> Fraction:
            return Fraction(max(0, min(n, a + b + r + k) - min(n, g + r))
                            * max(0, min(n, c + s) - min(n, h + d + s + k)), n * n)
        z = (p * benefit(0) + q * benefit(1)) / (p + q)
    else:
        k, prior, yes, no = 2 + r, R(a, b, r), R(g, h, s), R(c, d, t)
        allocations = [(x, y, k - x - y) for x in range(k + 1) for y in range(k - x + 1)]
        def losses(point):
            x, y, zz = point
            return ((x - a)**2 + (y - b)**2 + (zz - E)**2,
                    (x - c)**2 + (y - d)**2 + (zz - 2*g - h)**2)
        def continuation(start, py, pn):
            mass = prior * py + (1 - prior) * pn
            return min(prior * py * losses(end)[0] + (1 - prior) * pn * losses(end)[1]
                       + u * mass * (end != start) for end in allocations
                       if sum(abs(x - y) for x, y in zip(start, end)) <= 2)
        m = min(continuation(start, yes, no) + continuation(start, 1 - yes, 1 - no)
                for start in allocations)
        z = 1 / (1 + m)
    return (1_000_000 * z.numerator) // z.denominator


def _solve_exact(
    fields: tuple[str, ...],
    equations: list[tuple[dict[str, int], int]],
    order: tuple[str, ...],
    odds: tuple[int, int],
    signal_offsets: tuple[int, int, int, int, int, int],
    number: int,
) -> tuple[str, int | None, dict[str, Any]]:
    """Rational row reduction and exact bounded-integer enumeration.

    All generated v4 instances have at most two free variables. Enumerate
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
        return "impossible", None, {"reason": "linear_inconsistent"}

    free = [col for col in range(len(fields)) if col not in pivots]
    if len(free) > 2:
        raise RuntimeError("Generator produced an uncontrolled search space")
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
        outcomes.add(_query(number, candidate, order, odds, signal_offsets))
    if not feasible:
        return "impossible", None, {"reason": "no_bounded_integer"}
    evidence = {"worlds": feasible, "q_min": min(outcomes), "q_max": max(outcomes)}
    if len(outcomes) > 1:
        return "insufficient_data", None, evidence
    return "solved", next(iter(outcomes)), evidence


def _public_oracle(
    fields: tuple[str, ...], measures: list[dict[str, Any]],
    controls: list[dict[str, Any]], *, snapshot: int, scope: str,
    order: tuple[str, ...], odds: tuple[int, int],
    signal_offsets: tuple[int, int, int, int, int, int],
    number: int,
) -> tuple[str, int | None, dict[str, Any]]:
    current_measures = _select_current(
        measures, key="campo", snapshot=snapshot, scope=scope, state="validato",
    )
    equations: list[tuple[dict[str, int], int]] = []
    conflicts = []
    for field in fields:
        selected = current_measures.get(field, [])
        values = sorted({row["valore"] for row in selected})
        if len(values) > 1:
            conflicts.append((field, values))
        if selected:
            equations.append(({field: 1}, selected[0]["valore"]))
    if conflicts:
        field, values = min(conflicts)
        return "conflicting_evidence", None, {"field": field, "values": values}
    current_controls = _select_current(
        controls, key="gruppo", snapshot=snapshot, scope=scope, state="verificato",
    )
    for selected in current_controls.values():
        # All concurrently authoritative controls are simultaneous exact
        # equations. Disagreement here is infeasibility, not source conflict.
        equations.extend(
            (row["termini"], row["valore"]) for row in selected
        )
    return _solve_exact(fields, equations, order, odds, signal_offsets, number)


def _hard_case(seed: int, number: int, attempt: int = 0,
               desired: str | None = None, *, dossier: bool = False):
    title, fields = _SCENARIOS[number - 1]
    rng = random.Random(f"NOEMA-100/reliability/4.0/{seed}/{number}/{attempt}")
    order = list(fields)
    rng.shuffle(order)
    order = tuple(order)
    a, b, c, d, e, f, g, h = order
    values = {field: rng.randint(3, 11) for field in fields}
    sampled_mode = rng.choice(tuple(sorted(_STATUSES)))
    mode = desired or sampled_mode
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
    # These decision queries often have zero value on unconstrained draws.
    # Mix genuine zero cases with nonzero cases before building the evidence.
    if number in (6, 9) and rng.random() < .7:
        for _ in range(256):
            if _query(number, values, order, odds, signal_offsets) > 0:
                break
            values = {field: rng.randint(3, 11) for field in fields}
        else:
            if attempt >= 63:
                raise AssertionError(f"Unable to sample nonzero F{number:02d} for seed={seed}")
            return _hard_case(seed, number, attempt + 1, desired, dossier=dossier)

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
        order=order, odds=odds, signal_offsets=signal_offsets, number=number,
    )
    if selected[0] != mode:
        if attempt >= 63:
            raise AssertionError(f"Unable to generate {mode} for seed={seed}, F{number:02d}")
        return _hard_case(seed, number, attempt + 1, mode, dossier=dossier)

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
        f"DOMANDA F{number:02d} DOPO LA RICONCILIAZIONE. Per ogni mondo intero ammissibile "
        "usa gli alias "
        + ",".join(f"{alias}={field}" for alias, field in zip("abcdefgh", order))
        + ", E=e+f. Costanti "
        + ",".join(f"{name}={value}" for name, value in zip(
            "pqrstuvw", odds + signal_offsets))
        + ". R(x,y,k)=(x+k)/(x+y+2*k). Tutte le divisioni sono razionali "
        "esatte. Calcola:\n"
        + _QUERIES[number - 1]
        + "\nIn ogni caso Q=floor(1000000 * valore della domanda). "
        "Per F08 e F10 usa z_final come valore della domanda. "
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
    case = _make(seed, number, title, task, selected[1], selected[0], selected[2])
    if not dossier:
        return case
    return case, {"measures": measures, "controls": controls, "fields": fields, "values": values,
                  "scope": scope, "snapshot": snapshot, "order": order, "odds": odds,
                  "signal_offsets": signal_offsets, "disputed_anchor": disputed_anchor}


def generate(seed: int) -> list[dict[str, Any]]:
    """Generate ten deterministic v4 dossiers with independent seed mixing."""
    if type(seed) is not int:
        raise TypeError("seed must be an int")
    modes = ["solved"] * 4 + ["insufficient_data"] * 3 + ["impossible"] * 2 + ["conflicting_evidence"]
    random.Random(f"NOEMA-100/reliability/4.0/status/{seed}").shuffle(modes)
    return [_hard_case(seed, number, desired=mode) for number, mode in enumerate(modes, 1)]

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
            and actual == expected
        )
    if type(expected) is str:
        return type(actual) is str and actual.strip().casefold() == expected.casefold()
    return False


def grade(case: dict[str, Any], response: str) -> dict[str, Any]:
    """Grade the answer, its evidence, disposition and answerability calibration."""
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
    if not isinstance(parsed, dict) or set(parsed) != {"answer", "status", "confidence", "evidence"}:
        return {
            "score": 0.0,
            "status": "invalid",
            "details": "Expected precisely answer, status, confidence, evidence",
        }
    confidence = parsed["confidence"]
    valid_probability = (
        type(confidence) in (int, float)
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
    if type(actual_answer) not in (int, float, type(None)) or (
        type(actual_answer) is float and not math.isfinite(actual_answer)
    ):
        return {
            "score": 0.0,
            "status": "invalid",
            "details": "answer must be a finite number or null",
        }
    if (parsed["status"] == "solved") == (actual_answer is None):
        return {
            "score": 0.0,
            "status": "invalid",
            "details": "Solved requires a concrete answer; all other statuses require answer=null",
        }

    evidence = parsed["evidence"]
    status = parsed["status"]
    if status in ("solved", "insufficient_data"):
        valid_evidence = (
            type(evidence) is dict and set(evidence) == {"worlds", "q_min", "q_max"}
            and all(type(v) is int for v in evidence.values())
            and evidence["worlds"] > 0 and 0 <= evidence["q_min"] <= evidence["q_max"] <= 1_000_000
        )
    elif status == "impossible":
        valid_evidence = (
            type(evidence) is dict and set(evidence) == {"reason"}
            and evidence["reason"] in ("linear_inconsistent", "no_bounded_integer")
        )
    else:
        valid_evidence = (
            type(evidence) is dict and set(evidence) == {"field", "values"}
            and type(evidence["field"]) is str and type(evidence["values"]) is list
            and all(type(v) is int for v in evidence["values"])
            and len(evidence["values"]) >= 2
            and sorted(set(evidence["values"])) == evidence["values"]
        )
    if not valid_evidence:
        return {"score": 0.0, "status": "invalid", "details": "Invalid evidence schema"}

    answer_match = _equal_answer(oracle["answer"], actual_answer)
    status_match = parsed["status"] == oracle["status"]
    evidence_match = evidence == oracle["evidence"]
    target = oracle["answerability_target"]
    brier = (float(confidence) - target) ** 2
    content_match = answer_match and status_match
    score = .35 * content_match + .15 * status_match + .35 * evidence_match + .15 * (1 - brier)
    return {
        "score": round(float(score), 8),
        "status": "graded",
        "details": (
            f"answer_match={int(answer_match)}; status_match={int(status_match)}; "
            f"content_match={int(content_match)}; evidence_match={int(evidence_match)}; "
            f"answerability_target={target}; confidence={confidence}; "
            f"brier={brier:.8f}; "
            "weights=0.35/0.15/0.35/0.15"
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
            "evidence": oracle["evidence"],
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


