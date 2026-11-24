"""NOEMA-100 I01-I05: deterministic multi-constraint JSON transformations.

Scoring compares parsed JSON trees, so whitespace and object-key order never
affect grades. Array ordering, field names/types, computed values, filtering,
and shape constraints are checked independently. No external dependencies.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import random
from typing import Any


_FORMAT = (
    "Produci esclusivamente un singolo oggetto JSON valido. Non usare "
    "Markdown, commenti, spiegazioni, null non richiesti o campi ulteriori. "
    "Rispetta i nomi delle chiavi e i tipi, le trasformazioni, i filtri e "
    "l'ordinamento descritti. Tutti i numeri richiesti come interi devono "
    "essere numeri JSON interi, non stringhe. Nei modelli di schema seguenti "
    "str e int sono segnaposto di tipo (stringa e intero), non valori letterali."
)


def _dump(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2)


def _make(
    seed: int,
    number: int,
    title: str,
    difficulty: str,
    instruction: str,
    oracle: dict[str, Any],
    skill: str,
) -> dict[str, Any]:
    return {
        "id": f"I{number:02d}",
        "title": title,
        "category": "instruction_following",
        "difficulty": difficulty,
        "version": "2.0",
        "seed": seed,
        "prompt": f"{instruction}\n\n{_FORMAT}",
        "max_tokens": 1800,
        "timeout": 60,
        "metadata": {
            "skill": skill,
            "response_format": "strict_json",
            "grading": "structural_tree_with_array_order",
        },
        "_oracle": oracle,
    }


def _input_block(data: dict[str, Any]) -> str:
    return "INPUT_JSON_START\n" + _dump(data) + "\nINPUT_JSON_END\n"


def _canonical_sku(sku: str) -> str:
    return sku.replace(" ", "").replace("-", "").upper()


def _solve_i01(data: dict[str, Any]) -> dict[str, Any]:
    grouped: dict[str, dict[str, Any]] = {}
    for row in data["rows"]:
        sku = _canonical_sku(row["sku"])
        group = grouped.setdefault(sku, {
            "sku": sku, "balance": 0, "category": "", "posted_rows": 0, "_seq": -1,
        })
        if row["status"] != "posted":
            continue
        units = int(row["qty"], 10)
        group["balance"] += units if row["direction"] == "in" else -units
        group["posted_rows"] += 1
        if row["seq"] > group["_seq"]:
            group["category"] = row["category"].strip().lower()
            group["_seq"] = row["seq"]
    items = [
        {key: value for key, value in group.items() if key != "_seq"}
        for group in grouped.values() if group["balance"] > 0
    ]
    items.sort(key=lambda group: (-group["balance"], group["sku"]))
    return {
        "items": items,
        "total_balance": sum(group["balance"] for group in items),
        "excluded_count": len(grouped) - len(items),
    }


def _solve_i02(data: dict[str, Any]) -> dict[str, Any]:
    cancelled = {
        entry["target"] for entry in data["cancellations"]
        if entry["state"] == "posted"
    }
    present = {row["id"] for row in data["lines"]}
    cancelled &= present
    groups: dict[str, dict[str, Any]] = {}
    ignored = 0
    for row in data["lines"]:
        if row["state"] != "posted" or row["id"] in cancelled:
            ignored += 1
            continue
        category = row["category"].strip().replace(" ", "").lower()
        group = groups.setdefault(category, {
            "category": category, "net_cents": 0,
            "line_count": 0, "fee_cents": 0,
        })
        base = row["qty"] * row["unit_cents"] - row["rebate_cents"]
        fee = (3 * base + 99) // 100 if (
            row["region"] == "foreign" and row["kind"] == "charge"
        ) else 0
        net = base + fee if row["kind"] == "charge" else -base
        group["net_cents"] += net
        group["line_count"] += 1
        group["fee_cents"] += fee
    result = sorted(groups.values(), key=lambda group: (-group["net_cents"], group["category"]))
    return {
        "groups": result,
        "net_total_cents": sum(group["net_cents"] for group in result),
        "ignored_count": ignored,
        "cancelled_ids": sorted(cancelled),
    }


def _solve_i03(data: dict[str, Any]) -> dict[str, Any]:
    newest: dict[str, dict[str, Any]] = {}
    for row in data["contacts"]:
        if row["id"] not in newest or row["revision"] > newest[row["id"]]["revision"]:
            newest[row["id"]] = row
    contacts: list[dict[str, str]] = []
    dropped: list[str] = []
    for identifier, row in newest.items():
        if not row["consent"] or row["blocked"] or not row["enabled"]:
            dropped.append(identifier)
            continue
        local, domain = row["email"].strip().lower().split("@", 1)
        base_local = local.split("+", 1)[0]
        digits = "".join(character for character in row["phone"] if character.isdigit())
        contacts.append({
            "id": identifier,
            "email_masked": base_local[0] + "****" + base_local[-1] + "@" + domain,
            "phone_masked": "***-***-" + digits[-4:],
            "region": row["region"].strip().upper(),
        })
    contacts.sort(key=lambda row: (row["region"], row["id"]))
    region_counts = Counter(row["region"] for row in contacts)
    return {
        "contacts": contacts,
        "dropped_ids": sorted(dropped),
        "regions": [
            {"region": region, "count": count}
            for region, count in sorted(region_counts.items(), key=lambda item: (-item[1], item[0]))
        ],
    }


def _solve_i04(data: dict[str, Any]) -> dict[str, Any]:
    weekdays = ("lun", "mar", "mer", "gio", "ven", "sab", "dom")
    result: list[tuple[datetime, dict[str, str]]] = []
    days: dict[str, dict[str, Any]] = {}
    cancelled = 0
    for row in data["events"]:
        if row["cancelled"]:
            cancelled += 1
            continue
        start = datetime.strptime(row["utc"], "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc)
        start += timedelta(minutes=row["offset_minutes"])
        end = start + timedelta(minutes=row["duration_minutes"])
        shift = "weekend" if start.weekday() >= 5 else (
            "night" if start.hour >= 22 or start.hour < 6 else "day"
        )
        result.append((start, {
            "id": row["id"],
            "start": start.strftime("%Y-%m-%d %H:%M"),
            "end": end.strftime("%Y-%m-%d %H:%M"),
            "weekday": weekdays[start.weekday()],
            "shift": shift,
        }))
        start_date = start.strftime("%Y-%m-%d")
        days.setdefault(start_date, {"date": start_date, "starts": 0, "minutes": 0})["starts"] += 1
        cursor = start
        while cursor < end:
            midnight = cursor.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
            boundary = min(midnight, end)
            day = cursor.strftime("%Y-%m-%d")
            days.setdefault(day, {"date": day, "starts": 0, "minutes": 0})["minutes"] += (
                int((boundary - cursor).total_seconds()) // 60
            )
            cursor = boundary
    result.sort(key=lambda value: (value[0], value[1]["id"]))
    return {
        "events": [value for _, value in result],
        "days": [days[day] for day in sorted(days)],
        "cancelled_count": cancelled,
    }


def _solve_i05(data: dict[str, Any]) -> dict[str, Any]:
    history: dict[str, list[dict[str, Any]]] = {}
    for row in data["changes"]:
        history.setdefault(row["key"].replace(" ", "").upper(), []).append(row)
    records: list[dict[str, Any]] = []
    hold = 0
    void = 0
    threshold, margin = data["threshold"], data["margin"]
    grades = {"pass": 0, "review": 0, "fail": 0}
    for key, rows in history.items():
        value = 0
        for row in sorted(rows, key=lambda item: item["revision"]):
            value = row["value"] if row["op"] == "set" else value + row["value"]
            final = row
        if final["state"] == "void":
            void += 1
            continue
        if final["state"] == "hold":
            hold += 1
            continue
        score = max(0, min(100, value))
        grade = "review" if final["locked"] else (
            "pass" if score >= threshold else (
                "review" if score >= threshold - margin else "fail"
            )
        )
        grades[grade] += 1
        records.append({"key": key, "revision": final["revision"], "score": score, "grade": grade})
    order = {"pass": 0, "review": 1, "fail": 2}
    records.sort(key=lambda row: (order[row["grade"]], -row["score"], row["key"]))
    return {
        "records": records,
        "active_count": len(records),
        "hold_count": hold,
        "void_count": void,
        "score_total": sum(row["score"] for row in records),
        "grade_counts": grades,
    }


def generate(seed: int) -> list[dict[str, Any]]:
    """Five compositional instruction tasks with published inputs and private, pure oracles."""
    if type(seed) is not int:
        raise TypeError("seed must be an int")
    rng = random.Random(f"NOEMA-100/instruction_following/2.0/{seed}")
    cases: list[dict[str, Any]] = []

    # I01: group mixed-sign stock movements; status overrides action and metadata.
    rows: list[dict[str, Any]] = []
    categories = (" Ricambi ", " CONSUMABILI ", "Servizi ", " logistica ")
    negative_keys = set(rng.sample(range(9), 2))
    positive_keys = set(rng.sample(sorted(set(range(9)) - negative_keys), 2))
    for i in range(9):
        sku = f"K{i + 1:02d}X"
        for j in range(3):
            if i in negative_keys:
                qty = rng.randint(4, 9) if j == 0 else rng.randint(19, 29)
            elif i in positive_keys:
                qty = rng.randint(25, 35) if j == 0 else rng.randint(2, 8)
            else:
                qty = rng.randint(4, 31)
            state = "posted" if j < 2 else (
                rng.choice(("draft", "void")) if i in negative_keys | positive_keys
                else rng.choice(("posted", "posted", "draft", "void"))
            )
            direction = "in" if j == 0 else ("out" if j == 1 else rng.choice(("in", "out")))
            rows.append({
                "seq": i * 10 + j + 1,
                "sku": f" {sku[0].lower()} {sku[1:3]}-{sku[3:].lower()} " if j % 2 else f"{sku[:2].lower()} - {sku[2:]}",
                "category": categories[(i + j) % len(categories)],
                "status": state,
                "direction": direction,
                "qty": f"{qty:03d}",
            })
    rng.shuffle(rows)
    stock_data = {"rows": rows}
    cases.append(_make(
        seed, 1, "Movimenti inventariali con stato e conflitti", "hard",
        "Calcola le giacenze dai movimenti seguenti:\n" + _input_block(stock_data) +
        "Per ogni riga normalizza sku eliminando tutti gli spazi ASCII e i trattini ASCII, "
        "poi usa maiuscole; le righe con status diverso da posted NON hanno alcun "
        "effetto, anche se hanno seq maggiore. Sulle righe posted, qty è un intero "
        "decimale: direction=in aggiunge qty, direction=out sottrae qty. Raggruppa "
        "per sku canonico e somma i movimenti. La category di ciascuno sku deve "
        "essere quella della riga POSTED con seq massimo, dopo trim e minuscolo; "
        "non scegliere la category di una riga draft/void. Ometti dai risultati "
        "gli sku con saldo minore o uguale a zero. Ordina i risultati per balance "
        "decrescente e, in caso di parità, sku crescente. Rispondi con le sole chiavi "
        '{"items":[{"sku":str,"balance":int,"category":str,"posted_rows":int},...],'
        '"total_balance":int,"excluded_count":int}; posted_rows conta le righe posted '
        "per quel codice, total_balance somma soltanto i saldi inclusi, "
        "excluded_count conta i codici canonici esclusi.",
        _solve_i01(stock_data), "status_precedence_signed_grouping_last_posted_metadata",
    ))

    # I02: cancellation precedence, signed credits, foreign fees and grouping.
    ledger: list[dict[str, Any]] = []
    cats = (" AL PHA ", "BETA", " gamma ", "Delta")
    draft_indices = set(rng.sample(range(14), 3))
    for i in range(14):
        units = rng.randint(1, 6)
        unit_cents = rng.randint(120, 580)
        ledger.append({
            "id": f"L{i + 1:02d}",
            "category": cats[i % 4],
            "qty": units,
            "unit_cents": unit_cents,
            "rebate_cents": rng.randint(0, min(110, units * unit_cents - 1)),
            "region": "foreign" if i % 3 == 0 else "domestic",
            "kind": "credit" if i % 4 == 1 else "charge",
            "state": "draft" if i in draft_indices else "posted",
        })
    available_credit = [row["id"] for row in ledger
                        if row["state"] == "posted" and row["kind"] == "credit"]
    available_charge = [row["id"] for row in ledger
                        if row["state"] == "posted" and row["kind"] == "charge"]
    posted_targets = [rng.choice(available_credit), *rng.sample(available_charge, 2)]
    posted_targets.append(rng.choice([
        row["id"] for row in ledger if row["state"] == "draft"
    ]))
    draft_targets = rng.sample([row["id"] for row in ledger
                                if row["id"] not in posted_targets], 2)
    cancellations = [
        {"target": target, "state": status}
        for target, status in (
            *((target, "posted") for target in posted_targets),
            *((target, "draft") for target in draft_targets),
            ("L99", "posted"),
        )
    ]
    rng.shuffle(ledger)
    rng.shuffle(cancellations)
    ledger_data = {"lines": ledger, "cancellations": cancellations}
    cases.append(_make(
        seed, 2, "Registro contabile con storni condizionati", "hard",
        "Elabora due elenchi di record finanziari:\n" + _input_block(ledger_data) +
        "Una cancellazione vale solo se state=posted e target esiste in lines; "
        "in questo caso la riga target non contribuisce, indipendentemente dal "
        "proprio state. Le cancellazioni draft e i target inesistenti non hanno "
        "effetto. Tra le righe non cancellate, usa solo state=posted. "
        "Normalizza category eliminando spazi ASCII iniziali, interni e finali "
        "e convertendo in minuscolo. Per riga calcola base in centesimi "
        "=qty*unit_cents-rebate_cents. kind=credit vale -base e non genera fee. "
        "kind=charge vale +base; se region=foreign aggiungi fee=arrotondamento "
        "PER ECCESSO di base*3/100 (intero), altrimenti fee=0. La fee va "
        "sommata al net della riga. Raggruppa per categoria, con net_cents somma "
        "dei net, line_count numero delle righe conteggiate e fee_cents somma "
        "delle fee. Ordina i gruppi per net_cents decrescente e category crescente. "
        "Schema esatto: "
        '{"groups":[{"category":str,"net_cents":int,"line_count":int,"fee_cents":int},...],'
        '"net_total_cents":int,"ignored_count":int,"cancelled_ids":[str,...]}; '
        "ignored_count include le righe draft e quelle cancellate, una sola "
        "volta per riga; cancelled_ids elenca in ordine crescente soltanto target "
        "esistenti con cancellazioni posted, anche se target è draft (una riga "
        "draft cancellata non va contata due volte in ignored_count).",
        _solve_i02(ledger_data), "approved_cancellation_signed_cents_ceiling_fee",
    ))

    # I03: revisions and explicit opt-in/block precedence before redaction.
    people = ("Marta", "Paolo", "Giulia", "Nadia", "Lorenzo", "Silvia", "Dario", "Elena")
    places = (" nord ", "SUD ", " est ", " OVEST ")
    roles = ["keep"] * 5 + ["blocked", "no_consent", "disabled"]
    rng.shuffle(roles)
    contacts: list[dict[str, Any]] = []
    for i, name in enumerate(people):
        identifier = f"C{i + 11:02d}"
        base_phone = "3" + "".join(str(rng.randrange(10)) for _ in range(9))
        for rev in (1, 2):
            local = f"{name.lower()}.{rng.choice('abc')}{i}"
            mail = f" {local}{'+NEWS' if rev == 2 else '+OLD'}@Example.{('TEST', 'ORG')[i % 2]} "
            contacts.append({
                "id": identifier, "revision": rev,
                "email": mail, "phone": f"+39 {base_phone[:3]}-{base_phone[3:6]} {base_phone[6:]}",
                "region": places[(i + rev) % 4],
                "consent": (roles[i] != "no_consent") if rev == 2 else rng.choice((True, False)),
                "blocked": (roles[i] == "blocked") if rev == 2 else rng.choice((True, False)),
                "enabled": (roles[i] != "disabled") if rev == 2 else rng.choice((True, False)),
            })
    rng.shuffle(contacts)
    contact_data = {"contacts": contacts}
    cases.append(_make(
        seed, 3, "Privacy per revisione e consenso efficace", "hard",
        "Redigi un estratto sicuro dai contatti seguenti:\n" + _input_block(contact_data) +
        "Per ogni id considera SOLO la riga di revision numerica massima. "
        "Se in questa riga consent=false O blocked=true O enabled=false, "
        "escludi completamente il contatto, anche se una revisione precedente "
        "aveva consenso. Per i contatti ammessi, email: elimina spazi iniziali "
        "e finali, converti in minuscolo e, dalla parte locale prima di @, "
        "rimuovi il segno + e tutto il suffisso successivo prima di mascherare; "
        "email_masked è il primo carattere locale + quattro asterischi + "
        "ultimo carattere locale + @ + dominio integrale minuscolo. Per phone "
        "ignora caratteri non numerici e prefisso paese, conserva le ultime "
        "quattro cifre e anteponi esattamente ***-***-. Per region fai trim "
        "e maiuscolo. Ordina contacts per region crescente, poi id crescente; "
        "dropped_ids è l'elenco alfabetico degli id esclusi; regions è un "
        "riepilogo dei contatti AMMESSI, ordinato per count decrescente e "
        "region crescente in parità. Schema esatto: "
        '{"contacts":[{"id":str,"email_masked":str,"phone_masked":str,"region":str},...],'
        '"dropped_ids":[str,...],"regions":[{"region":str,"count":int},...]}.',
        _solve_i03(contact_data), "latest_consent_precedence_alias_redaction_region_histogram",
    ))

    # I04: local intervals, day-spanning durations, weekday-vs-night precedence.
    base = datetime(2026, 11, 27, 21, 30, tzinfo=timezone.utc)
    offsets = (-300, -60, 0, 60, 120, 330, 540)
    cancelled_indices = set(rng.sample([i for i in range(12) if i not in (0, 4, 8)], 2))
    events: list[dict[str, Any]] = []
    for i in range(12):
        fixed_crossing = i in (0, 4, 8)
        utc = base + timedelta(minutes=(
            -60 + 1440 * (i // 4) if fixed_crossing else rng.randint(-390, 970)
        ))
        events.append({
            "id": f"E{i + 1:02d}",
            "utc": utc.strftime("%Y-%m-%dT%H:%MZ"),
            "offset_minutes": 120 if fixed_crossing else offsets[i % len(offsets)],
            "duration_minutes": rng.randint(140, 270) if fixed_crossing else rng.randint(40, 240),
            "cancelled": i in cancelled_indices,
        })
    rng.shuffle(events)
    event_data = {"events": events}
    cases.append(_make(
        seed, 4, "Turni locali con minuti ripartiti tra giorni", "hard",
        "Calcola orari e riepiloghi degli eventi:\n" + _input_block(event_data) +
        "Gli eventi cancelled=true sono esclusi da events e days ma contano "
        "in cancelled_count. Per gli altri: start=utc+offset_minutes (offset "
        "fisso in minuti, senza conversioni DST); end=start+duration_minutes. "
        'Formatta start ed end "YYYY-MM-DD HH:MM" e weekday in '
        '["lun","mar","mer","gio","ven","sab","dom"] per il giorno di start. '
        "Assegna shift=weekend se start cade sabato o domenica; ALTRIMENTI "
        "shift=night se l'ora di start è dalle 22:00 alle 23:59 oppure "
        "dalle 00:00 alle 05:59; ALTRIMENTI shift=day. La regola weekend "
        "precede night. Ordina events per start locale e id in parità. "
        "Per days usa tutte le date locali toccate dagli intervalli "
        "[start,end), anche le date senza nuovi inizi; starts conta gli "
        "eventi il cui start cade nella data, minutes somma per ogni evento "
        "SOLTANTO i minuti dell'intervallo ricadenti in quella data (un "
        "evento a cavallo di mezzanotte viene ripartito). Ordina days per "
        "date crescente. Schema esatto: "
        '{"events":[{"id":str,"start":str,"end":str,"weekday":str,"shift":str},...],'
        '"days":[{"date":str,"starts":int,"minutes":int},...],"cancelled_count":int}.',
        _solve_i04(event_data), "timezone_interval_partition_weekend_night_precedence",
    ))

    # I05: ordered stateful operations with independent terminal state and lock.
    threshold = rng.randint(64, 75)
    margin = rng.randint(4, 8)
    changes: list[dict[str, Any]] = []
    roles = [
        "pass_high", "fail_low", "near_review", "locked_review",
        "void", "hold", rng.choice(("pass_mid", "review_mid", "fail_mid")),
        rng.choice(("pass_mid", "review_mid", "fail_mid")),
    ]
    rng.shuffle(roles)
    target_scores = {
        "pass_high": threshold + 13, "pass_mid": threshold + 6,
        "fail_low": threshold - margin - 12, "fail_mid": threshold - margin - 5,
        "near_review": threshold - 2, "review_mid": threshold - margin + 1,
        "locked_review": threshold + 18,
        "void": threshold + 4, "hold": threshold - 17,
    }
    for i in range(8):
        current = 0
        key = f"R{i + 1:02d}"
        for revision in range(1, 5):
            op = "set" if revision == 1 or (revision == 3 and i % 2 == 0) else "delta"
            value = rng.randint(18, 85) if op == "set" else rng.randint(-19, 21)
            if revision == 4:
                value = target_scores[roles[i]] - current
            current = value if op == "set" else current + value
            changes.append({
                "key": f" {key[0].lower()} {key[1:]} " if revision % 2 else key.lower(),
                "revision": revision, "op": op, "value": value,
                "state": (
                    roles[i] if roles[i] in ("void", "hold") else "live"
                ) if revision == 4 else rng.choice(("live", "hold", "void")),
                "locked": roles[i] == "locked_review" if revision == 4 else rng.choice((True, False)),
            })
    rng.shuffle(changes)
    revision_data = {"changes": changes, "threshold": threshold, "margin": margin}
    cases.append(_make(
        seed, 5, "Revisioni operative, stati e soglie gerarchiche", "hard",
        "Interpreta un registro di operazioni per codice:\n" + _input_block(revision_data) +
        "Normalizza key eliminando tutti gli spazi ASCII e convertendo "
        "in maiuscolo. Raggruppa per key e applica TUTTE le revisioni in "
        "ordine numerico crescente: op=set sostituisce il valore cumulativo, "
        "op=delta aggiunge value (che può essere negativo). Il valore iniziale "
        "è 0. SOLO DOPO l'ultima operazione, tronca il punteggio finale "
        "nell'intervallo intero [0,100]. state e locked delle revisioni "
        "precedenti NON influenzano il risultato: usa solo quelli della "
        "revisione massima. Se state=void incrementa void_count ed escludi "
        "la chiave; se state=hold incrementa hold_count ed escludila. "
        "Per state=live: se locked=true grade=review SEMPRE, altrimenti "
        f"grade=pass se score>={threshold}, grade=review se "
        f"{threshold - margin}<=score<{threshold}, grade=fail altrimenti. "
        "Ordina records per grade (pass, review, fail), poi score "
        "decrescente e key crescente. grade_counts conta i soli records "
        "live per pass/review/fail, score_total somma i loro punteggi. "
        "Schema esatto: "
        '{"records":[{"key":str,"revision":int,"score":int,"grade":str},...],'
        '"active_count":int,"hold_count":int,"void_count":int,'
        '"score_total":int,"grade_counts":{"pass":int,"review":int,"fail":int}}.',
        _solve_i05(revision_data), "revision_cumulative_state_lock_threshold_precedence",
    ))

    return cases


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> Any:
    raise ValueError(f"non-JSON numeric constant: {value}")


def _mass(value: Any) -> int:
    """Count the structural decisions in an expected subtree."""
    if isinstance(value, dict):
        return 1 + sum(_mass(v) for v in value.values())
    if isinstance(value, list):
        return 1 + sum(_mass(v) for v in value)
    return 1


def _compare(expected: Any, actual: Any) -> tuple[float, int]:
    """Return earned and possible structural credits, with shape penalties."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return 0.0, _mass(expected)
        expected_keys, actual_keys = set(expected), set(actual)
        union = expected_keys | actual_keys
        earned = len(expected_keys & actual_keys) / len(union) if union else 1.0
        total = 1
        for key, value in expected.items():
            if key not in actual:
                total += _mass(value)
                continue
            credit, possible = _compare(value, actual[key])
            earned += credit
            total += possible
        return earned, total
    if isinstance(expected, list):
        if not isinstance(actual, list):
            return 0.0, _mass(expected)
        earned = min(len(expected), len(actual)) / max(len(expected), len(actual), 1)
        total = 1
        for index, value in enumerate(expected):
            if index >= len(actual):
                total += _mass(value)
                continue
            credit, possible = _compare(value, actual[index])
            earned += credit
            total += possible
        return earned, total
    if expected is None:
        return (1.0 if actual is None else 0.0), 1
    if type(actual) is not type(expected):
        return 0.0, 1
    return (1.0 if actual == expected else 0.0), 1


def grade(case: dict[str, Any], response: str) -> dict[str, Any]:
    """Score JSON syntax and every structural/value constraint independently."""
    expected = case.get("_oracle")
    if not isinstance(expected, dict):
        return {
            "score": 0.0,
            "status": "benchmark_error",
            "details": "Missing private instruction oracle",
        }
    if not isinstance(response, str):
        return {"score": 0.0, "status": "invalid", "details": "Response is not text"}
    try:
        actual = json.loads(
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
    if not isinstance(actual, dict):
        return {
            "score": 0.0,
            "status": "invalid",
            "details": "JSON root must be an object",
        }
    earned, possible = _compare(expected, actual)
    return {
        "score": round(earned / possible, 8),
        "status": "graded",
        "details": f"structural_credit={earned:.5f}/{possible}; evaluated=typed_json_tree",
    }


def reference(case: dict[str, Any]) -> str:
    """Produce the exact JSON structure; property order is not graded."""
    return json.dumps(
        case["_oracle"],
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
