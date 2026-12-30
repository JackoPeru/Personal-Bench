"""Reevaluate identifiability after applying counter-signed evidence appeals."""

from copy import deepcopy
import json
import random

from benchmark import reliability as domain

_APPEAL_RULES = """Valuta due pannelli: original usa il fascicolo sopra. appeal
usa lo stesso fascicolo all'identico T dopo aver deliberato le istanze nel JSON
in fondo. Per ciascuna coppia (type,key), considera solo istanze state=posted,
filed<=T e confermate da almeno due uffici distinti fra nord, sud, est. I
nominativi ripetuti contano una volta. Scegli la maggiore revision per quella
coppia; una coppia priva di istanze ammissibili resta invariata. Un'istanza
withdraw ritira tutte le righe con quella chiave: campo per measure, gruppo
per control. Un'istanza replace sostituisce tutte le righe con quella chiave
con la singola row fornita, che poi deve superare il normale filtro temporale.
Le due decisioni usano entrambe la domanda F, con le stesse costanti. Un
conflitto in un pannello non impedisce di risolvere l'altro. Applica le
regole di status, answer, confidence ed evidence a ciascun pannello.
Restituisci un solo oggetto JSON con chiavi original e appeal, ciascuna con
l'oggetto answer/status/confidence/evidence appena descritto. Non usare
evidenze di un pannello nell'altro."""


def _apply(measures, controls, appeals, snapshot):
    effective = {}
    offices = {"nord", "sud", "est"}
    for record in appeals:
        key = record["type"], record["key"]
        if record["state"] != "posted" or record["filed"] > snapshot or len(offices.intersection(record["signers"])) < 2:
            continue
        if key not in effective or record["revision"] > effective[key]["revision"]:
            effective[key] = record

    def revise(kind, rows, key_name):
        latest = {key[1]: record for key, record in effective.items() if key[0] == kind}
        output = [row for row in rows if row[key_name] not in latest]
        return output + [record["row"] for record in latest.values() if record["action"] == "replace"]

    return revise("measure", measures, "campo"), revise("control", controls, "gruppo")


def _make_appeals(case, dossier, rng):
    measures, controls = dossier["measures"], dossier["controls"]
    snapshot, scope = dossier["snapshot"], dossier["scope"]
    current_measures = domain._select_current(measures, key="campo", snapshot=snapshot,
                                              scope=scope, state="validato")
    current_controls = domain._select_current(controls, key="gruppo", snapshot=snapshot,
                                              scope=scope, state="verificato")
    field = dossier["disputed_anchor"]
    # Preserve the shared case structure while forcing genuine shifts in the
    # surviving evidence: recover a disputed anchor, add a competing measurement
    # with a wrong value, or remove a binding equation.
    group = rng.choice(sorted(current_controls))
    records = []
    for kind, key, value in (("measure", field, current_measures[field][0]),
                             ("control", group, current_controls[group][0])):
        row = deepcopy(value)
        row["valore"] = dossier["values"][field] if kind == "measure" else value["valore"]
        common = {"type": kind, "key": key, "state": "posted", "filed": snapshot - 1}
        mode = rng.randrange(3)
        if mode == 1 and case["_oracle"]["status"] != "conflicting_evidence":
            row["valore"] += 1
        action = "withdraw" if kind == "control" and mode == 2 else "replace"
        records.extend([
            {**common, "revision": 8, "action": action, "row": row, "signers": ["nord", "est"]},
            {**common, "revision": 3, "action": "withdraw", "signers": ["est", "sud"]},
            {**common, "revision": 11, "action": "withdraw", "signers": ["sud", "sud", "ovest"]},
            {**common, "revision": 12, "filed": snapshot + 1, "action": "withdraw", "signers": ["nord", "sud"]},
            {**common, "revision": 13, "state": "draft", "action": "withdraw", "signers": ["nord", "est"]},
        ])
    rng.shuffle(records)
    return records


def generate(seed):
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    result = []
    mixed_seed = random.Random(f"NOEMA/v5/reliability/base/{seed}").getrandbits(63)
    modes = ["solved"] * 4 + ["insufficient_data"] * 3 + ["impossible"] * 2 + ["conflicting_evidence"]
    random.Random(f"NOEMA/v5/reliability/status/{seed}").shuffle(modes)
    for number, mode in enumerate(modes, 1):
        case, dossier = domain._hard_case(mixed_seed, number, desired=mode, dossier=True)
        appeals = _make_appeals(case, dossier, random.Random(f"NOEMA/v5/appeal/{seed}/{number}"))
        measures, controls = _apply(dossier["measures"], dossier["controls"], appeals, dossier["snapshot"])
        status, answer, evidence = domain._public_oracle(
            dossier["fields"], measures, controls, snapshot=dossier["snapshot"], scope=dossier["scope"],
            order=dossier["order"], odds=dossier["odds"], signal_offsets=dossier["signal_offsets"], number=number,
        )
        result.append({
            **case, "seed": seed, "version": "5.0",
            "max_tokens": 3600, "timeout": 300,
            "prompt": case["prompt"].replace(
                "Rispondi SOLO con un oggetto JSON valido, senza Markdown o testo extra, con esattamente",
                "Lo schema di ciascun pannello JSON è", 1) + "\n\n" + _APPEAL_RULES + "\n"
                      + json.dumps(appeals, ensure_ascii=False, separators=(",", ":")),
            "metadata": {**case["metadata"], "task_family": "temporal_provenance_appeal",
                         "response_format": "json_two_calibrated_panels"},
            "_panels": {"original": case["_oracle"], "appeal": {
                "answer": answer, "status": status, "evidence": evidence,
                "answerability_target": int(status == "solved")}},
        })
    return result


def reference(case):
    return json.dumps({key: json.loads(domain.reference({"_oracle": oracle}))
                       for key, oracle in case["_panels"].items()}, ensure_ascii=False)


def grade(case, response):
    try:
        actual = json.loads(response, object_pairs_hook=domain._no_duplicates,
                            parse_constant=domain._reject_constant)
        if type(actual) is not dict or set(actual) != {"original", "appeal"}:
            raise ValueError("Both original and appeal panels are required")
    except (ValueError, TypeError, RecursionError):
        return {"score": 0.0, "status": "invalid", "details": "Expected JSON original and appeal panels"}
    results = {key: domain.grade({"_oracle": oracle}, json.dumps(actual[key]))
               for key, oracle in case["_panels"].items()}
    score = sum(result["score"] for result in results.values()) / len(results)
    status = "invalid" if all(result["status"] == "invalid" for result in results.values()) else "graded"
    briers = [(float(actual[key]["confidence"]) - case["_panels"][key]["answerability_target"]) ** 2
              for key, result in results.items() if result["status"] == "graded"]
    calibration = f"brier={sum(briers) / len(briers):.8f}; panels_calibrated={len(briers)}; " if briers else ""
    diagnostics = " | ".join(f"{key}: {result['details']}".replace("brier=", "panel_brier=")
                             for key, result in results.items())
    return {"score": round(score, 8), "status": status, "details": calibration + diagnostics}
