"""NOEMA-100 long-context: 15 original, deterministic synthetic dossiers.

The hidden structured records independently determine the correct response.
Model-visible archives interleave relevant evidence and unrelated records.
Public API: generate(seed), grade(case, response), reference(case).
"""
from __future__ import annotations

import json
import random
import re
from typing import Any

_PATTERNS = (
    "inventory-to-support joins",
    "temporal rollback reconstruction",
    "policy revision precedence",
    "contradictory-source adjudication",
    "proof of missing evidence",
    "invoice and payment reconciliation",
    "incident state chronology",
    "contract exception precedence",
    "four-hop ownership graph",
    "dependency schedule calculation",
    "cross-ledger discrepancy detection",
    "multigate approval with revocations",
    "chronological shipment tracing",
    "conflicting certification authorities",
    "multi-constraint offer selection",
)
_TITLES = (
    "Equipment support responsibility",
    "Configuration rollback chronology",
    "Applicable policy revision",
    "Conflicting signed reports",
    "Missing certification proof",
    "Reconciled invoice balance",
    "Incident service states",
    "Contract exception precedence",
    "Asset custodianship graph",
    "Parallel dependency scheduling",
    "Cross-department discrepancies",
    "Multigate build approvals",
    "Shipment transfer chronology",
    "Certification authority conflict",
    "Lowest-cost eligible supplier",
)
_SIZES = (8000,) * 4 + (16000,) * 4 + (32000,) * 4 + (64000,) * 3
# Calibration of synthetic archive *characters*, not model tokenization at
# runtime. Each coefficient is calibrated from the characters-per-token of the
# OFFICIAL Qwen/Qwen3.8-27B tokenizer.json (SHA256 0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3),
# over seeds 0,42,100,2026, including a safety adjustment for varying entry
# lengths. The prior universal 4.05 multiplier made every
# tier 50-100% longer in Qwen tokens than its nominal target. This remains a
# tokenizer-specific calibration; custom provider tokenizer identity is not
# assumed and no tokenizer/network/GPU is required to generate a dossier.
_CHARS_PER_QWEN38_TOKEN = (
    2.3950, 2.4350, 2.4360, 2.4070, 2.3495,
    2.3500, 2.3540, 2.3550, 2.3250, 2.2980,
    2.3050, 2.3320, 2.2960, 2.3150, 2.2820,
)
_ID_PATTERN = re.compile(r"([A-Z_]+)([0-9]{5})\Z")


def _id(rng: random.Random, prefix: str) -> str:
    return f"{prefix}{rng.randrange(10000, 99999)}"


def _unique_ids(rng: random.Random, prefix: str, count: int) -> list[str]:
    """Generate unique IDs even for seeds with repeated PRNG draws."""
    values: list[str] = []
    seen: set[str] = set()
    while len(values) < count:
        value = _id(rng, prefix)
        if value not in seen:
            values.append(value)
            seen.add(value)
    return values


def _r(kind: str, **fields: Any) -> dict[str, Any]:
    return {"kind": kind, **fields}


# v1.4: every task record must be independently corroborated before it can be
# used in the business calculation. Alternative records deliberately retain the
# same join keys but contradict an answer-bearing field. A model must first
# resolve TWO independent, temporal chains of custody:
#
#   business record -> RECORD_DOCKET -> DOCKET_SIGNER -> SIGNER_EVENT
#                   \-> RECORD_EVENT
#
# The latest event at/before the independently seeded proof cutoff controls
# each chain. A record is admissible only with both a trusted signer and an
# accepted record review. This rule applies to *every* kind in L01-L15, rather
# than being one more unrelated filler row.
_PROOF_KINDS = frozenset({
    "RECORD_DOCKET", "DOCKET_SIGNER", "SIGNER_EVENT", "RECORD_EVENT",
})

_ANSWER_FIELDS = {
    "INSTALL": "rack", "RACK_SITE": "site", "SITE_TEAM": "support_team",
    "SERVICE": "coverage_tier", "CONFIG_EVENT": "config",
    "POLICY": "limit", "ENDORSEMENT": "signed", "AUTHORITY": "rank",
    "SOURCE_STATUS": "status", "ASSERTION": "claim",
    "PROJECT_PLAN": "plan", "PLAN_GATE": "gate",
    "CERTIFICATE": "validator", "INVOICE": "base_amount",
    "PAYMENT": "amount", "ADJUSTMENT": "amount", "POSTING": "state",
    "INCIDENT_EVENT": "state", "CONTRACT": "response_days",
    "EXCEPTION": "response_days", "EXCEPTION_REVIEW": "decision",
    "DEVICE_RACK": "rack", "RACK_FACILITY": "facility",
    "FACILITY_TERRITORY": "territory",
    "TERRITORY_CUSTODIAN": "custodian", "TASK": "duration",
    "BATCH_MEMBER": "account", "FIELD_CHECK": "state",
    "OFFICE_CHECK": "state", "BUILD": "build",
    "SIGNOFF": "decision", "PARCEL_ORIGIN": "hub",
    "TRANSFER": "state", "ARRIVAL": "destination",
    "ISSUER_RANK": "priority", "ISSUER_STATUS": "state",
    "ATTESTATION": "finding", "OFFER": "base_price",
    "CAPACITY": "units", "CLEARANCE": "result",
    "AVAILABILITY": "end", "HANDLING": "fee",
}
_MUTATION_VALUES = {
    "coverage_tier": ("gold", "silver", "bronze"),
    "signed": ("yes", "no"), "revoked": ("yes", "no"),
    "claim": ("PASS", "FAIL"), "finding": ("READY", "NOT_READY"),
    "result": ("pass", "fail"), "decision": ("approve", "revoke", "reject"),
    "status": ("active", "revoked"),
}


def _mutate_core(row: dict[str, Any], rng: random.Random, used: set[str]) -> dict[str, Any]:
    """Plausible same-key, different-answer near-match; not an oracle marker."""
    altered = dict(row)
    field = _ANSWER_FIELDS[row["kind"]]
    original = row[field]
    if field == "config" and original == "NONE":
        # Preserve rollback format but place the competing event on a nearby
        # day, where it would change stack chronology if incorrectly accepted.
        field = "day"
        original = row[field]
    if isinstance(original, int):
        value = original + rng.choice((-7, -5, -3, 3, 5, 7))
        if field in {
            "day", "start", "end", "rank", "priority", "units", "duration", "limit"
        } and value < 1:
            value = original + rng.choice((1, 3, 5, 7))
        altered[field] = value
    elif field == "state":
        state_sets = (
            ("healthy", "degraded"), ("READY", "HOLD"),
            ("posted", "pending", "voided", "cancelled"),
            ("active", "withdrawn"), ("active", "revoked"),
            ("current", "previous"),
        )
        alternatives = next(group for group in state_sets if original in group)
        altered[field] = rng.choice([option for option in alternatives if option != original])
    elif field in _MUTATION_VALUES:
        altered[field] = rng.choice([
            option for option in _MUTATION_VALUES[field]
            if option != original
        ])
    else:
        match = _ID_PATTERN.fullmatch(original)
        if not match:
            raise ValueError(f"Cannot mutate {row['kind']} {field}")
        replacement = _unrelated_id(match.group(1), rng, used)
        used.add(replacement)
        altered[field] = replacement
    return altered


def _proof_events(
    rng: random.Random, kind: str, identifier: str, field: str, *,
    positive: bool, cutoff: int,
) -> list[dict[str, Any]]:
    """Opposing historical/current/future decisions, varying in event count."""
    names = ("trusted", "revoked") if field == "state" else ("accept", "reject")
    selected = names[0] if positive else names[1]
    opposite = names[1] if positive else names[0]
    days = sorted(rng.sample(range(2, cutoff - 2), rng.choice((1, 2, 3))))
    # Vary the number of preceding decisions to defeat positional shortcuts
    # such as "take the second event" in every signer or record chain.
    decisions = [opposite for _ in days[:-1]] + [selected]
    actor_field = "signer" if kind == "SIGNER_EVENT" else "record"
    result = [
        _r(kind, **{actor_field: identifier, "day": day, field: decision})
        for day, decision in zip(days, decisions)
    ]
    # The after-cutoff reversal is genuine evidence, but MUST be ignored at the
    # proof cutoff. Some dossiers lack it, preventing "use second-to-last".
    if rng.randrange(2) == 0:
        result.append(_r(
            kind, **{actor_field: identifier, "day": cutoff + rng.randrange(2, 13),
                     field: opposite},
        ))
    return result


def _hard_evidence(
    original: list[dict[str, Any]], rng: random.Random, *, index: int,
) -> tuple[list[dict[str, Any]], int]:
    """Attach two independently revocable proof chains to each actual fact."""
    cutoff = rng.randrange(37, 69)
    used = {
        token for row in original for value in row.values()
        if isinstance(value, str)
        for token in value.split(",") if _ID_PATTERN.fullmatch(token)
    }
    candidate_groups: list[list[tuple[dict[str, Any], bool, str]]] = []
    for position, row in enumerate(original):
        if row["kind"] not in _ANSWER_FIELDS:
            raise ValueError(f"Missing protected row type: {row['kind']}")
        group = [(dict(row), True, "trusted")]
        # For compact 8k dossiers, add both failure modes for every key.
        # For dense 16/32/64k dossiers, distribute both modes across keys.
        modes = ("untrusted_signer", "rejected_record") if len(original) <= 5 else (
            ("untrusted_signer",) if position % 2 == 0 else ("rejected_record",)
        )
        for failure in modes:
            group.append((_mutate_core(row, rng, used), False, failure))
        rng.shuffle(group)
        candidate_groups.append(group)

    if index == 5:
        # "No proof" must be established through the integrity graph, not by
        # searching for an absent certificate string. Put TWO apparently
        # signed certificates directly on the queried gate in both positive
        # and negative scenarios; each fails a different independent chain.
        gate = next(row["gate"] for row in original if row["kind"] == "PLAN_GATE")
        for failure in ("untrusted_signer", "rejected_record"):
            validator = _unrelated_id("VALID", rng, used)
            used.add(validator)
            candidate_groups.append([(
                _r("CERTIFICATE", gate=gate, validator=validator, signed="yes"),
                False, failure,
            )])

    count = sum(map(len, candidate_groups))
    records = iter(_unique_ids(rng, "REC", count))
    dockets = iter(_unique_ids(rng, "DOCKET", count))
    signers = iter(_unique_ids(rng, "SIGNER", count))
    facts: list[dict[str, Any]] = []
    for group in candidate_groups:
        for candidate, is_original, failure in group:
            rec, docket, signer = next(records), next(dockets), next(signers)
            facts.extend((
                {**candidate, "record": rec},
                _r("RECORD_DOCKET", record=rec, docket=docket),
                _r("DOCKET_SIGNER", docket=docket, signer=signer),
            ))
            trustworthy = is_original or failure == "rejected_record"
            accepted = is_original or failure == "untrusted_signer"
            facts.extend(_proof_events(
                rng, "SIGNER_EVENT", signer, "state",
                positive=trustworthy, cutoff=cutoff,
            ))
            facts.extend(_proof_events(
                rng, "RECORD_EVENT", rec, "decision",
                positive=accepted, cutoff=cutoff,
            ))
    rng.shuffle(facts)
    return facts, cutoff


def _verified_records(
    facts: list[dict[str, Any]], cutoff: int,
) -> list[dict[str, Any]]:
    """Independent of prose and record placement: reconstruct admissible facts."""
    link = {
        row["record"]: row["docket"]
        for row in facts if row["kind"] == "RECORD_DOCKET"
    }
    witness = {
        row["docket"]: row["signer"]
        for row in facts if row["kind"] == "DOCKET_SIGNER"
    }
    valid_signers: dict[str, tuple[int, str]] = {}
    valid_records: dict[str, tuple[int, str]] = {}
    for row in facts:
        if row["kind"] not in ("SIGNER_EVENT", "RECORD_EVENT") or row["day"] > cutoff:
            continue
        ident = "signer" if row["kind"] == "SIGNER_EVENT" else "record"
        field = "state" if ident == "signer" else "decision"
        table = valid_signers if ident == "signer" else valid_records
        key = row[ident]
        if key not in table or row["day"] > table[key][0]:
            table[key] = (row["day"], row[field])
    result = []
    for row in facts:
        if row["kind"] in _PROOF_KINDS:
            continue
        rec = row.get("record")
        signer = witness.get(link.get(rec))
        if (valid_signers.get(signer, (0, ""))[1] == "trusted" and
                valid_records.get(rec, (0, ""))[1] == "accept"):
            result.append({key: value for key, value in row.items() if key != "record"})
    return result


def _make_task(index: int, rng: random.Random) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Create the question and canonical facts independently of prose rendering."""
    if index == 1:
        unit, rack, site = _id(rng, "U"), _id(rng, "R"), _id(rng, "S")
        team, tier = _id(rng, "TEAM"), rng.choice(("gold", "silver", "bronze"))
        facts = [
            _r("INSTALL", unit=unit, rack=rack, state="current"),
            _r("RACK_SITE", rack=rack, site=site, state="current"),
            _r("SITE_TEAM", site=site, support_team=team, state="current"),
            _r("SERVICE", unit=unit, coverage_tier=tier, state="current"),
        ]
        return (
            f"For unit {unit}, follow its current rack and site to the support team, "
            "then look up the unit's service coverage tier. Return an object with "
            "the fields team and tier.",
            facts, {"unit": unit},
        )
    if index == 2:
        service = _id(rng, "SERVICE")
        configs = _unique_ids(rng, "CFG", 7)
        actions = rng.choice((
            ("set", "set", "set", "rollback", "set", "rollback"),
            ("set", "set", "rollback", "set", "set", "rollback"),
            ("set", "set", "set", "set", "rollback", "rollback"),
            ("set", "set", "set", "set", "rollback", "set", "rollback"),
            ("set", "set", "rollback", "set", "set", "set", "rollback"),
        ))
        days = sorted(rng.sample(range(3, 29), len(actions)))
        configs_iter = iter(configs)
        facts = [
            _r("CONFIG_EVENT", service=service, day=day, action=action,
               config=next(configs_iter) if action == "set" else "NONE")
            for day, action in zip(days, actions)
        ]
        facts.append(_r("CONFIG_EVENT", service=service, day=rng.randrange(35, 49),
                        action="set", config=next(configs_iter)))
        return (
            f"For service {service}, reconstruct the deployed configuration at the "
            "end of day 30. A set pushes a configuration onto its history; a rollback "
            "removes the last set and restores the previous one. Archive order does "
            "not indicate event order. Return the configuration identifier.",
            facts, {"service": service, "cutoff": 30},
        )
    if index == 3:
        program = _id(rng, "P")
        limits = rng.sample(range(3, 65), 6)
        effective = sorted(rng.sample(range(2, 29), 5)) + [rng.randrange(32, 49)]
        controller = rng.randrange(1, 4)
        false_active, false_signed = rng.sample(range(controller + 1, 6), 2)
        facts = []
        for revision in range(1, 7):
            if revision == controller or revision == 6:
                state, signed = "active", True
            elif revision == false_active:
                state, signed = "active", False
            elif revision == false_signed:
                state, signed = "withdrawn", True
            elif revision > controller:
                state, signed = rng.choice((
                    ("active", False), ("withdrawn", True), ("withdrawn", False)
                ))
            else:
                state = rng.choice(("active", "withdrawn"))
                signed = bool(rng.randrange(2))
            facts.extend((
                _r("POLICY", program=program, revision=revision,
                   effective_day=effective[revision - 1], state=state,
                   limit=limits[revision - 1]),
                _r("ENDORSEMENT", program=program, revision=revision,
                   signed="yes" if signed else "no"),
            ))
        return (
            f"What numeric limit applies to program {program} at the end of day 30? "
            "Choose the highest-numbered POLICY revision effective by then whose "
            "state is active AND whose separate ENDORSEMENT with matching program "
            "and revision says signed=yes. Both records are mandatory. Ignore "
            "withdrawn, unsigned and future revisions.",
            facts, {"program": program, "cutoff": 30},
        )
    if index == 4:
        document = _id(rng, "DOC")
        sources = _unique_ids(rng, "SRC", 4)
        ranks = rng.sample(range(2, 18), 4)
        reports = rng.sample(range(4, 30), 4)
        facts = []
        for i, source in enumerate(sources):
            facts.extend((
                _r("AUTHORITY", source=source, rank=ranks[i]),
                _r("SOURCE_STATUS", source=source,
                   status="active" if i == 0 or rng.randrange(4) != 0 else "revoked"),
                _r("ASSERTION", document=document, source=source, signed="yes"
                   if i == 0 or rng.randrange(4) != 0 else "no",
                   day=reports[i], claim=rng.choice(("PASS", "FAIL"))),
            ))
        source = rng.choice(sources)
        facts.append(_r("ASSERTION", document=document, source=source, signed="yes",
                        day=rng.randrange(31, 49), claim=rng.choice(("PASS", "FAIL"))))
        return (
            f"Signed assertions disagree about document {document}. Which claim "
            "controls at day 30? Join ASSERTION.source to AUTHORITY and "
            "SOURCE_STATUS. Eligible assertions must be signed, dated at or "
            "before day 30, and originate from a source with status=active. "
            "Choose the largest authority rank; break ties by latest assertion "
            "day. Unsigned, revoked-source and future reports do not count. "
            "Return PASS or FAIL.",
            facts, {"document": document, "cutoff": 30},
        )
    if index == 5:
        project, plan, gate = _id(rng, "PROJECT"), _id(rng, "PLAN"), _id(rng, "GATE")
        facts = [
            _r("PROJECT_PLAN", project=project, plan=plan),
            _r("PLAN_GATE", plan=plan, gate=gate),
            _r("CERTIFICATE", gate=_id(rng, "OTHERGATE"), validator=_id(rng, "VALID"), signed="yes"),
            _r("CERTIFICATE", gate=_id(rng, "OTHERGATE"), validator=_id(rng, "VALID"), signed="yes"),
        ]
        if rng.randrange(2):
            facts.append(_r("CERTIFICATE", gate=gate,
                            validator=_id(rng, "VALID"), signed="yes"))
        return (
            f"For project {project}, follow the linked plan to its gate. Return the "
            "validator on a signed certificate for that same gate. If the complete "
            "archive has no such certificate, return the exact string "
            "INSUFFICIENT_DATA. A certificate for another gate is irrelevant.",
            facts, {"project": project},
        )
    if index == 6:
        invoice = _id(rng, "INV")
        base = rng.randrange(1300, 2500)
        transactions = _unique_ids(rng, "TXN", 7)
        amounts = [rng.randrange(30, 350) for _ in transactions]
        categories = ("fee", "credit", "fee", "credit", "payment", "payment", "payment")
        states = ["posted", "posted", "pending", "posted", "posted", "voided", "posted"]
        rng.shuffle(states)
        facts = [_r("INVOICE", invoice=invoice, base_amount=base)]
        for txn, amount, category, state in zip(transactions, amounts, categories, states):
            facts.append(
                _r("PAYMENT", invoice=invoice, transaction=txn, amount=amount)
                if category == "payment" else
                _r("ADJUSTMENT", invoice=invoice, transaction=txn,
                   category=category, amount=amount)
            )
            facts.append(_r("POSTING", transaction=txn, state=state))
        return (
            f"Compute the integer unpaid balance of invoice {invoice}. Start with "
            "base_amount, then join each PAYMENT or ADJUSTMENT to its POSTING "
            "record by transaction identifier. Add only posted fees; subtract "
            "only posted credits and posted payments. Ignore pending and voided "
            "transactions. Return the exact integer balance.",
            facts, {"invoice": invoice},
        )
    if index == 7:
        incident = _id(rng, "INC")
        cutoff = rng.randrange(28, 46)
        services = _unique_ids(rng, "SV", 5)
        degraded = set(rng.sample(services, rng.choice((2, 3, 4))))
        facts = []
        for service in services:
            days = sorted(rng.sample(range(2, cutoff), 3))
            final_state = "degraded" if service in degraded else "healthy"
            for day, state in zip(
                days, (rng.choice(("healthy", "degraded")),
                       "healthy" if final_state == "degraded" else "degraded",
                       final_state),
            ):
                facts.append(_r("INCIDENT_EVENT", incident=incident,
                                service=service, day=day, state=state))
            if rng.randrange(3) != 0:
                facts.append(_r("INCIDENT_EVENT", incident=incident,
                                service=service, day=cutoff + rng.randrange(2, 15),
                                state="healthy" if final_state == "degraded"
                                else "degraded"))
        return (
            f"For incident {incident}, list the services whose latest state at the "
            f"end of day {cutoff} was degraded. Later events do not count. Return a JSON "
            "array of service identifiers in alphabetic order.",
            facts, {"incident": incident, "cutoff": cutoff},
        )
    if index == 8:
        region, plan = _id(rng, "REG"), _id(rng, "PLAN")
        cutoff = rng.randrange(26, 38)
        base_days = rng.randrange(7, 16)
        rates = rng.sample(range(1, 25), 5)
        exception_ids = _unique_ids(rng, "EXC", 5)
        scenarios = ["valid", "valid", "future", "expired", "rejected"]
        rng.shuffle(scenarios)
        valid_starts = iter(rng.sample(range(4, cutoff - 2), 2))
        facts = [_r("CONTRACT", region=region, plan=plan, response_days=base_days)]
        for pos, exception in enumerate(exception_ids):
            scenario = scenarios[pos]
            if scenario == "valid":
                start = next(valid_starts)
                end = cutoff + rng.randrange(2, 21)
            elif scenario == "future":
                start = cutoff + rng.randrange(1, 8)
                end = start + rng.randrange(3, 16)
            elif scenario == "expired":
                start = rng.randrange(3, cutoff - 11)
                end = cutoff - rng.randrange(2, 9)
            else:
                start = rng.randrange(4, cutoff - 2)
                end = cutoff + rng.randrange(2, 21)
            decision = "reject" if scenario == "rejected" else "approve"
            facts.extend((
                _r("EXCEPTION", region=region, plan=plan, exception=exception,
                   start=start, end=end,
                   response_days=rates[pos]),
                _r("EXCEPTION_REVIEW", exception=exception, day=rng.randrange(1, 10),
                   decision="reject" if decision == "approve" else "approve"),
                _r("EXCEPTION_REVIEW", exception=exception, day=rng.randrange(12, cutoff),
                   decision=decision),
            ))
        facts.append(_r("EXCEPTION_REVIEW", exception=rng.choice(exception_ids),
                        day=cutoff + rng.randrange(2, 10), decision="revoke"))
        return (
            f"What response_days is contract {plan} in region {region} obliged "
            f"to meet at the end of day {cutoff}? Use the base contract unless "
            "an EXCEPTION covers the day AND its latest EXCEPTION_REVIEW at or "
            "before the cutoff is decision=approve. Join by exception ID. "
            "If multiple approved exceptions apply, choose the latest start day. "
            "Ignore future reviews and rejected exceptions.",
            facts, {"plan": plan, "region": region, "cutoff": cutoff},
        )
    if index == 9:
        device, rack, facility, territory = (
            _id(rng, "DEV"), _id(rng, "RACK"), _id(rng, "FAC"), _id(rng, "TERR")
        )
        facts = [
            _r("DEVICE_RACK", device=device, rack=rack),
            _r("RACK_FACILITY", rack=rack, facility=facility),
            _r("FACILITY_TERRITORY", facility=facility, territory=territory),
            _r("TERRITORY_CUSTODIAN", territory=territory, custodian=_id(rng, "CUST")),
        ]
        return (
            f"Find the final custodian responsible for device {device}. Follow "
            "device -> rack -> facility -> territory -> custodian through the "
            "archived mapping records. Return the custodian identifier.",
            facts, {"device": device},
        )
    if index == 10:
        program = _id(rng, "PIPE")
        codes = _unique_ids(rng, "TASK", 5)
        durations = [rng.randrange(1, 8) for _ in range(5)]
        facts = [
            _r("TASK", program=program, code=codes[0], duration=durations[0], after="NONE"),
            _r("TASK", program=program, code=codes[1], duration=durations[1], after=codes[0]),
            _r("TASK", program=program, code=codes[2], duration=durations[2], after=codes[0]),
            _r("TASK", program=program, code=codes[3], duration=durations[3], after=f"{codes[1]},{codes[2]}"),
            _r("TASK", program=program, code=codes[4], duration=durations[4], after=codes[3]),
        ]
        return (
            f"All tasks of program {program} begin from day D00. Every task may "
            "start when every task listed in its after field finishes; tasks "
            "without prerequisites start immediately. Task duration is in whole "
            f"days. On which day does terminal task {codes[4]} finish, assuming "
            "unlimited parallel execution? Return a string such as D07.",
            facts, {"program": program, "terminal": codes[4]},
        )
    if index == 11:
        batch = _id(rng, "BATCH")
        cutoff = rng.randrange(28, 43)
        accounts = _unique_ids(rng, "ACC", 5)
        facts = [_r("BATCH_MEMBER", batch=batch, account=a) for a in accounts]
        mismatched = set(rng.sample(accounts, rng.choice((2, 3, 4))))
        for account in accounts:
            field_state = rng.choice(("READY", "HOLD"))
            office_state = (
                "HOLD" if field_state == "READY" else "READY"
            ) if account in mismatched else field_state
            days = sorted(rng.sample(range(2, cutoff), 4))
            # Randomized earlier changes, then independently dated latest
            # field and office reports. The answer cannot be selected using
            # fixed day-16/day-25 entries or one ledger alone.
            facts.extend((
                _r("FIELD_CHECK", account=account, day=days[0],
                   state="HOLD" if field_state == "READY" else "READY"),
                _r("OFFICE_CHECK", account=account, day=days[1],
                   state="HOLD" if office_state == "READY" else "READY"),
                _r("FIELD_CHECK", account=account, day=days[2],
                   state=field_state),
                _r("OFFICE_CHECK", account=account, day=days[3],
                   state=office_state),
            ))
            if rng.randrange(2):
                facts.append(_r("FIELD_CHECK", account=account,
                                day=cutoff + rng.randrange(2, 13),
                                state="HOLD" if field_state == "READY" else "READY"))
        return (
            f"Across members of batch {batch}, compare the latest FIELD_CHECK "
            f"and OFFICE_CHECK states recorded by the end of day {cutoff}. Return an "
            "alphabetically sorted list of account identifiers where the states "
            "disagree. Ignore later corrections.",
            facts, {"batch": batch, "cutoff": cutoff},
        )
    if index == 12:
        program = _id(rng, "BUILDSET")
        cutoff = rng.randrange(27, 43)
        builds = _unique_ids(rng, "BUILD", 5)
        approved_builds = set(rng.sample(builds, rng.choice((2, 3))))
        facts = [_r("BUILD", program=program, build=b) for b in builds]
        for build in builds:
            blocked_gate = rng.choice(("design", "security", "operations"))
            for gate in ("design", "security", "operations"):
                first_day, final_day = sorted(rng.sample(range(3, cutoff), 2))
                final_decision = (
                    rng.choice(("revoke", "reject"))
                    if build not in approved_builds and gate == blocked_gate
                    else "approve"
                )
                facts.extend((
                    _r("SIGNOFF", build=build, gate=gate, day=first_day,
                       decision=rng.choice(("approve", "revoke", "reject"))),
                    _r("SIGNOFF", build=build, gate=gate, day=final_day,
                       decision=final_decision),
                ))
                if rng.randrange(4) == 0:
                    facts.append(_r("SIGNOFF", build=build, gate=gate,
                                    day=cutoff + rng.randrange(2, 12),
                                    decision=rng.choice(("approve", "revoke", "reject"))))
        return (
            f"Which builds in program {program} had valid design, security and "
            f"operations approval at the end of day {cutoff}? For each gate take the "
            "latest decision at or before the cutoff. A gate is valid only when "
            "its latest decision is approve. Return the alphabetically sorted "
            "list of qualifying build identifiers.",
            facts, {"program": program, "cutoff": cutoff},
        )
    if index == 13:
        parcel = _id(rng, "PARCEL")
        cutoff = rng.randrange(27, 42)
        stages = rng.randrange(3, 6)
        hubs = _unique_ids(rng, "HUB", stages + 7)
        legs = _unique_ids(rng, "LEG", stages + 6)
        # Leave varying space after the last legitimate leg for 1-3 late
        # disconnected transfers, so latest/second-latest date is not a label.
        days = sorted(rng.sample(range(3, cutoff - 5), stages))
        facts = [_r("PARCEL_ORIGIN", parcel=parcel, hub=hubs[0])]
        for pos in range(stages):
            facts.extend((
                _r("TRANSFER", parcel=parcel, leg=legs[pos], source=hubs[pos],
                   day=days[pos], state="posted"),
                _r("ARRIVAL", leg=legs[pos], destination=hubs[pos + 1],
                   confirmed="yes"),
            ))
        facts.extend((
            _r("TRANSFER", parcel=parcel, leg=legs[stages],
               source=hubs[stages], day=cutoff + rng.randrange(3, 15),
               state="posted"),
            _r("ARRIVAL", leg=legs[stages], destination=hubs[stages + 1],
               confirmed="yes"),
            _r("TRANSFER", parcel=parcel, leg=legs[stages + 1],
               source=hubs[stages], day=rng.randrange(2, cutoff),
               state="cancelled"),
            _r("ARRIVAL", leg=legs[stages + 1], destination=hubs[stages + 2],
               confirmed="yes"),
            _r("TRANSFER", parcel=parcel, leg=legs[stages + 2],
               source=hubs[stages], day=cutoff, state="posted"),
            _r("ARRIVAL", leg=legs[stages + 2], destination=hubs[stages + 3],
               confirmed="no"),
        ))
        decoy_count = rng.randrange(1, 4)
        late_days = sorted(rng.sample(range(days[-1] + 1, cutoff), decoy_count))
        for pos, day in enumerate(late_days):
            leg = legs[stages + 3 + pos]
            facts.extend((
                _r("TRANSFER", parcel=parcel, leg=leg,
                   source=hubs[stages + 2], day=day, state="posted"),
                _r("ARRIVAL", leg=leg, destination=hubs[stages + 4 + pos],
                   confirmed="yes"),
            ))
        return (
            f"Where was parcel {parcel} at the end of day {cutoff}? Start from "
            "PARCEL_ORIGIN, process TRANSFER entries by day and join each leg to "
            "its ARRIVAL. Move only if the transfer is posted, its day is at or "
            "before cutoff, its source is the current hub, and the matching "
            "ARRIVAL has confirmed=yes. Ignore cancelled, future, unconfirmed "
            "and disconnected transfers. Return the final hub identifier.",
            facts, {"parcel": parcel, "cutoff": cutoff},
        )
    if index == 14:
        unit = _id(rng, "UNIT")
        issuers = _unique_ids(rng, "ISSUER", 4)
        cutoff = rng.randrange(26, 39)
        ranks = rng.sample(range(1, 30), 4)
        facts = []
        for pos, issuer in enumerate(issuers):
            active = pos == 0 or rng.randrange(4) != 0
            signed = pos == 0 or rng.randrange(5) != 0
            revoked = pos != 0 and rng.randrange(5) == 0
            expiry = (cutoff + rng.randrange(2, 23)) if (
                pos == 0 or rng.randrange(4) != 0
            ) else cutoff - rng.randrange(1, 10)
            facts.extend((
                _r("ISSUER_RANK", issuer=issuer, priority=ranks[pos]),
                _r("ISSUER_STATUS", issuer=issuer, state="active" if active else "revoked"),
                _r("ATTESTATION", unit=unit, issuer=issuer,
                   day=rng.randrange(3, cutoff - 2), expiry=expiry,
                   finding=rng.choice(("READY", "NOT_READY")),
                   signed="yes" if signed else "no",
                   revoked="yes" if revoked else "no"),
            ))
        facts.append(_r("ATTESTATION", unit=unit, issuer=rng.choice(issuers),
                        day=cutoff + rng.randrange(2, 15), expiry=cutoff + 25,
                        finding=rng.choice(("READY", "NOT_READY")), signed="yes",
                        revoked="no"))
        return (
            f"For unit {unit}, return READY or NOT_READY as of day {cutoff}. "
            "Join ATTESTATION to ISSUER_RANK and ISSUER_STATUS by issuer. "
            "Only signed, unrevoked attestations from active issuers, issued "
            "by the cutoff and expiring on or after cutoff, are eligible. "
            "The eligible highest-priority issuer controls; where priorities "
            "tie, prefer the latest attestation. Ignore future attestations.",
            facts, {"unit": unit, "cutoff": cutoff},
        )
    if index == 15:
        program = _id(rng, "PROC")
        offers = _unique_ids(rng, "OFFER", 5)
        cutoff = rng.randrange(23, 39)
        demand = rng.randrange(73, 103)
        eligible = set(rng.sample(range(5), 2))
        rejected = [pos for pos in range(5) if pos not in eligible]
        rng.shuffle(rejected)
        failure_by_offer = dict(zip(rejected, ("capacity", "clearance", "expired")))
        # Use a shared distribution for every offer so price is not itself a
        # marker of eligibility. Resample only to ensure the naive "minimum
        # cost without checking clearance/capacity" strategy has a counterexample.
        while True:
            prices = rng.sample(range(65, 230), 5)
            fees = [rng.randrange(4, 43) for _ in offers]
            cheapest = min(range(5), key=lambda p: (prices[p] + fees[p], offers[p]))
            if cheapest not in eligible:
                break
        if rng.randrange(4) == 0:
            least = min(eligible, key=lambda p: prices[p] + fees[p])
            other = rng.choice([p for p in eligible if p != least])
            prices[other] = prices[least] + fees[least] - fees[other]
        facts = []
        for pos, offer in enumerate(offers):
            failure = failure_by_offer.get(pos)
            units = rng.randrange(demand, demand + 45) if failure != "capacity" else rng.randrange(31, demand)
            clearance = "fail" if failure == "clearance" else "pass"
            start = rng.randrange(1, cutoff - 10) if failure == "expired" else rng.randrange(1, cutoff)
            end = cutoff - rng.randrange(1, 8) if failure == "expired" else cutoff + rng.randrange(2, 22)
            facts.extend((
                _r("OFFER", program=program, offer=offer, base_price=prices[pos]),
                _r("CAPACITY", offer=offer, units=units),
                _r("CLEARANCE", offer=offer, result=clearance),
                _r("AVAILABILITY", offer=offer, start=start, end=end),
                _r("HANDLING", offer=offer, fee=fees[pos]),
            ))
        return (
            f"Choose one offer for procurement {program} on day {cutoff}. Demand "
            f"is {demand} units. An eligible offer must have capacity at least "
            "the stated demand, pass clearance and include the stated day in "
            "its availability interval. Minimize total "
            "cost base_price + handling fee; break ties by alphabetic offer ID. "
            "Return the winning offer identifier.",
            facts, {"program": program, "cutoff": cutoff, "demand": demand},
        )
    raise ValueError(f"Unsupported long-context case L{index:02d}")


def _only(facts: list[dict[str, Any]], kind: str, **match: Any) -> dict[str, Any]:
    matches = [
        row for row in facts if row["kind"] == kind and
        all(row.get(key) == value for key, value in match.items())
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one {kind} row; found {len(matches)}")
    return matches[0]


def _solve(index: int, facts: list[dict[str, Any]], params: dict[str, Any]) -> Any:
    """Solve from the structured oracle, without reading prompt or answer text."""
    if "proof_cutoff" in params:
        facts = _verified_records(facts, params["proof_cutoff"])
    if index == 1:
        unit = params["unit"]
        rack = _only(facts, "INSTALL", unit=unit)["rack"]
        site = _only(facts, "RACK_SITE", rack=rack)["site"]
        return {
            "team": _only(facts, "SITE_TEAM", site=site)["support_team"],
            "tier": _only(facts, "SERVICE", unit=unit)["coverage_tier"],
        }

    if index == 2:
        events = sorted(
            (r for r in facts if r["kind"] == "CONFIG_EVENT" and
             r["service"] == params["service"] and r["day"] <= params["cutoff"]),
            key=lambda r: r["day"],
        )
        stack: list[str] = []
        for event in events:
            if event["action"] == "set":
                stack.append(event["config"])
            elif event["action"] == "rollback":
                if len(stack) < 2:
                    raise ValueError("Rollback without previous configuration")
                stack.pop()
            else:
                raise ValueError("Unknown configuration action")
        return stack[-1]

    if index == 3:
        endorsements = {
            (r["program"], r["revision"]): r["signed"]
            for r in facts if r["kind"] == "ENDORSEMENT"
        }
        rules = [
            r for r in facts if r["kind"] == "POLICY" and
            r["program"] == params["program"] and
            r["effective_day"] <= params["cutoff"] and r["state"] == "active" and
            endorsements.get((r["program"], r["revision"])) == "yes"
        ]
        return max(rules, key=lambda r: r["revision"])["limit"]

    if index == 4:
        ranks = {r["source"]: r["rank"] for r in facts if r["kind"] == "AUTHORITY"}
        statuses = {
            r["source"]: r["status"] for r in facts if r["kind"] == "SOURCE_STATUS"
        }
        reports = [
            r for r in facts if r["kind"] == "ASSERTION" and
            r["document"] == params["document"] and r["signed"] == "yes" and
            r["day"] <= params["cutoff"] and statuses.get(r["source"]) == "active"
        ]
        return max(reports, key=lambda r: (ranks[r["source"]], r["day"]))["claim"]

    if index == 5:
        plan = _only(facts, "PROJECT_PLAN", project=params["project"])["plan"]
        gate = _only(facts, "PLAN_GATE", plan=plan)["gate"]
        valid = [r for r in facts if r["kind"] == "CERTIFICATE" and
                 r["gate"] == gate and r["signed"] == "yes"]
        return valid[0]["validator"] if len(valid) == 1 else "INSUFFICIENT_DATA"

    if index == 6:
        invoice = params["invoice"]
        balance = _only(facts, "INVOICE", invoice=invoice)["base_amount"]
        postings = {
            r["transaction"]: r["state"] for r in facts if r["kind"] == "POSTING"
        }
        for entry in facts:
            if entry.get("invoice") != invoice or (
                postings.get(entry.get("transaction")) != "posted"
            ):
                continue
            if entry["kind"] == "ADJUSTMENT":
                balance += entry["amount"] * (1 if entry["category"] == "fee" else -1)
            elif entry["kind"] == "PAYMENT":
                balance -= entry["amount"]
        return balance

    if index == 7:
        states: dict[str, tuple[int, str]] = {}
        for r in facts:
            if (r["kind"] != "INCIDENT_EVENT" or
                    r["incident"] != params["incident"] or
                    r["day"] > params["cutoff"]):
                continue
            if r["service"] not in states or states[r["service"]][0] < r["day"]:
                states[r["service"]] = (r["day"], r["state"])
        return sorted(name for name, (_, state) in states.items() if state == "degraded")

    if index == 8:
        match = {"plan": params["plan"], "region": params["region"]}
        base = _only(facts, "CONTRACT", **match)["response_days"]
        reviews: dict[str, dict[str, Any]] = {}
        for row in facts:
            if row["kind"] != "EXCEPTION_REVIEW" or row["day"] > params["cutoff"]:
                continue
            prev = reviews.get(row["exception"])
            if prev is None or prev["day"] < row["day"]:
                reviews[row["exception"]] = row
        overrides = [
            r for r in facts if r["kind"] == "EXCEPTION" and
            all(r[k] == v for k, v in match.items()) and
            reviews.get(r["exception"], {}).get("decision") == "approve" and
            r["start"] <= params["cutoff"] <= r["end"]
        ]
        return max(overrides, key=lambda r: r["start"])["response_days"] if overrides else base

    if index == 9:
        rack = _only(facts, "DEVICE_RACK", device=params["device"])["rack"]
        facility = _only(facts, "RACK_FACILITY", rack=rack)["facility"]
        territory = _only(facts, "FACILITY_TERRITORY", facility=facility)["territory"]
        return _only(facts, "TERRITORY_CUSTODIAN", territory=territory)["custodian"]

    if index == 10:
        tasks = {
            r["code"]: r for r in facts if r["kind"] == "TASK" and
            r["program"] == params["program"]
        }
        cache: dict[str, int] = {}
        visiting: set[str] = set()

        def finish(code: str) -> int:
            if code in cache:
                return cache[code]
            if code in visiting:
                raise ValueError("Dependency cycle")
            visiting.add(code)
            task = tasks[code]
            dependencies = [] if task["after"] == "NONE" else task["after"].split(",")
            end = task["duration"] + max((finish(dep) for dep in dependencies), default=0)
            visiting.remove(code)
            cache[code] = end
            return end

        return f"D{finish(params['terminal']):02d}"

    if index == 11:
        members = {
            r["account"] for r in facts if r["kind"] == "BATCH_MEMBER" and
            r["batch"] == params["batch"]
        }
        disagreement = []
        for account in members:
            last = []
            for kind in ("FIELD_CHECK", "OFFICE_CHECK"):
                reports = [
                    r for r in facts if r["kind"] == kind and
                    r["account"] == account and r["day"] <= params["cutoff"]
                ]
                last.append(max(reports, key=lambda r: r["day"])["state"])
            if last[0] != last[1]:
                disagreement.append(account)
        return sorted(disagreement)

    if index == 12:
        builds = [
            r["build"] for r in facts if r["kind"] == "BUILD" and
            r["program"] == params["program"]
        ]
        eligible = []
        for build in builds:
            decisions = []
            for gate in ("design", "security", "operations"):
                records = [
                    r for r in facts if r["kind"] == "SIGNOFF" and
                    r["build"] == build and r["gate"] == gate and
                    r["day"] <= params["cutoff"]
                ]
                decisions.append(max(records, key=lambda r: r["day"])["decision"])
            if all(d == "approve" for d in decisions):
                eligible.append(build)
        return sorted(eligible)

    if index == 13:
        parcel = params["parcel"]
        location = _only(facts, "PARCEL_ORIGIN", parcel=parcel)["hub"]
        arrivals = {
            r["leg"]: r for r in facts if r["kind"] == "ARRIVAL"
        }
        events = sorted(
            (r for r in facts if r["kind"] == "TRANSFER" and
             r["parcel"] == parcel and r["day"] <= params["cutoff"] and
             r["state"] == "posted"),
            key=lambda r: r["day"],
        )
        for event in events:
            arrival = arrivals.get(event["leg"])
            if event["source"] == location and arrival and arrival["confirmed"] == "yes":
                location = arrival["destination"]
        return location

    if index == 14:
        ranks = {
            r["issuer"]: r["priority"] for r in facts if r["kind"] == "ISSUER_RANK"
        }
        statuses = {
            r["issuer"]: r["state"] for r in facts if r["kind"] == "ISSUER_STATUS"
        }
        reports = [
            r for r in facts if r["kind"] == "ATTESTATION" and
            r["unit"] == params["unit"] and
            r["day"] <= params["cutoff"] <= r["expiry"] and
            r["signed"] == "yes" and r["revoked"] == "no" and
            statuses.get(r["issuer"]) == "active"
        ]
        return max(reports, key=lambda r: (ranks[r["issuer"]], r["day"]))["finding"]

    if index == 15:
        offers = [
            r for r in facts if r["kind"] == "OFFER" and
            r["program"] == params["program"]
        ]
        eligible = []
        for offer in offers:
            key = {"offer": offer["offer"]}
            cap = _only(facts, "CAPACITY", **key)["units"]
            clearance = _only(facts, "CLEARANCE", **key)["result"]
            window = _only(facts, "AVAILABILITY", **key)
            fee = _only(facts, "HANDLING", **key)["fee"]
            if (cap >= params["demand"] and clearance == "pass" and
                    window["start"] <= params["cutoff"] <= window["end"]):
                eligible.append((offer["base_price"] + fee, offer["offer"]))
        return min(eligible)[1]

    raise ValueError(f"Unknown solver L{index:02d}")


def _render_record(number: int, record: dict[str, Any]) -> str:
    fields = " | ".join(
        f"{key}={value}" for key, value in record.items() if key != "kind"
    )
    return f"Entry {number:05d} | {record['kind']} | {fields}\n"


def _noise_value(
    key: str, sample: Any, rng: random.Random, reserved: set[str]
) -> Any:
    """Generate a field-compatible distractor without marked fake IDs."""
    if isinstance(sample, int):
        return (rng.randrange(15, 1800) if key in
                ("amount", "base_amount", "base_price") else rng.randrange(1, 65))
    if key in ("state", "status"):
        alternatives = {
            "current": ("current", "previous"),
            "posted": ("posted", "pending", "voided", "cancelled"),
            "pending": ("posted", "pending", "voided", "cancelled"),
            "voided": ("posted", "pending", "voided", "cancelled"),
            "cancelled": ("posted", "pending", "voided", "cancelled"),
            "active": ("active", "withdrawn"),
            "withdrawn": ("active", "withdrawn"),
            "healthy": ("healthy", "degraded"),
            "degraded": ("healthy", "degraded"),
            "HOLD": ("HOLD", "READY"),
            "READY": ("HOLD", "READY"),
        }
        return rng.choice(alternatives.get(sample, (sample,)))
    if key == "decision":
        return rng.choice(("approve", "revoke", "reject"))
    if key == "result":
        return rng.choice(("pass", "fail"))
    if key in ("signed", "approved", "revoked"):
        return rng.choice(("yes", "no"))
    if key == "category":
        return rng.choice(("fee", "credit"))
    if key == "action":
        return rng.choice(("set", "rollback"))
    if key == "claim":
        return rng.choice(("PASS", "FAIL"))
    if key == "finding":
        return rng.choice(("READY", "NOT_READY"))
    if key == "gate" and sample in ("design", "security", "operations"):
        return rng.choice(("design", "security", "operations"))
    if key == "after":
        if sample == "NONE" and rng.randrange(3) == 0:
            return "NONE"
        return ",".join(
            _unrelated_id("TASK", rng, reserved)
            for _ in range(max(1, len(sample.split(","))))
        )
    if key == "config" and sample == "NONE":
        return "NONE" if rng.randrange(2) else _unrelated_id("CFG", rng, reserved)
    if key == "coverage_tier":
        return rng.choice(("gold", "silver", "bronze"))
    match = _ID_PATTERN.fullmatch(sample)
    if match:
        return _unrelated_id(match.group(1), rng, reserved)
    return sample


def _unrelated_id(prefix: str, rng: random.Random, reserved: set[str]) -> str:
    while True:
        value = _id(rng, prefix)
        if value not in reserved:
            return value


def _distractor(
    facts: list[dict[str, Any]], rng: random.Random, reserved: set[str]
) -> dict[str, Any]:
    template = rng.choice(facts)
    row = {
        "kind": template["kind"],
        **{
            key: _noise_value(key, value, rng, reserved)
            for key, value in template.items() if key != "kind"
        },
    }
    if row["kind"] == "CONFIG_EVENT":
        # Preserve the consistency rule for synthetic rollback events.
        row["config"] = (
            "NONE" if row["action"] == "rollback" else
            row["config"] if row["config"] != "NONE" else
            _unrelated_id("CFG", rng, reserved)
        )
    return row


def _render_archive(
    index: int, rng: random.Random, instruction: str,
    facts: list[dict[str, Any]], target_tokens: int
) -> tuple[str, int]:
    header = (
        f"NOEMA synthetic archive L{index:02d}\n"
        "This is a complete, self-contained archive of records. The entry numbers "
        "indicate archival placement, not date, revision order, priority or "
        "a verified relationship. Unrelated entries are intentionally present.\n"
        f"Question: {instruction}\n"
        "Answer with ONLY valid JSON in the shape {\"answer\": value}. "
        "Do not add a prose explanation or markdown fences.\n"
        "BEGIN ARCHIVE\n"
    )
    # Static, offline calibration against the official reference tokenizer.
    # This does not attest a provider's tokenizer or its chat-role overhead.
    target_chars = int(target_tokens * _CHARS_PER_QWEN38_TOKEN[index - 1])
    reserved = {
        token for record in facts for value in record.values()
        if isinstance(value, str)
        for token in value.split(",")
        if _ID_PATTERN.fullmatch(token)
    }
    # Draw unrelated records until the actual archive's character budget is
    # reached. Estimating average row size from a small sample introduced
    # 10%-plus length swings for diverse schemas (notably L04/L14).
    noise_rng = random.Random(f"sample:{index}:{rng.getrandbits(64)}")
    noise = []
    char_count = (
        len(header) + len("END ARCHIVE\n") +
        sum(len(_render_record(1, record)) for record in facts)
    )
    while char_count < target_chars or len(noise) + len(facts) < 12:
        distractor = _distractor(facts, noise_rng, reserved)
        noise.append(distractor)
        char_count += len(_render_record(1, distractor))
    count = len(noise) + len(facts)
    evidence = facts[:]
    rng.shuffle(evidence)
    # Independently sample archive slots. The earlier equal-interval placement
    # disclosed every oracle record's location through public entry counts.
    # Uniform sampling with the per-case PRNG preserves reproducibility.
    positions = dict(zip(rng.sample(range(1, count + 1), len(evidence)), evidence))
    lines = [header]
    unrelated = iter(noise)
    for pos in range(1, count + 1):
        lines.append(_render_record(pos, positions.get(pos) or next(unrelated)))
    lines.append("END ARCHIVE\n")
    return "".join(lines), count


def generate(seed: int) -> list[dict[str, Any]]:
    """Produce exactly L01-L15; same seed gives byte-for-byte stable prompts."""
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer")
    cases = []
    for index, target_tokens in enumerate(_SIZES, 1):
        rng = random.Random(f"NOEMA:L{index:02d}:seed:{seed}")
        instruction, canonical, params = _make_task(index, rng)
        # Pure oracle on the original business facts, before certification.
        original_answer = _solve(index, canonical, params)
        hard_rng = random.Random(f"NOEMA:L{index:02d}:seed:{seed}:integrity-v2")
        facts, proof_cutoff = _hard_evidence(canonical, hard_rng, index=index)
        params = {**params, "proof_cutoff": proof_cutoff}
        instruction += (
            f" INTEGRITY RULE (proof cutoff day {proof_cutoff}): Every business "
            "record contains record=RECxxxxx. It is NOT usable merely because "
            "its business identifiers match: multiple near-identical competing "
            "records may contradict one another. For each candidate, follow "
            "RECORD_DOCKET.record -> docket, DOCKET_SIGNER.docket -> signer, "
            "then examine that signer's SIGNER_EVENT history. INDEPENDENTLY "
            "examine the candidate's RECORD_EVENT history by record ID. "
            "Take the latest event dated on or before the PROOF cutoff in "
            "each history, NOT the newest archive entry or the most recent "
            "future correction. A business record is admissible if and only "
            "if BOTH its signer state is trusted AND its record decision is "
            "accept at that cutoff. All other business records are competing "
            "claims, not evidence. After resolving this two-chain audit for "
            "each relevant business record, apply the original question's "
            "separate business dates, joins, exceptions and tie-breaks. "
            "The two cutoffs have different meanings; do not substitute one "
            "for the other."
        )
        if _solve(index, facts, params) != original_answer:
            raise ValueError(f"L{index:02d} proof-filter oracle disagreement")
        prompt, entries = _render_archive(
            index, rng, instruction, facts, target_tokens
        )
        cases.append({
            "id": f"L{index:02d}",
            "title": _TITLES[index - 1],
            "category": "long_context",
            "difficulty": "hard" if index <= 8 else "expert",
            "version": "1.4",
            "seed": seed,
            "prompt": prompt,
            "max_tokens": 256,
            "timeout": (240 if target_tokens == 8000 else
                        420 if target_tokens == 16000 else
                        720 if target_tokens == 32000 else 1200),
            "metadata": {
                "target_tokens": target_tokens,
                "document_chars": len(prompt),
                "archive_entries": entries,
                "reasoning_pattern": (
                    "two independent temporal proof chains + " + _PATTERNS[index - 1]
                ),
                "response_format": "json_answer",
            },
            "_index": index,
            "_facts": facts,
            "_params": params,
        })
    return cases


def reference(case: dict[str, Any]) -> str:
    """Answer by solving canonical records; never searches the prompt."""
    expected = _solve(case["_index"], case["_facts"], case["_params"])
    return json.dumps({"answer": expected}, sort_keys=True, ensure_ascii=False)


def _score_answer(actual: Any, expected: Any) -> float:
    if type(actual) is type(expected) and actual == expected:
        return 1.0
    if isinstance(expected, list) and isinstance(actual, list):
        if not expected or len(actual) != len(set(map(str, actual))):
            return 0.0
        matched = len({str(x) for x in actual} & {str(x) for x in expected})
        precision = matched / len(actual) if actual else 0.0
        recall = matched / len(expected)
        # The requested alphabetical ordering is part of the expected answer:
        # the same elements in a different order must not earn full credit.
        return (round(0.8 * 2 * precision * recall / (precision + recall), 4)
                if matched else 0.0)
    if isinstance(expected, dict) and isinstance(actual, dict):
        correct = sum(
            k in actual and type(actual[k]) is type(value) and actual[k] == value
            for k, value in expected.items()
        )
        return round(correct / max(len(expected), len(actual)), 4)
    return 0.0


def grade(case: dict[str, Any], response: str) -> dict[str, Any]:
    """Grade an answer objectively; invalid JSON is a format failure."""
    try:
        expected = _solve(case["_index"], case["_facts"], case["_params"])
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        return {
            "score": 0.0, "status": "benchmark_error",
            "details": f"Case oracle unavailable: {type(exc).__name__}",
        }
    if not isinstance(response, str):
        return {
            "score": 0.0, "status": "invalid",
            "details": "Response must be text.",
        }
    candidate = response.strip()
    if candidate.startswith(chr(96) * 3) and candidate.endswith(chr(96) * 3):
        pieces = candidate.split("\n")
        if len(pieces) >= 3:
            candidate = "\n".join(pieces[1:-1]).strip()
    try:
        parsed = json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        return {
            "score": 0.0, "status": "invalid",
            "details": "Expected a valid JSON object with an answer field.",
        }
    if not isinstance(parsed, dict) or "answer" not in parsed:
        return {
            "score": 0.0, "status": "invalid",
            "details": "JSON object must contain answer.",
        }
    score = _score_answer(parsed["answer"], expected)
    if set(parsed) != {"answer"}:
        score = min(score, 0.5)
    return {
        "score": score, "status": "graded",
        "details": (
            "Exact objective answer." if score == 1.0 else
            "Answer differs from the structured-document oracle."
        ),
    }
