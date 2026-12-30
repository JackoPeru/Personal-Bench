"""NOEMA L01–L15 v4.0: independent PUBLIC-ONLY expert dossier checks.

This module deliberately never calls or imports the private _solve,
_verified_records, _v3_apply_rules, _facts or _params when constructing an
answer. It independently interprets the archive's three temporal gates and
the fifteen domain problems. It never runs model code, network or GPU tasks.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re

import pytest

from backend.core.catalog import public_case
from benchmark import long_context as lc


SEEDS = (0, 42, 100, 2027, 99173)
TIERS = (8000,) * 4 + (16000,) * 4 + (32000,) * 4 + (64000,) * 3
OFFICIAL_BASE_SHA = (
    "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
)
REFERENCE_TOKENIZER = (
    Path(__file__).resolve().parents[2]
    / ".validation" / "acceptance-recovery"
    / "tokenizer-qwen38" / "tokenizer.json"
)
PROVENANCE_KINDS = {
    "RECORD_DOCKET", "DOCKET_SIGNER", "SIGNER_EVENT", "RECORD_EVENT",
}


def archive_rows(prompt: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for line in prompt.splitlines():
        if not line.startswith("Entry "):
            continue
        pieces = line.split(" | ")
        assert len(pieces) >= 3, line
        row = {"kind": pieces[1]}
        for piece in pieces[2:]:
            name, separator, value = piece.partition("=")
            assert separator and name not in row, piece
            row[name] = value
        rows.append(row)
    return rows


def question_text(prompt: str) -> str:
    return prompt.split("Question: ", 1)[1].split("\nAnswer with ONLY", 1)[0]


def capture(expression: str, text: str) -> str:
    match = re.search(expression, text)
    assert match, (expression, text[:450])
    return match.group(1)


def matching(rows: list[dict[str, str]], kind: str, **fields: str):
    return [
        row for row in rows if row["kind"] == kind and
        all(row.get(key) == value for key, value in fields.items())
    ]


def exactly_one(rows: list[dict[str, str]], kind: str, **fields: str):
    choices = matching(rows, kind, **fields)
    assert len(choices) == 1, (kind, fields, len(choices))
    return choices[0]


def temporal_index(
    rows: list[dict[str, str]], kind: str, key: str, cutoff: int,
) -> dict[str, dict[str, str]]:
    """Latest as-of per identity, independent of record and archive order."""
    final = {}
    for row in rows:
        if row["kind"] != kind or int(row["day"]) > cutoff:
            continue
        identity = row[key]
        if identity not in final or int(row["day"]) > int(final[identity]["day"]):
            final[identity] = row
    return final


def authenticated_business_rows(prompt: str) -> tuple[list[dict[str, str]], int]:
    """Validate the original two independent signer+record proof paths."""
    raw = archive_rows(prompt)
    cutoff = int(capture(r"INTEGRITY RULE \(proof cutoff day (\d+)\)", prompt))
    document_for_record = {
        item["record"]: item["docket"]
        for item in matching(raw, "RECORD_DOCKET")
    }
    signer_for_document = {
        item["docket"]: item["signer"]
        for item in matching(raw, "DOCKET_SIGNER")
    }
    signer_events = temporal_index(raw, "SIGNER_EVENT", "signer", cutoff)
    record_events = temporal_index(raw, "RECORD_EVENT", "record", cutoff)
    eligible = []
    for item in raw:
        if item["kind"] in PROVENANCE_KINDS or item["kind"].startswith(("V3_", "V4_")):
            continue
        identity = item.get("record")
        signer = signer_for_document.get(document_for_record.get(identity))
        status = signer_events.get(signer, {}).get("state")
        review = record_events.get(identity, {}).get("decision")
        if status == "trusted" and review == "accept":
            eligible.append({
                field: value for field, value in item.items()
                if field != "record"
            })
    return eligible, cutoff


def independent_amendments(
    prompt: str, business: list[dict[str, str]], *,
    ignore_authority: bool = False,
    ignore_review: bool = False,
    ignore_future: bool = False,
    exclude_rule: str = "",
) -> tuple[list[dict[str, str]], list[str]]:
    """Apply public revisions through rule→file→authority and review histories."""
    records = archive_rows(prompt)
    scope = capture(r"V3 RULE DISPUTE \(scope (SCOPE\d+)", prompt)
    cutoff = int(capture(r"amendment cutoff day (\d+)\)", prompt))
    eligible_cutoff = 1_000_000 if ignore_future else cutoff
    destinations = {
        r["rule"]: r["v3_row"] for r in matching(records, "V3_RULE_TARGET")
    }
    files = {r["rule"]: r["file"] for r in matching(records, "V3_RULE_FILE")}
    authorities = {
        r["file"]: r["authority"] for r in matching(records, "V3_FILE_AUTHORITY")
    }
    authority_history = temporal_index(
        records, "V3_AUTHORITY_EVENT", "authority", eligible_cutoff,
    )
    review_history = temporal_index(
        records, "V3_RULE_REVIEW", "rule", eligible_cutoff,
    )
    mutable = [dict(row) for row in business]
    by_identity = {row["v3_row"]: row for row in mutable}
    assert len(by_identity) == len(mutable)
    selected = []
    for candidate in matching(records, "V3_RULE", scope=scope):
        if candidate["rule"] == exclude_rule:
            continue
        if int(candidate["day"]) > eligible_cutoff:
            continue
        issuer = authorities.get(files.get(candidate["rule"]))
        active = authority_history.get(issuer, {}).get("state") == "active"
        approved = review_history.get(candidate["rule"], {}).get("decision") == "approve"
        if (active or ignore_authority) and (approved or ignore_review):
            selected.append(candidate)
    selected.sort(key=lambda row: (int(row["day"]), row["rule"]))
    applied = []
    for revision in selected:
        row_id = destinations.get(revision["rule"])
        if row_id not in by_identity:
            raise ValueError("Amendment references an unknown verified record")
        row = by_identity[row_id]
        field = revision["field"]
        if field not in row:
            raise ValueError("Amendment changes a nonexistent business field")
        # All public archive fields are represented as strings. Numeric
        # coercion happens when the independently solved business task uses it.
        row[field] = revision["replacement"]
        applied.append(revision["rule"])
    return mutable, applied


def public_business_answer(index: int, question: str,
                           rows: list[dict[str, str]]):
    """Original domain calculations reimplemented without private solver use."""
    if index == 1:
        unit = capture(r"For unit (U\d+)", question)
        rack = exactly_one(rows, "INSTALL", unit=unit)["rack"]
        site = exactly_one(rows, "RACK_SITE", rack=rack)["site"]
        return {
            "team": exactly_one(rows, "SITE_TEAM", site=site)["support_team"],
            "tier": exactly_one(rows, "SERVICE", unit=unit)["coverage_tier"],
        }

    if index == 2:
        service = capture(r"For service (SERVICE\d+)", question)
        cutoff = int(capture(r"end of day (\d+)", question))
        history = sorted(
            [row for row in matching(rows, "CONFIG_EVENT", service=service)
             if int(row["day"]) <= cutoff],
            key=lambda row: int(row["day"]),
        )
        deployments: list[str] = []
        for event in history:
            if event["action"] == "set":
                deployments.append(event["config"])
            elif event["action"] == "rollback":
                deployments.pop()
            else:
                raise ValueError("Invalid configuration action")
        return deployments[-1]

    if index == 3:
        program = capture(r"program (P\d+)", question)
        cutoff = int(capture(r"end of day (\d+)", question))
        endorsed = {
            row["revision"] for row in matching(rows, "ENDORSEMENT", program=program)
            if row["signed"] == "yes"
        }
        admissible = [
            row for row in matching(rows, "POLICY", program=program)
            if row["revision"] in endorsed and row["state"] == "active"
            and int(row["effective_day"]) <= cutoff
        ]
        return int(max(admissible, key=lambda r: int(r["revision"]))["limit"])

    if index == 4:
        document = capture(r"document (DOC\d+)", question)
        cutoff = int(capture(r"at day (\d+)", question))
        priorities = {
            r["source"]: int(r["rank"]) for r in matching(rows, "AUTHORITY")
        }
        permitted = {
            r["source"] for r in matching(rows, "SOURCE_STATUS")
            if r["status"] == "active"
        }
        claims = [
            r for r in matching(rows, "ASSERTION", document=document)
            if r["signed"] == "yes" and r["source"] in permitted
            and int(r["day"]) <= cutoff
        ]
        return max(
            claims, key=lambda r: (priorities[r["source"]], int(r["day"]))
        )["claim"]

    if index == 5:
        project = capture(r"For project (PROJECT\d+)", question)
        plan = exactly_one(rows, "PROJECT_PLAN", project=project)["plan"]
        gate = exactly_one(rows, "PLAN_GATE", plan=plan)["gate"]
        approvals = [
            r for r in matching(rows, "CERTIFICATE", gate=gate)
            if r["signed"] == "yes"
        ]
        return approvals[0]["validator"] if len(approvals) == 1 else "INSUFFICIENT_DATA"

    if index == 6:
        invoice = capture(r"invoice (INV\d+)", question)
        total = int(exactly_one(rows, "INVOICE", invoice=invoice)["base_amount"])
        postings = {
            r["transaction"]: r["state"] for r in matching(rows, "POSTING")
        }
        for row in rows:
            if row.get("invoice") != invoice:
                continue
            if postings.get(row.get("transaction")) != "posted":
                continue
            if row["kind"] == "PAYMENT":
                total -= int(row["amount"])
            elif row["kind"] == "ADJUSTMENT":
                sign = 1 if row["category"] == "fee" else -1
                total += sign * int(row["amount"])
        return total

    if index == 7:
        incident = capture(r"incident (INC\d+)", question)
        cutoff = int(capture(r"end of day (\d+)", question))
        latest = temporal_index(
            matching(rows, "INCIDENT_EVENT", incident=incident),
            "INCIDENT_EVENT", "service", cutoff,
        )
        return sorted(name for name, event in latest.items()
                      if event["state"] == "degraded")

    if index == 8:
        plan = capture(r"contract (PLAN\d+)", question)
        region = capture(r"region (REG\d+)", question)
        cutoff = int(capture(r"end of day (\d+)", question))
        base = int(exactly_one(
            rows, "CONTRACT", plan=plan, region=region,
        )["response_days"])
        latest = temporal_index(rows, "EXCEPTION_REVIEW", "exception", cutoff)
        applicable = [
            r for r in matching(rows, "EXCEPTION", plan=plan, region=region)
            if int(r["start"]) <= cutoff <= int(r["end"])
            and latest.get(r["exception"], {}).get("decision") == "approve"
        ]
        return (int(max(applicable, key=lambda r: int(r["start"]))["response_days"])
                if applicable else base)

    if index == 9:
        device = capture(r"device (DEV\d+)", question)
        rack = exactly_one(rows, "DEVICE_RACK", device=device)["rack"]
        facility = exactly_one(rows, "RACK_FACILITY", rack=rack)["facility"]
        territory = exactly_one(
            rows, "FACILITY_TERRITORY", facility=facility,
        )["territory"]
        return exactly_one(rows, "TERRITORY_CUSTODIAN", territory=territory)["custodian"]

    if index == 10:
        program = capture(r"program (PIPE\d+)", question)
        terminal = capture(r"terminal task (TASK\d+)", question)
        jobs = {
            r["code"]: r for r in matching(rows, "TASK", program=program)
        }
        memo: dict[str, int] = {}
        visiting = set()

        def finish(task: str) -> int:
            if task in memo:
                return memo[task]
            if task in visiting:
                raise ValueError("Dependency cycle")
            visiting.add(task)
            node = jobs[task]
            prereqs = [] if node["after"] == "NONE" else node["after"].split(",")
            memo[task] = int(node["duration"]) + max(
                (finish(prereq) for prereq in prereqs), default=0
            )
            visiting.remove(task)
            return memo[task]

        return "D%02d" % finish(terminal)

    if index == 11:
        batch = capture(r"batch (BATCH\d+)", question)
        cutoff = int(capture(r"end of day (\d+)", question))
        members = [
            r["account"] for r in matching(rows, "BATCH_MEMBER", batch=batch)
        ]
        field = temporal_index(rows, "FIELD_CHECK", "account", cutoff)
        office = temporal_index(rows, "OFFICE_CHECK", "account", cutoff)
        return sorted(account for account in members
                      if field[account]["state"] != office[account]["state"])

    if index == 12:
        program = capture(r"program (BUILDSET\d+)", question)
        cutoff = int(capture(r"end of day (\d+)", question))
        builds = [r["build"] for r in matching(rows, "BUILD", program=program)]
        latest = {}
        for row in matching(rows, "SIGNOFF"):
            if int(row["day"]) > cutoff:
                continue
            pair = (row["build"], row["gate"])
            if pair not in latest or int(row["day"]) > int(latest[pair]["day"]):
                latest[pair] = row
        return sorted(build for build in builds if all(
            latest[(build, gate)]["decision"] == "approve"
            for gate in ("design", "security", "operations")
        ))

    if index == 13:
        parcel = capture(r"parcel (PARCEL\d+)", question)
        cutoff = int(capture(r"end of day (\d+)", question))
        location = exactly_one(rows, "PARCEL_ORIGIN", parcel=parcel)["hub"]
        arrivals = {r["leg"]: r for r in matching(rows, "ARRIVAL")}
        moves = sorted(
            [r for r in matching(rows, "TRANSFER", parcel=parcel)
             if int(r["day"]) <= cutoff and r["state"] == "posted"],
            key=lambda r: int(r["day"]),
        )
        for move in moves:
            arrival = arrivals.get(move["leg"])
            if (move["source"] == location and arrival is not None and
                    arrival["confirmed"] == "yes"):
                location = arrival["destination"]
        return location

    if index == 14:
        unit = capture(r"For unit (UNIT\d+)", question)
        cutoff = int(capture(r"as of day (\d+)", question))
        priority = {
            r["issuer"]: int(r["priority"]) for r in matching(rows, "ISSUER_RANK")
        }
        active = {
            r["issuer"] for r in matching(rows, "ISSUER_STATUS")
            if r["state"] == "active"
        }
        eligible = [
            r for r in matching(rows, "ATTESTATION", unit=unit)
            if r["issuer"] in active and r["signed"] == "yes" and
            r["revoked"] == "no" and
            int(r["day"]) <= cutoff <= int(r["expiry"])
        ]
        return max(
            eligible, key=lambda r: (priority[r["issuer"]], int(r["day"]))
        )["finding"]

    if index == 15:
        program = capture(r"procurement (PROC\d+)", question)
        cutoff = int(capture(r"on day (\d+)", question))
        demand = int(capture(r"Demand is (\d+)", question))
        eligible = []
        for offer in matching(rows, "OFFER", program=program):
            identifier = offer["offer"]
            capacity = int(exactly_one(rows, "CAPACITY", offer=identifier)["units"])
            clearance = exactly_one(rows, "CLEARANCE", offer=identifier)["result"]
            availability = exactly_one(rows, "AVAILABILITY", offer=identifier)
            handling = int(exactly_one(rows, "HANDLING", offer=identifier)["fee"])
            if (capacity >= demand and clearance == "pass" and
                    int(availability["start"]) <= cutoff <= int(availability["end"])):
                eligible.append((int(offer["base_price"]) + handling, identifier))
        return min(eligible)[1]

    raise AssertionError("Unknown L case")


def independent_rank(index, answer, rows, original, question):
    """Public selection criteria, independently evaluated from archive strings."""
    if index == 1:
        return (("gold", "silver", "bronze").index(answer["tier"]),)
    if index == 2:
        cutoff = int(capture(r"end of day (\d+)", question))
        service = capture(r"For service (SERVICE\d+)", question)
        depth = sum(1 if r["action"] == "set" else -1
                    for r in matching(rows, "CONFIG_EVENT", service=service)
                    if int(r["day"]) <= cutoff)
        return (-depth,)
    if index in (4, 14):
        if index == 4:
            doc = capture(r"document (DOC\d+)", question)
            cutoff = int(capture(r"at day (\d+)", question))
            ranks = {r["source"]: int(r["rank"]) for r in matching(rows, "AUTHORITY")}
            active = {r["source"] for r in matching(rows, "SOURCE_STATUS")
                      if r["status"] == "active"}
            options = [(ranks[r["source"]], int(r["day"]))
                       for r in matching(rows, "ASSERTION", document=doc)
                       if r["signed"] == "yes" and r["source"] in active
                       and int(r["day"]) <= cutoff]
        else:
            unit = capture(r"For unit (UNIT\d+)", question)
            cutoff = int(capture(r"as of day (\d+)", question))
            ranks = {r["issuer"]: int(r["priority"]) for r in matching(rows, "ISSUER_RANK")}
            active = {r["issuer"] for r in matching(rows, "ISSUER_STATUS")
                      if r["state"] == "active"}
            options = [(ranks[r["issuer"]], int(r["day"]))
                       for r in matching(rows, "ATTESTATION", unit=unit)
                       if r["issuer"] in active and r["signed"] == "yes" and
                       r["revoked"] == "no" and int(r["day"]) <= cutoff <= int(r["expiry"])]
        return tuple(-n for n in max(options))
    if index == 5:
        return (int(answer == "INSUFFICIENT_DATA"),)
    if index == 6:
        return (abs(answer),)
    if index in (7, 11):
        return (len(answer),)
    if index == 9:
        fields = {"DEVICE_RACK": "rack", "RACK_FACILITY": "facility",
                  "FACILITY_TERRITORY": "territory",
                  "TERRITORY_CUSTODIAN": "custodian"}
        old = {r["v3_row"]: r for r in original}
        return (sum(r[fields[r["kind"]]] != old[r["v3_row"]][fields[r["kind"]]]
                    for r in rows if r["kind"] in fields),)
    if index == 10:
        return (int(answer[1:]),)
    if index == 12:
        return (-len(answer),)
    if index == 13:
        parcel = capture(r"parcel (PARCEL\d+)", question)
        cutoff = int(capture(r"end of day (\d+)", question))
        place = exactly_one(rows, "PARCEL_ORIGIN", parcel=parcel)["hub"]
        arrivals = {r["leg"]: r for r in matching(rows, "ARRIVAL")}
        count = 0
        for move in sorted(matching(rows, "TRANSFER", parcel=parcel), key=lambda r: int(r["day"])):
            arrival = arrivals.get(move["leg"])
            if (move["state"] == "posted" and int(move["day"]) <= cutoff and
                    move["source"] == place and arrival and arrival["confirmed"] == "yes"):
                place = arrival["destination"]
                count += 1
        return (-count,)
    if index == 15:
        return (int(exactly_one(rows, "OFFER", offer=answer)["base_price"]) +
                int(exactly_one(rows, "HANDLING", offer=answer)["fee"]),)
    return (answer,)


def independent_replay(prompt, business, applied, index, *, static=False, reverse=False, reset_fork=False):
    raw = archive_rows(prompt)
    scope = capture(r"V4 COUNTERFACTUAL REPLAY \(scope (REPLAY\d+)\)", prompt)
    rules = {r["rule"]: r for r in matching(raw, "V3_RULE") if r["rule"] in applied}
    targets = {r["rule"]: r["v3_row"] for r in matching(raw, "V3_RULE_TARGET")}
    original = {r["v3_row"]: r for r in business}
    results, traces, rankings = {}, {}, []
    fork = "Then evaluate contingency C." in prompt
    parent = None
    snapshots = {}
    for plan in ("A", "B", "C") if fork else ("A", "B"):
        if plan == "C":
            parent = min(rankings)[1]
        opening = snapshots[parent] if plan == "C" and not reset_fork else original
        state = {k: dict(v) for k, v in opening.items()}
        grouped = {}
        for step in matching(raw, "V4_STEP", scope=scope, plan=plan, state="posted"):
            grouped.setdefault(int(step["step"]), []).append(step)
        chosen = {}
        for step in sorted(grouped, reverse=reverse):
            chosen[step] = None
            for entry in sorted(grouped[step], key=lambda r: int(r["revision"]), reverse=True):
                if entry["rule"] not in rules:
                    continue
                source = original if static else state
                equal = source[entry["guard_row"]][entry["guard_field"]] == entry["guard_value"]
                if equal != (entry["relation"] == "eq"):
                    continue
                rule = rules[entry["rule"]]
                target, field = targets[entry["rule"]], rule["field"]
                state[target][field] = (rule["replacement"] if entry["action"] == "apply"
                                        else original[target][field])
                chosen[step] = [entry["rule"], entry["action"]]
                break
        traces[plan] = [chosen[step] for step in sorted(chosen)]
        snapshots[plan] = state
        rows = list(state.values())
        try:
            if index == 2 and any(
                (r["action"] == "set") == (r["config"] == "NONE")
                for r in matching(rows, "CONFIG_EVENT")
            ):
                raise ValueError("Invalid configuration event")
            answer = public_business_answer(index, question_text(prompt), rows)
            rank = independent_rank(index, answer, rows, business, question_text(prompt))
        except (ValueError, KeyError, IndexError, AssertionError):
            results[plan] = "INVALID"
            continue
        results[plan] = answer
        rankings.append((rank, plan))
    if not rankings:
        raise ValueError("No valid plan")
    result = {"plans": results, "traces": traces, "winner": min(rankings)[1]}
    if fork:
        result["parent"] = parent
    return result


def independent_answer(
    prompt: str, *, omit_rule: str = "",
    ignore_authority: bool = False,
    ignore_review: bool = False,
    ignore_future: bool = False,
    apply_v3: bool = True,
) -> tuple[object, list[str]]:
    business, _ = authenticated_business_rows(prompt)
    applied = []
    if apply_v3:
        amended, applied = independent_amendments(
            prompt, business,
            ignore_authority=ignore_authority,
            ignore_review=ignore_review,
            ignore_future=ignore_future,
            exclude_rule=omit_rule,
        )
    index = int(capture(r"NOEMA synthetic archive L(\d+)", prompt))
    if apply_v3 and "V4 COUNTERFACTUAL REPLAY" in prompt:
        return independent_replay(prompt, business, applied, index), applied
    if apply_v3:
        business = amended
    return public_business_answer(index, question_text(prompt), business), applied


@lru_cache(maxsize=1)
def official_reference_tokenizer():
    if not REFERENCE_TOKENIZER.is_file():
        pytest.skip("Optional public Qwen tokenizer not available locally")
    tokenizers = pytest.importorskip("tokenizers")
    assert sha256(REFERENCE_TOKENIZER.read_bytes()).hexdigest() == OFFICIAL_BASE_SHA
    return tokenizers.Tokenizer.from_file(str(REFERENCE_TOKENIZER))


@pytest.mark.parametrize("seed", SEEDS)
def test_all_fifteen_expert_answers_derive_from_public_evidence(seed: int):
    cases = lc.generate(seed)
    assert len(cases) == 15
    assert [case["id"] for case in cases] == [
        "L%02d" % index for index in range(1, 16)
    ]
    for index, case in enumerate(cases):
        publicly_visible = public_case(case)
        prompt = publicly_visible["prompt"]
        assert publicly_visible["version"] == "4.0"
        assert publicly_visible["difficulty"] == "expert"
        assert publicly_visible["metadata"]["target_tokens"] == TIERS[index]
        assert publicly_visible["metadata"]["document_chars"] == len(prompt)
        assert all(not name.startswith("_") for name in publicly_visible)
        assert "_facts" not in prompt and "_params" not in prompt
        assert all(marker in prompt for marker in
                   ("INTEGRITY RULE", "V3 RULE DISPUTE", "V4 COUNTERFACTUAL REPLAY"))
        assert not any(marker in prompt for marker in (
            "_solve(", "EXPECTED_ANSWER=", "ORACLE_ANSWER=", "ANSWER_IS:",
        ))
        assert lc.reference(case) not in prompt

        independently_derived, applied = independent_answer(prompt)
        expected = json.loads(lc.reference(case))["answer"]
        assert independently_derived == expected, (
            seed, case["id"], independently_derived, expected,
        )
        assert len(applied) >= 2, (seed, case["id"], applied)
        assert len(applied) == len(set(applied))
        assert lc.grade(case, json.dumps({"answer": independently_derived}))["score"] == 1.0
        assert lc.grade(case, "invalid JSON")["status"] == "invalid"
        original_without_amendments, _ = independent_answer(prompt, apply_v3=False)
        assert any(answer != original_without_amendments
                   for answer in independently_derived["plans"].values()), (
            seed, case["id"], "Amendments did not affect actual answer"
        )


@pytest.mark.parametrize("seed", SEEDS)
def test_approved_amendments_affect_counterfactual_results(seed: int):
    """Every approved amendment changes the full-application business result."""
    for case in lc.generate(seed):
        prompt = case["prompt"]
        expected, amendments = independent_answer(prompt)
        index = int(case["id"][1:])
        original, _ = authenticated_business_rows(prompt)
        full_rows, _ = independent_amendments(prompt, original)
        full_answer = public_business_answer(index, question_text(prompt), full_rows)
        affected = 0
        for rule in amendments:
            reduced, _ = independent_amendments(prompt, original, exclude_rule=rule)
            try:
                reduced_answer = public_business_answer(index, question_text(prompt), reduced)
            except (AssertionError, ValueError, KeyError, IndexError):
                pass
            else:
                assert reduced_answer != full_answer, (seed, case["id"], rule)
            try:
                without, _ = independent_answer(prompt, omit_rule=rule)
            except (AssertionError, ValueError, KeyError, IndexError):
                # Some legitimate dependent joins become unresolvable when a
                # required amendment is withheld. That is a stronger causal
                # failure, not an equal answer.
                affected += 1
                continue
            affected += without != expected
        assert affected > 0, (seed, case["id"], "No amendment affected either plan")


@pytest.mark.parametrize("seed", SEEDS)
def test_two_distinct_authority_checks_and_timed_revocations(seed: int):
    for case in lc.generate(seed):
        raw = archive_rows(case["prompt"])
        scope = capture(r"V3 RULE DISPUTE \(scope (SCOPE\d+)", case["prompt"])
        cutoff = int(capture(r"amendment cutoff day (\d+)\)", case["prompt"]))
        proof = int(capture(
            r"INTEGRITY RULE \(proof cutoff day (\d+)\)", case["prompt"],
        ))
        assert 36 <= proof <= 70 and 36 <= cutoff <= 70
        rules = matching(raw, "V3_RULE", scope=scope)
        assert len(rules) >= 4
        assert len({r["rule"] for r in rules}) == len(rules)
        linked = {r["rule"] for r in matching(raw, "V3_RULE_TARGET")}
        file_links = {r["rule"] for r in matching(raw, "V3_RULE_FILE")}
        for rule in rules:
            assert rule["rule"] in linked and rule["rule"] in file_links
        for kind in ("V3_AUTHORITY_EVENT", "V3_RULE_REVIEW",
                     "SIGNER_EVENT", "RECORD_EVENT"):
            assert any(r["kind"] == kind and int(r["day"]) <=
                       (cutoff if kind.startswith("V3_") else proof)
                       for r in raw)
            assert any(r["kind"] == kind and int(r["day"]) >
                       (cutoff if kind.startswith("V3_") else proof)
                       for r in raw)
        verified, _ = authenticated_business_rows(case["prompt"])
        amended, valid = independent_amendments(case["prompt"], verified)
        assert len(amended) == len(verified)
        assert len(valid) >= 2
        assert len(valid) < len(rules), (seed, case["id"], "No competing false rules")
        assert all("v3_row" in row for row in amended)


@pytest.mark.parametrize("seed", SEEDS)
def test_public_seed_reproducibility_and_graded_response_shape(seed: int):
    first = lc.generate(seed)
    repeated = lc.generate(seed)
    assert [public_case(c) for c in first] == [
        public_case(c) for c in repeated
    ]
    expected_types = (
        dict, str, int, str, str, int, list, int,
        str, str, list, list, str, str, str,
    )
    for case, expected_type in zip(first, expected_types):
        result, _ = independent_answer(case["prompt"])
        assert set(result["plans"]) == {"A", "B"} and result["winner"] in ("A", "B")
        assert all(type(v) is expected_type or v == "INVALID"
                   for v in result["plans"].values())
        assert result["traces"]["A"] != result["traces"]["B"]
        assert lc.grade(case, lc.reference(case))["score"] == 1
        assert lc.grade(case, '{"answer": "unrelated"}')["score"] < 1
        assert lc.grade(case, json.dumps({
            "answer": result, "leaked_expected": result
        }))["score"] < 1


@pytest.mark.parametrize("seed", SEEDS)
def test_nominal_official_base_tokenizer_bands_without_serving_claim(seed: int):
    """This uses ONLY the cached public tokenizer.json, never a server model."""
    tokenizer = official_reference_tokenizer()
    for case, nominal in zip(lc.generate(seed), TIERS):
        raw_count = len(tokenizer.encode(
            case["prompt"], add_special_tokens=False,
        ).ids)
        assert 0.9 * nominal <= raw_count <= 1.1 * nominal, (
            seed, case["id"], nominal, raw_count,
        )


def test_no_private_oracle_is_required_for_public_reconstruction(monkeypatch):
    """Ensure the independently implemented solver never calls private _solve."""
    cases = lc.generate(100)
    expected = {
        case["id"]: json.loads(lc.reference(case))["answer"]
        for case in cases
    }

    def fail_if_private_solver_called(*args, **kwargs):
        raise AssertionError("Private NOEMA oracle must not be consulted")

    monkeypatch.setattr(lc, "_solve", fail_if_private_solver_called)
    for case in cases:
        visible = public_case(case)
        derived, _ = independent_answer(visible["prompt"])
        assert derived == expected[case["id"]]


def test_naive_authority_and_temporal_ablation_have_measurable_failures():
    """Simple flawed algorithms, NOT a real local 27B inference benchmark."""
    guesses = Counter()
    examined = 0
    for seed in SEEDS:
        for case in lc.generate(seed):
            prompt = case["prompt"]
            expected, _ = independent_answer(prompt)
            examined += 1
            for mode in ("ignore_authority", "ignore_review", "ignore_future"):
                try:
                    guessed, _ = independent_answer(prompt, **{mode: True})
                except (KeyError, ValueError, AssertionError, IndexError):
                    guessed = object()
                guesses[mode] += guessed == expected
    assert examined == len(SEEDS) * 15
    assert all(guesses[mode] < examined for mode in
               ("ignore_authority", "ignore_review", "ignore_future")), guesses


def test_v4_replay_requires_current_state_and_step_order():
    failures = Counter()
    winners = Counter()
    agreements = Counter()
    for seed in SEEDS:
        for case in lc.generate(seed):
            prompt = case["prompt"]
            original, applied = authenticated_business_rows(prompt)[0], None
            _, applied = independent_amendments(prompt, original)
            index = int(case["id"][1:])
            expected = json.loads(lc.reference(case))["answer"]
            winners[(index, expected["winner"])] += 1
            for mode in ("static", "reverse"):
                try:
                    guess = independent_replay(prompt, original, applied, index, **{mode: True})
                except (KeyError, ValueError, AssertionError, IndexError):
                    guess = None
                # The business outcomes must depend on current state and order
                # even if traces are omitted from this comparison.
                failures[mode] += (guess is None or guess["plans"] != expected["plans"] or
                                   guess["winner"] != expected["winner"])
    assert failures["static"] >= 40 and failures["reverse"] >= 40, failures
    for seed in range(101):
        for case in lc.generate(seed):
            result = json.loads(lc.reference(case))["answer"]
            index = int(case["id"][1:])
            winners[(index, result["winner"])] += 1
            agreements[(index, result["plans"]["A"] == result["plans"]["B"])] += 1
            assert result["traces"]["A"] != result["traces"]["B"]
        if (all(winners[(i, "A")] and winners[(i, "B")] for i in range(1, 16)) and
                all(agreements[(i, same)] for i in (4, 14) for same in (False, True))):
            break
    assert all(winners[(i, "A")] and winners[(i, "B")] for i in range(1, 16)), winners
    assert all(agreements[(i, same)] for i in (4, 14) for same in (False, True)), agreements


def test_trace_scoring_rejects_copied_branches():
    cases = lc.generate(42)
    for index in (7, 11, 12):
        case = cases[index - 1]
        result = json.loads(lc.reference(case))["answer"]
        assert result["plans"]["A"] != result["plans"]["B"]
        for plan in ("A", "B"):
            copied = {"plans": dict.fromkeys(("A", "B"), result["plans"][plan]),
                      "traces": dict.fromkeys(("A", "B"), result["traces"][plan]),
                      "winner": result["winner"]}
            assert lc.grade(case, json.dumps({"answer": copied}))["score"] <= 0.6

    case = cases[0]
    result = json.loads(lc.reference(case))["answer"]
    assert lc.grade(case, json.dumps({"answer": {**result, "traces": {"A": [], "B": []}}}))["score"] == 0.6
    wrong_plans = {"A": "wrong", "B": "wrong"}
    assert lc.grade(case, json.dumps({"answer": {**result, "plans": wrong_plans}}))["score"] == 0.6
    without_traces = {k: v for k, v in result.items() if k != "traces"}
    assert lc.grade(case, json.dumps({"answer": without_traces}))["score"] == 0


def test_invalid_plan_keeps_trace_and_unmatched_step_is_null():
    # Extend a public L02 case with an invalid final configuration. The same
    # rows are added to its structured input for the production oracle.
    case = lc.generate(42)[1]
    prompt = case["prompt"]
    raw = archive_rows(prompt)
    _, applied = independent_answer(prompt)
    scope = capture(r"V4 COUNTERFACTUAL REPLAY \(scope (REPLAY\d+)\)", prompt)
    rules = {r["field"]: r["rule"] for r in matching(raw, "V3_RULE")
             if r["rule"] in applied}
    targets = {r["rule"]: r["v3_row"] for r in matching(raw, "V3_RULE_TARGET")}
    action, config = rules["action"], rules["config"]
    common = {"kind": "V4_STEP", "scope": scope, "plan": "A", "state": "posted",
              "guard_row": targets[action], "guard_field": "action", "revision": 1}
    extra = [
        {**common, "step": 100, "guard_value": "__absent__", "relation": "ne",
         "rule": action, "action": "restore"},
        {**common, "step": 101, "guard_value": "__absent__", "relation": "ne",
         "rule": config, "action": "apply"},
        {**common, "step": 102, "guard_value": "__absent__", "relation": "eq",
         "rule": config, "action": "apply"},
    ]
    lines = ["Entry %05d | V4_STEP | %s\n" % (99990+i, " | ".join(
        f"{k}={v}" for k, v in row.items() if k != "kind"
    )) for i, row in enumerate(extra)]
    extended = {**case, "prompt": prompt.replace("END ARCHIVE\n", "".join(lines) + "END ARCHIVE\n"),
                "_facts": [*case["_facts"], *extra]}
    independently_solved, _ = independent_answer(extended["prompt"])
    assert independently_solved["plans"]["A"] == "INVALID"
    assert independently_solved["traces"]["A"][-3:] == [[action, "restore"], [config, "apply"], None]
    assert json.loads(lc.reference(extended))["answer"] == independently_solved
    assert lc.grade(extended, json.dumps({"answer": independently_solved}))["score"] == 1


def test_strict_json_and_nested_numeric_types():
    case = lc.generate(42)[0]
    answer = json.loads(lc.reference(case))["answer"]
    answer["plans"]["A"]["tier"] = True
    response = json.dumps({"answer": answer})
    assert lc.grade(case, response)["score"] < 1
    assert lc.grade(case, '{"answer":1,"answer":1}')["status"] == "invalid"
    assert lc.grade(case, '{"answer":NaN}')["status"] == "invalid"
    assert lc.grade(case, "```json\n{}\n```")["status"] == "invalid"
    assert lc._score_answer({"plans": {"A": 1.0, "B": 2}, "winner": "A"},
                            {"plans": {"A": 1, "B": 2}, "winner": "A"}) < 1

