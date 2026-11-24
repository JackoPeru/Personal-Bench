"""Independent, CPU-only contract checks for NOEMA long-context test cases.

The visible-document solver deliberately avoids long_context._solve, _params,
and _facts. A valid answer must be reconstructible from the public prompt.
"""

from __future__ import annotations

import json
import re

import pytest

from backend.core.catalog import public_case
from benchmark import long_context as lc


SEEDS = (0, 1, 2, 3, 10, 42, 100, 2026, 9013, 14459, 17166, 18090, 18667, 99999)


def _records(prompt: str) -> list[dict[str, str]]:
    result = []
    for line in prompt.splitlines():
        if not line.startswith("Entry "):
            continue
        fields = line.split(" | ")
        result.append({
            "kind": fields[1],
            **dict(field.split("=", 1) for field in fields[2:]),
        })
    return result


def _question(prompt: str) -> str:
    return prompt.split("Question: ", 1)[1].split("\nAnswer with ONLY", 1)[0]


def _match(pattern: str, question: str) -> str:
    value = re.search(pattern, question)
    assert value is not None, (pattern, question)
    return value.group(1)


def _rows(records: list[dict[str, str]], kind: str, **fields: str) -> list[dict[str, str]]:
    return [
        record for record in records
        if record["kind"] == kind and all(record.get(k) == v for k, v in fields.items())
    ]


def _one(records: list[dict[str, str]], kind: str, **fields: str) -> dict[str, str]:
    matches = _rows(records, kind, **fields)
    assert len(matches) == 1, (kind, fields, len(matches))
    return matches[0]


def _first_unverified(
    records: list[dict[str, str]], kind: str, **fields: str,
) -> dict[str, str]:
    """A deliberately naive old-baseline lookup in the presence of conflicts."""
    matches = _rows(records, kind, **fields)
    assert matches, (kind, fields)
    return matches[0]


def _visible_answer(prompt: str):
    """Reconstruct all 15 results using ONLY the text delivered to the LLM."""
    if " INTEGRITY RULE (proof cutoff day " in prompt:
        # Reconstruct attested claims entirely from public text before applying
        # the historical independent business solver. No private _facts,
        # _params or long_context._verified_records are used.
        from benchmark.tests.test_long_context_hard_v2 import (
            authenticated_public_rows, public_business_document,
        )
        return _visible_answer(public_business_document(
            prompt, authenticated_public_rows(prompt),
        ))
    index = int(_match(r"NOEMA synthetic archive L(\d+)", prompt))
    question, rows = _question(prompt), _records(prompt)

    if index == 1:
        unit = _match(r"For unit (U\d+)", question)
        rack = _one(rows, "INSTALL", unit=unit)["rack"]
        site = _one(rows, "RACK_SITE", rack=rack)["site"]
        return {
            "team": _one(rows, "SITE_TEAM", site=site)["support_team"],
            "tier": _one(rows, "SERVICE", unit=unit)["coverage_tier"],
        }

    if index == 2:
        service = _match(r"For service (SERVICE\d+)", question)
        cutoff = int(_match(r"end of day (\d+)", question))
        events = sorted(
            (r for r in _rows(rows, "CONFIG_EVENT", service=service)
             if int(r["day"]) <= cutoff),
            key=lambda r: int(r["day"]),
        )
        configs = []
        for event in events:
            if event["action"] == "set":
                configs.append(event["config"])
            else:
                configs.pop()
        return configs[-1]

    if index == 3:
        program = _match(r"program (P\d+)", question)
        endorsements = {
            (r["program"], r["revision"]): r["signed"]
            for r in _rows(rows, "ENDORSEMENT", program=program)
        }
        policies = [
            r for r in _rows(rows, "POLICY", program=program)
            if int(r["effective_day"]) <= 30 and r["state"] == "active" and
            endorsements.get((r["program"], r["revision"])) == "yes"
        ]
        return int(sorted(policies, key=lambda p: int(p["revision"]))[-1]["limit"])

    if index == 4:
        document = _match(r"document (DOC\d+)", question)
        priority = {r["source"]: int(r["rank"]) for r in _rows(rows, "AUTHORITY")}
        statuses = {
            r["source"]: r["status"] for r in _rows(rows, "SOURCE_STATUS")
        }
        claims = [
            r for r in _rows(rows, "ASSERTION", document=document)
            if r["signed"] == "yes" and int(r["day"]) <= 30 and
            statuses.get(r["source"]) == "active"
        ]
        return sorted(
            claims, key=lambda r: (priority[r["source"]], int(r["day"]))
        )[-1]["claim"]

    if index == 5:
        project = _match(r"For project (PROJECT\d+)", question)
        plan = _one(rows, "PROJECT_PLAN", project=project)["plan"]
        gate = _one(rows, "PLAN_GATE", plan=plan)["gate"]
        certificates = [
            r for r in _rows(rows, "CERTIFICATE", gate=gate)
            if r["signed"] == "yes"
        ]
        return certificates[0]["validator"] if len(certificates) == 1 else "INSUFFICIENT_DATA"

    if index == 6:
        invoice = _match(r"invoice (INV\d+)", question)
        outstanding = int(_one(rows, "INVOICE", invoice=invoice)["base_amount"])
        postings = {
            r["transaction"]: r["state"] for r in _rows(rows, "POSTING")
        }
        for row in rows:
            if row.get("invoice") != invoice or (
                postings.get(row.get("transaction")) != "posted"
            ):
                continue
            if row["kind"] == "PAYMENT":
                outstanding -= int(row["amount"])
            if row["kind"] == "ADJUSTMENT":
                sign = -1 if row["category"] == "credit" else 1
                outstanding += sign * int(row["amount"])
        return outstanding

    if index == 7:
        incident = _match(r"incident (INC\d+)", question)
        cutoff = int(_match(r"end of day (\d+)", question))
        states: dict[str, tuple[int, str]] = {}
        events = _rows(rows, "INCIDENT_EVENT", incident=incident)
        for event in sorted(events, key=lambda r: int(r["day"])):
            if int(event["day"]) <= cutoff:
                states[event["service"]] = (int(event["day"]), event["state"])
        return sorted(service for service, (_, state) in states.items() if state == "degraded")

    if index == 8:
        plan = _match(r"contract (PLAN\d+)", question)
        region = _match(r"region (REG\d+)", question)
        cutoff = int(_match(r"end of day (\d+)", question))
        contract = _one(rows, "CONTRACT", plan=plan, region=region)
        reviews: dict[str, dict[str, str]] = {}
        for entry in _rows(rows, "EXCEPTION_REVIEW"):
            if int(entry["day"]) <= cutoff:
                prior = reviews.get(entry["exception"])
                if prior is None or int(prior["day"]) < int(entry["day"]):
                    reviews[entry["exception"]] = entry
        exceptions = [
            r for r in _rows(rows, "EXCEPTION", plan=plan, region=region)
            if int(r["start"]) <= cutoff <= int(r["end"]) and
            reviews.get(r["exception"], {}).get("decision") == "approve"
        ]
        if exceptions:
            return int(max(exceptions, key=lambda r: int(r["start"]))["response_days"])
        return int(contract["response_days"])

    if index == 9:
        device = _match(r"device (DEV\d+)", question)
        rack = _one(rows, "DEVICE_RACK", device=device)["rack"]
        facility = _one(rows, "RACK_FACILITY", rack=rack)["facility"]
        territory = _one(rows, "FACILITY_TERRITORY", facility=facility)["territory"]
        return _one(rows, "TERRITORY_CUSTODIAN", territory=territory)["custodian"]

    if index == 10:
        program = _match(r"program (PIPE\d+)", question)
        terminal = _match(r"terminal task (TASK\d+)", question)
        tasks = {r["code"]: r for r in _rows(rows, "TASK", program=program)}
        completed: dict[str, int] = {}

        def done(task_id: str) -> int:
            if task_id in completed:
                return completed[task_id]
            job = tasks[task_id]
            deps = [] if job["after"] == "NONE" else job["after"].split(",")
            completed[task_id] = int(job["duration"]) + max(
                (done(dep) for dep in deps), default=0
            )
            return completed[task_id]

        return f"D{done(terminal):02d}"

    if index == 11:
        batch = _match(r"batch (BATCH\d+)", question)
        cutoff = int(_match(r"end of day (\d+)", question))
        members = {r["account"] for r in _rows(rows, "BATCH_MEMBER", batch=batch)}
        different = []
        for member in members:
            latest = []
            for kind in ("FIELD_CHECK", "OFFICE_CHECK"):
                reports = [
                    r for r in _rows(rows, kind, account=member)
                    if int(r["day"]) <= cutoff
                ]
                latest.append(max(reports, key=lambda r: int(r["day"]))["state"])
            if latest[0] != latest[1]:
                different.append(member)
        return sorted(different)

    if index == 12:
        program = _match(r"program (BUILDSET\d+)", question)
        cutoff = int(_match(r"end of day (\d+)", question))
        builds = [r["build"] for r in _rows(rows, "BUILD", program=program)]
        valid = []
        for build in builds:
            latest = []
            for gate in ("design", "security", "operations"):
                actions = [
                    r for r in _rows(rows, "SIGNOFF", build=build, gate=gate)
                    if int(r["day"]) <= cutoff
                ]
                latest.append(max(actions, key=lambda r: int(r["day"]))["decision"])
            if latest == ["approve"] * 3:
                valid.append(build)
        return sorted(valid)

    if index == 13:
        parcel = _match(r"parcel (PARCEL\d+)", question)
        cutoff = int(_match(r"end of day (\d+)", question))
        location = _one(rows, "PARCEL_ORIGIN", parcel=parcel)["hub"]
        arrivals = {
            r["leg"]: r for r in _rows(rows, "ARRIVAL")
        }
        moves = sorted(
            _rows(rows, "TRANSFER", parcel=parcel),
            key=lambda r: int(r["day"]),
        )
        for move in moves:
            receipt = arrivals.get(move["leg"])
            if (int(move["day"]) <= cutoff and move["state"] == "posted" and
                    move["source"] == location and receipt and
                    receipt["confirmed"] == "yes"):
                location = receipt["destination"]
        return location

    if index == 14:
        unit = _match(r"For unit (UNIT\d+)", question)
        cutoff = int(_match(r"as of day (\d+)", question))
        ranks = {r["issuer"]: int(r["priority"]) for r in _rows(rows, "ISSUER_RANK")}
        statuses = {
            r["issuer"]: r["state"] for r in _rows(rows, "ISSUER_STATUS")
        }
        eligible = [
            r for r in _rows(rows, "ATTESTATION", unit=unit)
            if r["signed"] == "yes" and r["revoked"] == "no" and
            int(r["day"]) <= cutoff <= int(r["expiry"]) and
            statuses.get(r["issuer"]) == "active"
        ]
        return max(
            eligible, key=lambda r: (ranks[r["issuer"]], int(r["day"]))
        )["finding"]

    if index == 15:
        program = _match(r"procurement (PROC\d+)", question)
        cutoff = int(_match(r"on day (\d+)", question))
        demand = int(_match(r"Demand is (\d+)", question))
        candidates = []
        for offer in _rows(rows, "OFFER", program=program):
            offer_id = offer["offer"]
            capacity = int(_one(rows, "CAPACITY", offer=offer_id)["units"])
            clearance = _one(rows, "CLEARANCE", offer=offer_id)["result"]
            availability = _one(rows, "AVAILABILITY", offer=offer_id)
            fee = int(_one(rows, "HANDLING", offer=offer_id)["fee"])
            if (capacity >= demand and clearance == "pass" and
                    int(availability["start"]) <= cutoff <= int(availability["end"])):
                candidates.append((int(offer["base_price"]) + fee, offer_id))
        return min(candidates)[1]

    raise AssertionError(f"Unknown case L{index:02d}")


@pytest.mark.parametrize("seed", SEEDS)
def test_independent_reconstruction_from_public_archive(seed: int):
    cases = lc.generate(seed)
    assert len(cases) == 15
    assert [case["id"] for case in cases] == [f"L{i:02d}" for i in range(1, 16)]
    for case in cases:
        visible = public_case(case)
        assert set(visible) == {
            "id", "title", "category", "difficulty", "version", "seed",
            "prompt", "max_tokens", "timeout", "metadata",
        }
        # v1.4 adds independently verified multi-hop integrity chains.
        assert visible["version"] == "1.4"
        assert "evidence_entries" not in visible["metadata"]
        expected = json.loads(lc.reference(case))["answer"]
        assert _visible_answer(visible["prompt"]) == expected, (seed, case["id"])
        correct = lc.grade(case, lc.reference(case))
        assert correct["status"] == "graded" and correct["score"] == 1.0
        wrong = lc.grade(case, '{"answer":"unrelated"}')
        assert wrong["score"] < 1.0
        assert lc.grade(case, "broken JSON")["status"] == "invalid"


def test_archived_evidence_positions_are_randomized():
    # Regression for the old equal-interval leakage (all oracle locations were
    # calculable from archive_entries and evidence_entries).
    for seed in (0, 42, 100, 2026):
        for case in lc.generate(seed):
            records = _records(case["prompt"])
            real = [
                i for i, record in enumerate(records, 1)
                if any(
                    set(record.items()) == {(k, str(v)) for k, v in fact.items()}
                    for fact in case["_facts"]
                )
            ]
            count, evidence_count = len(records), len(case["_facts"])
            assert len(real) == evidence_count
            old = [
                (i + 1) * (count + 1) // (evidence_count + 1)
                for i in range(evidence_count)
            ]
            assert sorted(real) != old, (seed, case["id"])


def test_distractors_do_not_reveal_or_conflict_with_evidence():
    # Previously a model could recover EVERY true record by selecting archive
    # lines without the fake-only "Z12345" identifier prefix.
    for seed in (0, 42, 100, 2026):
        for case in lc.generate(seed):
            prompt = case["prompt"]
            assert re.search(r"\bZ[0-9]{5}\b", prompt) is None
            genuine_ids = {
                token
                for fact in case["_facts"]
                for value in fact.values()
                if isinstance(value, str)
                for token in value.split(",")
                if re.fullmatch(r"[A-Z_]+[0-9]{5}", token)
            }
            facts = [
                {key: str(value) for key, value in fact.items()}
                for fact in case["_facts"]
            ]
            unrelated = [
                row for row in _records(prompt) if row not in facts
            ]
            assert unrelated
            for row in unrelated:
                for value in row.values():
                    for token in re.findall(r"[A-Z_]+[0-9]{5}", value):
                        assert token not in genuine_ids, (seed, case["id"], token)


def test_requested_order_is_enforced():
    for seed in (0, 100, 2026):
        cases = lc.generate(seed)
        for index in (7, 11, 12):
            case = cases[index - 1]
            expected = json.loads(lc.reference(case))["answer"]
            assert isinstance(expected, list) and len(expected) >= 2
            alternate = json.dumps({"answer": list(reversed(expected))})
            grade = lc.grade(case, alternate)
            assert grade["status"] == "graded" and grade["score"] < 1.0
            assert lc.grade(case, lc.reference(case))["score"] == 1.0


def test_source_collisions_do_not_break_catalog_generation():
    # These seeds previously failed when two task or offer IDs matched.
    for seed in (9013, 14459, 17166, 18090, 18667):
        cases = lc.generate(seed)
        assert len(cases) == 15
        assert all(lc.grade(c, lc.reference(c))["score"] == 1.0 for c in cases)


def test_metadata_and_seed_reproducibility():
    for seed in (0, 42, 100, 2026):
        first = lc.generate(seed)
        second = lc.generate(seed)
        assert [public_case(c) for c in first] == [public_case(c) for c in second]
        for case in first:
            metadata = case["metadata"]
            assert metadata["document_chars"] == len(case["prompt"])
            # Static character budgets are calibrated per L case against the
            # public Qwen3.8 tokenizer; 4.05 chars/token was the old oversize
            # archive generator. Exact token acceptance is in the optional
            # benchmark/tests/test_long_context_token_lengths.py suite.
            index = int(case["id"][1:]) - 1
            estimated_chars = (lc._CHARS_PER_QWEN38_TOKEN[index]
                               * metadata["target_tokens"])
            assert 0.85 * estimated_chars < len(case["prompt"])
            assert len(case["prompt"]) < 1.15 * estimated_chars


_REVISED = (2, 3, 4, 6, 8, 13, 14, 15)


def _legacy_one_row_shortcut(case: dict):
    """Old shortcuts: choose one archive entry and reuse historical constants.

    These deliberately ignore any relational joins, chronological reconstruction
    or current-vs-future approval check. They access only public prompt text.
    """
    index = int(case["id"][1:])
    question = _question(case["prompt"])
    records = _records(case["prompt"])
    if index == 2:
        service = _match(r"For service (SERVICE\d+)", question)
        selected = [
            r for r in _rows(records, "CONFIG_EVENT", service=service)
            if r["day"] == "22" and r["action"] == "set"
        ]
        return selected[0]["config"] if selected else "NO_CONFIG_FOUND"
    if index == 3:
        program = _match(r"program (P\d+)", question)
        selected = _rows(records, "POLICY", program=program, revision="2")
        return int(selected[0]["limit"]) if selected else -1
    if index == 4:
        document = _match(r"document (DOC\d+)", question)
        selected = [
            r for r in _rows(records, "ASSERTION", document=document)
            if r["signed"] == "yes" and int(r["day"]) <= 30
        ]
        return max(selected, key=lambda r: int(r["day"]))["claim"]
    if index == 6:
        invoice = _match(r"invoice (INV\d+)", question)
        # Historical benchmark used fixed +75 -130 -300 posted amounts.
        return int(_first_unverified(records, "INVOICE", invoice=invoice)["base_amount"]) - 355
    if index == 8:
        plan = _match(r"contract (PLAN\d+)", question)
        region = _match(r"region (REG\d+)", question)
        selected = _rows(records, "EXCEPTION", plan=plan, region=region)
        fixed = [r for r in selected if r["start"] == "18"]
        row = fixed[0] if fixed else max(selected, key=lambda r: int(r["start"]))
        return int(row["response_days"])
    if index == 13:
        parcel = _match(r"parcel (PARCEL\d+)", question)
        selected = [
            r for r in _rows(records, "TRANSFER", parcel=parcel)
            if r["day"] == "26" and "destination" in r
        ]
        return selected[0]["destination"] if selected else "UNKNOWN_HUB"
    if index == 14:
        unit = _match(r"For unit (UNIT\d+)", question)
        selected = [
            r for r in _rows(records, "ATTESTATION", unit=unit)
            if r["day"] == "21" and r["signed"] == "yes"
        ]
        if not selected:
            cutoff = int(_match(r"as of day (\d+)", question))
            selected = [
                r for r in _rows(records, "ATTESTATION", unit=unit)
                if r["signed"] == "yes" and r["revoked"] == "no" and
                int(r["day"]) <= cutoff <= int(r["expiry"])
            ]
        return max(selected, key=lambda r: int(r["day"]))["finding"]
    if index == 15:
        program = _match(r"procurement (PROC\d+)", question)
        offers = _rows(records, "OFFER", program=program)
        fixed = [r for r in offers if r["base_price"] == "120"]
        row = fixed[0] if fixed else min(offers, key=lambda r: int(r["base_price"]))
        return row["offer"]
    raise AssertionError(f"Unexpected L{index:02d}")


def test_all_eight_historical_one_row_shortcuts_are_broken():
    victories = {index: 0 for index in _REVISED}
    seeds = range(40)
    for seed in seeds:
        cases = lc.generate(seed)
        for index in _REVISED:
            case = cases[index - 1]
            guessed = _legacy_one_row_shortcut(public_case(case))
            grade = lc.grade(case, json.dumps({"answer": guessed}))
            assert grade["status"] == "graded"
            victories[index] += grade["score"] == 1.0
    # A single-row shortcut may sometimes guess a binary result; the failure
    # threshold prevents recurrence of the old 40/40 per-case trivial solver.
    for index in _REVISED:
        assert victories[index] < 32, (index, victories[index])


def test_adaptive_route_and_offer_shortcuts_are_broken():
    # Attacks that survived an initial v1.2 draft: picking the last posted
    # confirmed transfer without checking connectivity, and choosing the
    # cheapest offer whose availability started before cutoff.
    victories = {"route": 0, "offer": 0}
    for seed in range(40):
        cases = lc.generate(seed)
        route, offer = cases[12], cases[14]
        q, rows = _question(route["prompt"]), _records(route["prompt"])
        parcel = _match(r"parcel (PARCEL\d+)", q)
        cutoff = int(_match(r"end of day (\d+)", q))
        receipts = {
            r["leg"]: r for r in _rows(rows, "ARRIVAL")
        }
        seemingly_valid = [
            r for r in _rows(rows, "TRANSFER", parcel=parcel)
            if r["state"] == "posted" and int(r["day"]) <= cutoff and
            receipts.get(r["leg"], {}).get("confirmed") == "yes"
        ]
        assert seemingly_valid
        shortcut_leg = max(seemingly_valid, key=lambda r: int(r["day"]))["leg"]
        shortcut_hub = receipts[shortcut_leg]["destination"]
        victories["route"] += lc.grade(
            route, json.dumps({"answer": shortcut_hub}),
        )["score"] == 1.0

        q, rows = _question(offer["prompt"]), _records(offer["prompt"])
        program = _match(r"procurement (PROC\d+)", q)
        cutoff = int(_match(r"on day (\d+)", q))
        candidates = []
        for item in _rows(rows, "OFFER", program=program):
            key = {"offer": item["offer"]}
            start = int(_first_unverified(rows, "AVAILABILITY", **key)["start"])
            if start <= cutoff:
                fee = int(_first_unverified(rows, "HANDLING", **key)["fee"])
                candidates.append((int(item["base_price"]) + fee, item["offer"]))
        assert candidates
        shortcut_offer = min(candidates)[1]
        victories["offer"] += lc.grade(
            offer, json.dumps({"answer": shortcut_offer}),
        )["score"] == 1.0
    assert all(value < 32 for value in victories.values()), victories


def test_followup_last_leg_and_price_threshold_attacks_are_not_universal():
    # A later attack discarded records at the exact cutoff or treated
    # base_price>=90 as an eligibility flag. Late disconnected legs now vary
    # in both count and date; all offers draw price from one distribution.
    route_victories = {rank: 0 for rank in range(1, 5)}
    price_victories = 0
    for seed in range(40):
        route, offer = lc.generate(seed)[12::2]
        q, rows = _question(route["prompt"]), _records(route["prompt"])
        parcel = _match(r"parcel (PARCEL\d+)", q)
        cutoff = int(_match(r"end of day (\d+)", q))
        arrivals = {r["leg"]: r for r in _rows(rows, "ARRIVAL")}
        posted = sorted(
            [
                r for r in _rows(rows, "TRANSFER", parcel=parcel)
                if r["state"] == "posted" and int(r["day"]) < cutoff and
                arrivals.get(r["leg"], {}).get("confirmed") == "yes"
            ], key=lambda r: int(r["day"]), reverse=True,
        )
        for rank in range(1, 5):
            if len(posted) >= rank:
                guess = arrivals[posted[rank - 1]["leg"]]["destination"]
                route_victories[rank] += (
                    lc.grade(route, json.dumps({"answer": guess}))["score"] == 1.0
                )

        q, rows = _question(offer["prompt"]), _records(offer["prompt"])
        program = _match(r"procurement (PROC\d+)", q)
        candidates = [
            r for r in _rows(rows, "OFFER", program=program)
            if int(r["base_price"]) >= 90
        ]
        if candidates:
            guess = min(
                candidates,
                key=lambda r: int(r["base_price"]) +
                int(_first_unverified(rows, "HANDLING", offer=r["offer"])["fee"]),
            )["offer"]
            price_victories += (
                lc.grade(offer, json.dumps({"answer": guess}))["score"] == 1.0
            )
    assert max(route_victories.values()) < 32, route_victories
    assert price_victories < 32, price_victories


def test_adaptive_policy_signoff_and_exception_coverage_shortcuts_are_broken():
    # An attacker who joins policy->endorsement but discards POLICY.state, or
    # joins exception->review but discards the interval, was perfect on v1.1.
    victories = {"policy": 0, "contract": 0}
    for seed in range(40):
        cases = lc.generate(seed)
        policy, contract = cases[2], cases[7]
        q, rows = _question(policy["prompt"]), _records(policy["prompt"])
        program = _match(r"program (P\d+)", q)
        signed = [
            r for r in _rows(rows, "ENDORSEMENT", program=program)
            if r["signed"] == "yes" and int(r["revision"]) <= 5
        ]
        assert signed
        selected = max(signed, key=lambda r: int(r["revision"]))
        matching = _first_unverified(rows, "POLICY", program=program,
                        revision=selected["revision"])
        shortcut_limit = int(matching["limit"])
        victories["policy"] += lc.grade(
            policy, json.dumps({"answer": shortcut_limit}),
        )["score"] == 1.0

        q, rows = _question(contract["prompt"]), _records(contract["prompt"])
        plan = _match(r"contract (PLAN\d+)", q)
        region = _match(r"region (REG\d+)", q)
        cutoff = int(_match(r"end of day (\d+)", q))
        reviews: dict[str, dict] = {}
        for record in _rows(rows, "EXCEPTION_REVIEW"):
            if int(record["day"]) <= cutoff:
                prior = reviews.get(record["exception"])
                if prior is None or int(record["day"]) > int(prior["day"]):
                    reviews[record["exception"]] = record
        approved = [
            r for r in _rows(rows, "EXCEPTION", plan=plan, region=region)
            if reviews.get(r["exception"], {}).get("decision") == "approve"
        ]
        # Conflicting v1.4 decisions may leave this old single-timeline
        # shortcut with no candidate at all; that is a failed shortcut,
        # not a missing oracle (the public-only verifier above still passes).
        if not approved:
            continue
        shortcut_days = int(max(approved, key=lambda r: int(r["start"]))["response_days"])
        victories["contract"] += lc.grade(
            contract, json.dumps({"answer": shortcut_days}),
        )["score"] == 1.0
    assert all(value < 32 for value in victories.values()), victories


def test_l07_l11_l12_fixed_day_baselines_are_broken():
    """Reproduce and reject the 60/60 fixed-date shortcuts in three L cases.

    The baselines only inspect public archive rows. They intentionally skip
    temporal reconciliation and either the paired ledger or all three gates.
    """
    wins = {7: 0, 11: 0, 12: 0}
    cutoffs = {7: set(), 11: set(), 12: set()}
    for seed in range(40):
        cases = lc.generate(seed)
        incident, ledger, signoffs = cases[6], cases[10], cases[11]

        q, rows = _question(incident["prompt"]), _records(incident["prompt"])
        incident_id = _match(r"incident (INC\d+)", q)
        cutoffs[7].add(int(_match(r"end of day (\d+)", q)))
        guess_7 = sorted({
            row["service"]
            for row in _rows(rows, "INCIDENT_EVENT", incident=incident_id)
            if int(row["day"]) in (15, 26) and row["state"] == "degraded"
        })
        wins[7] += (
            lc.grade(incident, json.dumps({"answer": guess_7}))["score"] == 1.0
        )

        q, rows = _question(ledger["prompt"]), _records(ledger["prompt"])
        batch = _match(r"batch (BATCH\d+)", q)
        cutoffs[11].add(int(_match(r"end of day (\d+)", q)))
        members = {row["account"] for row in _rows(rows, "BATCH_MEMBER", batch=batch)}
        guess_11 = sorted({
            row["account"] for row in _rows(rows, "FIELD_CHECK")
            if row["account"] in members and int(row["day"]) in (16, 25)
        })
        wins[11] += (
            lc.grade(ledger, json.dumps({"answer": guess_11}))["score"] == 1.0
        )

        q, rows = _question(signoffs["prompt"]), _records(signoffs["prompt"])
        program = _match(r"program (BUILDSET\d+)", q)
        cutoffs[12].add(int(_match(r"end of day (\d+)", q)))
        builds = {row["build"] for row in _rows(rows, "BUILD", program=program)}
        fixed_veto = {
            row["build"] for row in _rows(rows, "SIGNOFF")
            if row["build"] in builds and int(row["day"]) in (20, 29)
            and row["decision"] in ("reject", "revoke")
        }
        guess_12 = sorted(builds - fixed_veto)
        wins[12] += (
            lc.grade(signoffs, json.dumps({"answer": guess_12}))["score"] == 1.0
        )
        for case in (incident, ledger, signoffs):
            assert case["version"] == "1.4"
            assert _visible_answer(public_case(case)["prompt"]) == (
                json.loads(lc.reference(case))["answer"]
            )
    assert all(wins[index] < 20 for index in (7, 11, 12)), wins
    assert all(len(cutoffs[index]) >= 8 for index in (7, 11, 12)), cutoffs


def test_l07_l11_l12_adaptive_temporal_baselines_are_not_universal():
    wins = {"latest_ignoring_cutoff": 0, "any_signoff_veto": 0}
    for seed in range(40):
        incident, signoffs = (lc.generate(seed)[index - 1] for index in (7, 12))
        q, rows = _question(incident["prompt"]), _records(incident["prompt"])
        incident_id = _match(r"incident (INC\d+)", q)
        newest = {}
        for row in sorted(
            _rows(rows, "INCIDENT_EVENT", incident=incident_id),
            key=lambda item: int(item["day"]),
        ):
            newest[row["service"]] = row["state"]
        prediction = sorted(
            service for service, state in newest.items() if state == "degraded"
        )
        wins["latest_ignoring_cutoff"] += (
            lc.grade(incident, json.dumps({"answer": prediction}))["score"] == 1.0
        )

        q, rows = _question(signoffs["prompt"]), _records(signoffs["prompt"])
        program = _match(r"program (BUILDSET\d+)", q)
        builds = {r["build"] for r in _rows(rows, "BUILD", program=program)}
        all_veto = {
            r["build"] for r in _rows(rows, "SIGNOFF")
            if r["build"] in builds and r["decision"] in ("revoke", "reject")
        }
        prediction = sorted(builds - all_veto)
        wins["any_signoff_veto"] += (
            lc.grade(signoffs, json.dumps({"answer": prediction}))["score"] == 1.0
        )
    assert wins["latest_ignoring_cutoff"] < 32, wins
    assert wins["any_signoff_veto"] < 32, wins


@pytest.mark.parametrize("seed", (0, 42, 100, 2026, 99999))
def test_v12_adversarial_answer_types(seed: int):
    cases = lc.generate(seed)
    for index in _REVISED:
        case = cases[index - 1]
        expected = json.loads(lc.reference(case))["answer"]
        if isinstance(expected, int):
            alternate = str(expected)
            assert lc.grade(case, json.dumps({"answer": alternate}))["score"] < 1
            assert lc.grade(case, json.dumps({"answer": True}))["score"] < 1
        elif isinstance(expected, str):
            assert lc.grade(case, json.dumps({"answer": expected.lower()}))["score"] < 1
        assert lc.grade(case, json.dumps({"answer": expected, "extra": 1}))["score"] < 1
        assert lc.grade(case, "not JSON")["status"] == "invalid"
