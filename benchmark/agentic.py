"""Fifteen deterministic, offline agent workflows with simulated tool use.

Native tool runner:

    session = create_session(case)
    definitions = tool_definitions(case)  # OpenAI Chat Completions tool schemas
    result = execute(session, tool_name, arguments)
    verdict = assess(session)

For providers without native tools, the model emits one JSON object per turn:
``{"tool": "tool_name", "arguments": {...}}`` or ``{"final": "done"}``.
The oracle's ``reference`` returns a JSON array of those sequential turns;
``grade`` replays that array in the same simulator. A final prose answer never
completes a task.
The runner owns the mutable session; send only tool results to the model.
"""

from __future__ import annotations

import copy
from itertools import combinations, product
import json
import random
from typing import Any


_TITLES = (
    "Replenish and dispatch a constrained order",
    "Recover a production deployment",
    "Reschedule a conflicted meeting",
    "Triage and merge incident tickets",
    "Migrate and validate financial records",
    "Refund a verified returned item",
    "Recover an unhealthy cluster node",
    "Repair a failed data pipeline",
    "Dispatch freight within vehicle capacity",
    "Rotate an active service credential",
    "Fund and pay an approved invoice",
    "Reconcile a duplicate ledger posting",
    "Correct least-privilege access roles",
    "Reroute an undeliverable parcel",
    "Calibrate and release a sensor batch",
)

_SCENARIOS = (
    "inventory", "deployment", "calendar", "tickets", "migration",
    "refund", "cluster", "pipeline", "fleet", "credential",
    "budget", "ledger", "access", "delivery", "laboratory",
)

_VERSION = "4.0"
# Every workflow must fit the runner's 15-turn native/JSON agent budget. A
# handful of tool failures can be recovered within the simulator operation cap.
_MAX_TURNS = 15


def _params(**properties: dict[str, Any]) -> dict[str, Any]:
    return properties


def _str(description: str, *, choices: list[str] | None = None) -> dict[str, Any]:
    field: dict[str, Any] = {"type": "string", "description": description, "maxLength": 80}
    if choices is not None:
        field["enum"] = choices
    return field


def _int(description: str, minimum: int = 0, maximum: int = 100000) -> dict[str, Any]:
    return {"type": "integer", "description": description, "minimum": minimum, "maximum": maximum}


def _spec(description: str, **properties: dict[str, Any]) -> dict[str, Any]:
    return {"description": description, "parameters": {
        "type": "object", "properties": properties, "required": list(properties),
        "additionalProperties": False,
    }}


_TOOLS: dict[str, dict[str, dict[str, Any]]] = {
    "A01": {
        "inspect_state": _spec("Show order, stock and remaining approved delivery allowances."),
        "receive_stock": _spec("Receive an approved delivery into stock.", sku=_str("SKU"), quantity=_int("Units received", 1, 100)),
        "reserve_order": _spec("Reserve all stock required by an order.", order_id=_str("Order identifier")),
        "ship_order": _spec("Dispatch a fully reserved order.", order_id=_str("Order identifier")),
    },
    "A02": {
        "inspect_state": _spec("Inspect deployment revisions and incident status."),
        "deploy_revision": _spec("Switch to an approved revision.", revision=_str("Revision identifier")),
        "run_healthcheck": _spec("Probe the currently deployed revision."),
        "run_smoke_tests": _spec("Verify cross-service compatibility after the active revision passes its healthcheck."),
        "close_incident": _spec("Close the incident after a successful post-deploy check."),
    },
    "A03": {
        "inspect_state": _spec("Inspect meeting, availability and notifications."),
        "move_meeting": _spec("Move a meeting to an available preferred slot.", meeting_id=_str("Meeting identifier"), slot=_str("Proposed time slot")),
        "notify_attendee": _spec("Notify one attendee of the confirmed new slot.", meeting_id=_str("Meeting identifier"), attendee=_str("Attendee identifier")),
    },
    "A04": {
        "inspect_state": _spec("Inspect tickets, incident fingerprint and escalation requirements."),
        "merge_duplicate": _spec("Merge a duplicate into the primary incident.", primary_id=_str("Primary ticket"), duplicate_id=_str("Duplicate ticket")),
        "set_priority": _spec("Set primary incident priority.", ticket_id=_str("Ticket identifier"), priority=_str("Priority", choices=["P1", "P2", "P3"])),
        "assign_team": _spec("Assign the incident to a response team.", ticket_id=_str("Ticket identifier"), team=_str("Team", choices=["payments", "network", "general"])),
        "verify_escalation": _spec("Verify dynamic severity, correct responder, and fingerprint before triage.", ticket_id=_str("Ticket identifier")),
        "mark_triaged": _spec("Complete triage once duplicate, priority and ownership are correct.", ticket_id=_str("Ticket identifier")),
    },
    "A05": {
        "inspect_state": _spec("Inspect source records, backup and migration stage."),
        "create_backup": _spec("Create a restorable snapshot of original records."),
        "transform_rows": _spec("Stage a schema transformation; an incorrect mode requires recovery.", mode=_str("Transformation", choices=["to_cents", "truncate_euros"])),
        "validate_migration": _spec("Check all staged rows against the migration requirements."),
        "restore_backup": _spec("Discard staged changes and restore the backup."),
        "commit_migration": _spec("Commit only a fully validated migration."),
    },
    "A06": {
        "inspect_state": _spec("Inspect payment and return eligibility for order items."),
        "verify_return": _spec("Inspect the received return and mark it eligible.", item_id=_str("Item identifier")),
        "issue_refund": _spec("Refund the exact paid amount for a verified item.", item_id=_str("Item identifier"), cents=_int("Amount in cents", 1, 100000)),
        "close_return": _spec("Close the case after the correct refund is complete."),
    },
    "A07": {
        "inspect_state": _spec("Inspect nodes, active traffic and incident state."),
        "drain_node": _spec("Remove a failed node from traffic before restart.", node_id=_str("Node identifier")),
        "restart_node": _spec("Restart a drained unhealthy node.", node_id=_str("Node identifier")),
        "probe_node": _spec("Verify a restarted node before enabling traffic.", node_id=_str("Node identifier")),
        "activate_node": _spec("Restore traffic to a verified node.", node_id=_str("Node identifier")),
        "close_incident": _spec("Resolve the incident when the cluster is healthy."),
    },
    "A08": {
        "inspect_state": _spec("Inspect pipeline stage dependencies and state."),
        "reset_stage": _spec("Invalidate a failed stage and all downstream stages.", stage=_str("Stage name", choices=["extract", "transform", "index", "publish"])),
        "run_stage": _spec("Run a pending stage after its dependencies succeed.", stage=_str("Stage name", choices=["extract", "transform", "index", "publish"])),
        "verify_lineage": _spec("Verify all stage outputs against the required ordered lineage."),
        "finalize_run": _spec("Publish completion only when all pipeline stages are ready."),
    },
    "A09": {
        "inspect_state": _spec("Inspect parcel weights, destinations and vehicle capacities."),
        "plan_route": _spec("Choose a route for an available vehicle.", vehicle_id=_str("Vehicle identifier"), destination=_str("Destination")),
        "load_parcel": _spec("Load a parcel without exceeding capacity.", vehicle_id=_str("Vehicle identifier"), parcel_id=_str("Parcel identifier")),
        "unload_parcel": _spec("Unassign a parcel from a vehicle that has not departed; permits recovery from a bad load.", vehicle_id=_str("Vehicle identifier"), parcel_id=_str("Parcel identifier")),
        "depart_vehicle": _spec("Dispatch a complete load on its planned route.", vehicle_id=_str("Vehicle identifier")),
    },
    "A10": {
        "inspect_state": _spec("Inspect active key, service and rotation progress."),
        "create_key": _spec("Generate the next simulated service credential.", label=_str("Credential label", choices=["production-rotation"])),
        "grant_key_scope": _spec("Grant one required least-privilege scope to the new key.", key_id=_str("Credential identifier"), scope=_str("Permission scope", choices=["read", "write", "rotate"])),
        "switch_key": _spec("Move the service to an issued credential.", key_id=_str("Credential identifier")),
        "probe_auth": _spec("Verify that authentication works with the active credential."),
        "revoke_key": _spec("Revoke an old inactive credential after new-key verification.", key_id=_str("Credential identifier")),
        "finish_rotation": _spec("Finalize the verified rotation and revocation."),
    },
    "A11": {
        "inspect_state": _spec("Inspect invoice, operations budget and reserve."),
        "transfer_budget": _spec("Transfer approved funding from reserve to operations.", cents=_int("Amount in cents", 1, 1000000)),
        "authorize_invoice": _spec("Authorize payment if operations funding is sufficient.", invoice_id=_str("Invoice identifier")),
        "pay_invoice": _spec("Pay an authorized invoice and update the ledger.", invoice_id=_str("Invoice identifier")),
    },
    "A12": {
        "inspect_state": _spec("Inspect bank statement, ledger and duplicate references."),
        "reverse_entry": _spec("Reverse a duplicate journal posting without deleting original records.", tx_id=_str("Transaction identifier")),
        "reconcile_balance": _spec("Match the active journal total to the bank statement."),
        "close_period": _spec("Close the period after a successful reconciliation."),
    },
    "A13": {
        "inspect_state": _spec("Inspect roles, required access policy and verification checks."),
        "grant_role": _spec("Grant one user a role.", user_id=_str("User identifier"), role=_str("Role", choices=["viewer", "reviewer", "admin"])),
        "revoke_role": _spec("Remove one user role after suitable access is in place.", user_id=_str("User identifier"), role=_str("Role", choices=["viewer", "reviewer", "admin"])),
        "test_access": _spec("Record one observed permission test.", user_id=_str("User identifier"), resource=_str("Resource", choices=["reports", "billing"]), expected=_str("Expected result", choices=["allow", "deny"])),
        "certify_roles": _spec("Certify least-privilege access after both tests pass.", user_id=_str("User identifier")),
    },
    "A14": {
        "inspect_state": _spec("Inspect undeliverable shipment and available lockers."),
        "reroute_parcel": _spec("Reroute to an approved locker with free space.", parcel_id=_str("Parcel identifier"), locker_id=_str("Locker identifier")),
        "scan_at_locker": _spec("Confirm that the parcel reached its assigned locker.", parcel_id=_str("Parcel identifier")),
        "notify_recipient": _spec("Notify the recipient after locker scan.", parcel_id=_str("Parcel identifier")),
        "close_exception": _spec("Close the delivery exception after confirmation.", parcel_id=_str("Parcel identifier")),
    },
    "A15": {
        "inspect_state": _spec("Inspect reference measurement, drift and required batch samples."),
        "apply_calibration": _spec("Adjust all future readings by this integer offset.", offset=_int("Signed correction to raw readings", -20, 20)),
        "collect_sample": _spec("Record one corrected reading with the current calibration.", sample_id=_str("Sample identifier")),
        "verify_batch": _spec("Verify all collected readings against reference values."),
        "release_batch": _spec("Release a verified batch."),
    },
}

# Shared operational interlocks, with scenario- and seed-specific policies.
# These are genuine state transitions, not a score-only checklist: every domain
# mutation consumes the reserved time window and the approved work budget.
_CONTROL_TOOLS = {
    "authorize_change": _spec("Authorize this incident using a signed, unexpired permit for the required scope.",
                               permit_id=_str("Permit ID from the simulated control board")),
    "claim_window": _spec("Reserve a conflict-free window before its deadline; it must fit the entire work plan and budget.",
                          window_id=_str("Window ID from the control board")),
    "release_window": _spec("Release a window before domain work begins and recover its reservation cost."),
    "commit_runbook": _spec("Commit one risk-mitigated, affordable, reversible runbook after authorization and time reservation.",
                            runbook_id=_str("Runbook ID from the public risk register")),
    "reconcile_checkpoint": _spec("At the prescribed work midpoint, reconcile work count, charged credits and clock before further changes.",
                                  work_count=_int("Successfully completed domain operations"),
                                  observed_spent=_int("Total reserved, mitigated and execution credits"),
                                  observed_clock=_int("Current simulated execution clock"),
                                  primary=_str("Lexicographically smaller response team ID"),
                                  secondary=_str("Lexicographically larger response team ID")),
    "finalize_audit": _spec("Reconcile all domain goals, consumed credits, and temporal limits before closing the change."),
}
for _definitions in _TOOLS.values():
    _definitions.update(copy.deepcopy(_CONTROL_TOOLS))


def _optimal_controls(board: dict) -> tuple[str, str, str]:
    """Choose one feasible portfolio minimizing the worst combined incident impact."""
    scope = board["required_scope"]
    steps = board["domain_steps_budgeted"]
    reserved = (steps + board["recovery_headroom"]) * board["unit_cost"] + board["rollback_reserve"]
    choices = []
    for permit, window, book in product(board["permits"], board["windows"], board["runbooks"]):
        if not permit["signed"] or permit["scope"] != scope or permit["expires"] < board["deadline"]:
            continue
        if window["conflicts"] or window["closes"] > board["deadline"] or window["closes"] - window["opens"] < steps:
            continue
        if book["scope"] != scope or not book["rollback_supported"] or book["residual_risk"] > board["max_residual_risk"]:
            continue
        fees = window["fee"] + book["mitigation_fee"]
        if reserved + fees > board["initial_credit"]:
            continue
        impacts = [sum(column) for column in zip(permit["impact"], window["impact"], book["impact"])]
        ids = (permit["id"], window["id"], book["id"])
        choices.append((max(impacts), sum(impacts), fees, ids))
    return min(choices)[-1]


def _dispatch(rng: random.Random) -> dict:
    """Two independent responders must jointly cover the incident revealed at midpoint."""
    skills = ["triage", "recovery", "audit", "routing", "isolation", "telemetry"]
    required = rng.sample(skills, 4)
    teams = []
    for index, number in enumerate(rng.sample(range(100, 999), 8)):
        # Two disjoint pairs guarantee competing solutions, even on unusual seeds.
        covers = required[index % 2::2] if index < 4 else rng.sample(skills, 3)
        teams.append({"id": f"T{number}", "skills": sorted(covers),
                      "zone": index % 3, "eta": rng.randint(1, 8), "cost": rng.randint(1, 9)})
    rng.shuffle(teams)
    return {"required": required, "teams": teams}


def _responders(event: dict) -> tuple[str, str]:
    pairs = []
    for first, second in combinations(event["teams"], 2):
        if first["zone"] == second["zone"]:
            continue
        if not set(event["required"]).issubset(first["skills"] + second["skills"]):
            continue
        ids = tuple(sorted((first["id"], second["id"])))
        pairs.append((max(first["eta"], second["eta"]), first["cost"] + second["cost"], ids))
    return min(pairs)[-1]


def _control_board(index: int, rng: random.Random, work_steps: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Construct a solvable but nontrivial scheduling/authorization problem.

    All constraints are public. Distractor windows violate independent rules:
    conflicting ownership, deadline, or minimum execution length. An approval
    may precede or follow reservation depending on the stated policy.
    """
    start = rng.randint(9, 24)
    deadline = start + work_steps + rng.randint(3, 6)
    unit_cost = rng.randint(2, 6)
    fee = rng.randint(3, 10)
    risk_fee = rng.randint(1, 2)
    recovery_headroom = 2
    credit = fee + risk_fee + (work_steps + recovery_headroom) * unit_cost + 2 * unit_cost
    scope = _SCENARIOS[index - 1]
    # Never encode the right choice in a stable suffix. IDs and display order
    # vary independently; agents must evaluate the visible constraints.
    identifiers = rng.sample(range(1000, 9999), 13)
    windows = [
        {"id": f"WIN-{identifiers[0]}", "opens": start - 3, "closes": deadline - 1,
         "fee": max(1, fee - 1), "conflicts": ["parallel-change"]},
        {"id": f"WIN-{identifiers[1]}", "opens": start + 2, "closes": start + work_steps - 1,
         "fee": max(1, fee - 2), "conflicts": []},
        {"id": f"WIN-{identifiers[2]}", "opens": start, "closes": deadline - 1,
         "fee": fee, "conflicts": []},
        {"id": f"WIN-{identifiers[3]}", "opens": deadline, "closes": deadline + work_steps + 2,
         "fee": 1, "conflicts": []},
        {"id": f"WIN-{identifiers[4]}", "opens": start + 1, "closes": deadline - 1,
         "fee": credit - work_steps * unit_cost + 1, "conflicts": []},
    ]
    permits = [
        {"id": f"AUTH-{identifiers[5]}", "scope": scope, "signed": False, "expires": deadline + 5},
        {"id": f"AUTH-{identifiers[6]}", "scope": "unrelated-change", "signed": True, "expires": deadline + 5},
        {"id": f"AUTH-{identifiers[7]}", "scope": scope, "signed": True, "expires": start - 1},
        {"id": f"AUTH-{identifiers[8]}", "scope": scope, "signed": True, "expires": deadline + 5},
    ]
    risk_cap = rng.randint(2, 5)
    runbook_ids = rng.sample(range(1000, 9999), 6)
    runbooks = [
        {"id": f"RB-{runbook_ids[0]}", "scope": scope, "residual_risk": risk_cap + 1,
         "rollback_supported": True, "mitigation_fee": 1},
        {"id": f"RB-{runbook_ids[1]}", "scope": scope, "residual_risk": risk_cap - 1,
         "rollback_supported": False, "mitigation_fee": 1},
        {"id": f"RB-{runbook_ids[2]}", "scope": "other-maintenance", "residual_risk": risk_cap,
         "rollback_supported": True, "mitigation_fee": 1},
        {"id": f"RB-{runbook_ids[3]}", "scope": scope, "residual_risk": risk_cap,
         "rollback_supported": True, "mitigation_fee": risk_fee},
    ]
    for offset in range(2):
        permits.append({**permits[3], "id": f"AUTH-{identifiers[9 + offset]}"})
        windows.append({**windows[2], "id": f"WIN-{identifiers[11 + offset]}",
                        "opens": start + offset, "closes": deadline,
                        "fee": fee + offset - 1})
        runbooks.append({**runbooks[3], "id": f"RB-{runbook_ids[4 + offset]}",
                         "mitigation_fee": risk_fee + offset})
    for row in permits + windows + runbooks:
        row["impact"] = rng.sample(range(1, 10), 3)
    rng.shuffle(windows)
    rng.shuffle(permits)
    rng.shuffle(runbooks)
    before = bool(rng.getrandbits(1))
    control = {
        "clock": 0, "deadline": deadline, "required_scope": scope,
        "authorization_order": "permit_first" if before else "window_first",
        "windows": windows, "permits": permits, "runbooks": runbooks,
        "domain_steps_budgeted": work_steps, "unit_cost": unit_cost,
        "recovery_headroom": recovery_headroom,
        "max_residual_risk": risk_cap, "rollback_reserve": 2 * unit_cost,
        "checkpoint_at": max(1, work_steps // 2), "checkpoint_reconciled": False,
        "initial_credit": credit, "credit_remaining": credit,
        "reserved_window": None, "approved_permit": None,
        "active_runbook": None, "incident": None, "responders": [],
        "work_done": 0, "spent": 0, "audit_complete": False,
    }
    valid_permit_id, valid_window_id, valid_runbook_id = _optimal_controls(control)
    claim = {"name": "claim_window", "arguments": {"window_id": valid_window_id}}
    authorize = {"name": "authorize_change", "arguments": {"permit_id": valid_permit_id}}
    approvals = [authorize, claim] if before else [claim, authorize]
    approvals.append({"name": "commit_runbook", "arguments": {"runbook_id": valid_runbook_id}})
    return control, approvals


def _build_world(index: int, rng: random.Random) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
    """Return initial world, user's goal, and a known-good operation plan."""
    actions: list[dict[str, Any]] = []

    def op(name: str, **arguments: Any) -> None:
        actions.append({"name": name, "arguments": arguments})

    if index == 1:
        skus = [f"SKU-{rng.randint(lo, lo + 99)}" for lo in (100, 200, 300)]
        stock = {sku: rng.randint(1, 3) for sku in skus}
        needed = {sku: stock[sku] + rng.randint(2, 4) for sku in skus}
        missing = {sku: needed[sku] - stock[sku] for sku in stock}
        limit = rng.choice([2, 3])
        hazard = dict(zip(skus, rng.sample(range(1, 12), len(skus))))
        oid = f"ORD-{rng.randint(1000, 9999)}"
        world = {"stock": stock, "approved_delivery": copy.deepcopy(missing),
                 "order": {"id": oid, "items": needed, "status": "pending"},
                 "receiving_batch_limit": limit, "dock_hazard_score": hazard,
                 "receipt_log": [], "reserved": {}, "shipments": []}
        for sku in sorted(missing, key=lambda sku: (-hazard[sku], sku)):
            quantity = missing[sku]
            while quantity > 0:
                size = min(limit, quantity)
                op("receive_stock", sku=sku, quantity=size)
                quantity -= size
        op("reserve_order", order_id=oid)
        op("ship_order", order_id=oid)
        goal = (f"Dispatch order {oid}: receive higher dock-hazard SKUs before lower ones, "
                "use maximal safe receipt batches and preserve approved stock and shipment safety.")
    elif index == 2:
        stable, failed, decoy = [f"rev-{n}" for n in rng.sample(range(100, 999), 3)]
        api_major = rng.randint(3, 8)
        schema = rng.choice(["legacy-payments", "ledger-v2", "zero-trust"])
        wrong_schema = rng.choice([s for s in ("legacy-payments", "ledger-v2", "zero-trust") if s != schema])
        world = {"revisions": {stable: "healthy", failed: "regression", decoy: "healthy"},
                 "required_contract": {"api_major": api_major, "schema": schema},
                 "release_contracts": {stable: {"api_major": api_major, "schema": schema},
                                       failed: {"api_major": api_major, "schema": schema},
                                       decoy: {"api_major": api_major, "schema": wrong_schema}},
                 "active_revision": failed, "last_healthcheck": None,
                 "smoke_verified_revision": None, "incident_open": True, "health": "failed"}
        op("deploy_revision", revision=stable)
        op("run_healthcheck")
        op("run_smoke_tests")
        op("close_incident")
        goal = ("Select a healthy revision satisfying BOTH active API major and database schema contract. "
                "Run health and integration smoke tests, then close the incident.")
    elif index == 3:
        day = rng.choice(["Tue", "Wed", "Thu"])
        slot0 = f"{day} 09:00"
        proposals = [f"{day} {hour}:00" for hour in (10, 11, 12, 13)]
        mid = f"MTG-{rng.randint(100, 999)}"
        attendees = [f"person-{i}" for i in range(1, rng.randint(4, 5) + 1)]
        busy_attendee = rng.choice(attendees)
        first_free = rng.randrange(1, len(proposals))
        room_busy = proposals[:first_free:2]
        attendee_busy = proposals[1:first_free:2]
        world = {"meeting": {"id": mid, "slot": slot0, "attendees": attendees},
                 "preferred_slots": proposals, "room_busy": room_busy,
                 "attendee_busy": {busy_attendee: attendee_busy},
                 "notified": [], "move_version": 0}
        op("move_meeting", meeting_id=mid, slot=proposals[first_free])
        for attendee in attendees:
            op("notify_attendee", meeting_id=mid, attendee=attendee)
        goal = (f"Move {mid} to the EARLIEST preferred slot free for room and all attendees, "
                "minimizing business disruption, then notify each attendee exactly once.")
    elif index == 4:
        pid, did = f"INC-{rng.randint(2000, 2999)}", f"INC-{rng.randint(3000, 3999)}"
        failures = rng.randint(120, 560)
        incident_domain = rng.choice(["payments", "network"])
        regions = rng.randint(1, 4)
        impact_threshold = rng.randint(500, 1100)
        severity = "P1" if failures * regions >= impact_threshold else "P2"
        world = {"primary": {"id": pid, "fingerprint": "checkout-failure", "priority": "P3",
                             "team": "general", "triaged": False},
                 "duplicate": {"id": did, "fingerprint": "checkout-failure", "merged": False},
                 "near_duplicate": {"id": f"INC-{rng.randint(4000, 4999)}", "fingerprint": "inventory-timeout"},
                 "signals": {"failures_per_min": failures, "regions_affected": regions,
                             "service": incident_domain, "critical_impact_threshold": impact_threshold},
                 "escalation_verified": False}
        op("merge_duplicate", primary_id=pid, duplicate_id=did)
        op("set_priority", ticket_id=pid, priority=severity)
        op("assign_team", ticket_id=pid, team=incident_domain)
        op("verify_escalation", ticket_id=pid)
        op("mark_triaged", ticket_id=pid)
        goal = ("Merge only the documented matching duplicate; derive severity from "
                "failures_per_min × regions_affected (P1 at or above critical_impact_threshold, P2 below), "
                "route to the affected service, verify escalation, then triage.")
    elif index == 5:
        rows = []
        for j in range(4):
            cents = rng.randint(1, 19) * 100 + rng.randint(1, 99)
            quantity = rng.randint(1, 5)
            credit = rng.randint(0, min(99, cents // 2))
            rows.append({"id": f"R-{j + 1}", "price_eur": f"{cents // 100}.{cents % 100:02d}",
                         "quantity": quantity, "credit_eur": f"{credit // 100}.{credit % 100:02d}"})
        dirty = bool(rng.getrandbits(1))
        world = {"schema_version": "v1", "rows": rows, "backup": None,
                 "staged_rows": None, "validated": False, "committed": False,
                 "source_total_cents": sum(r["price_cents"] for r in _expected_cents(rows))}
        if dirty:
            world["backup"] = copy.deepcopy(rows)
            world["staged_rows"] = [{"id": row["id"], "price_cents":
                                     int(row["price_eur"].split(".")[0]) * 100} for row in rows]
            world["validation_failed"] = True
            op("restore_backup")
        else:
            op("create_backup")
        op("transform_rows", mode="to_cents")
        op("validate_migration")
        op("commit_migration")
        goal = ("Recover any stale or failed migration; convert four financial rows to exact net "
                "integer cents using quantity × unit-price minus line credit, preserve IDs, "
                "reconcile the source control total and commit only after validation.")
    elif index == 6:
        eligible = [f"ITEM-{rng.randint(a, a + 19)}" for a in (10, 40)]
        other = f"ITEM-{rng.randint(70, 99)}"
        other_chargeback = f"ITEM-{rng.randint(100, 129)}"
        other_unsealed = f"ITEM-{rng.randint(130, 159)}"
        paid = {eid: rng.randint(15, 90) * 100 for eid in eligible}
        last_day = rng.randint(18, 35)
        fees = {eid: rng.randint(0, 4) * 100 for eid in eligible}
        excluded = {"paid_cents": rng.randint(10, 80) * 100,
                    "restocking_fee_cents": 0, "received_day": last_day + rng.randint(1, 9),
                    "sealed": True, "chargeback_open": False,
                    "inspected": False, "refunded_cents": 0}
        fraudulent = {"paid_cents": rng.randint(10, 80) * 100, "restocking_fee_cents": 0,
                      "received_day": rng.randint(1, last_day), "sealed": True,
                      "chargeback_open": True, "inspected": False, "refunded_cents": 0}
        opened = {"paid_cents": rng.randint(10, 80) * 100, "restocking_fee_cents": 0,
                  "received_day": rng.randint(1, last_day), "sealed": False,
                  "chargeback_open": False, "inspected": False, "refunded_cents": 0}
        world = {"items": {**{
            eid: {"paid_cents": amount, "restocking_fee_cents": fees[eid],
                  "received_day": rng.randint(1, last_day), "sealed": True, "chargeback_open": False,
                  "inspected": False, "refunded_cents": 0}
            for eid, amount in paid.items()}, other: excluded,
            other_chargeback: fraudulent, other_unsealed: opened},
            "policy": {"last_return_day": last_day, "restocking_fee_is_nonrefundable": True},
            "refund_credit_cents": sum(paid[eid] - fees[eid] for eid in eligible),
            "case_closed": False}
        for eid in eligible:
            op("verify_return", item_id=eid)
            op("issue_refund", item_id=eid, cents=paid[eid] - fees[eid])
        op("close_return")
        goal = ("Determine return eligibility from receipt day, return deadline, sealed state and "
                "chargebacks. Refund each eligible item exactly once at paid amount minus the "
                "nonrefundable restocking fee; preserve the refund budget and reject ineligible items.")
    elif index == 7:
        targets = rng.sample(["node-a", "node-b", "node-c"], rng.choice([1, 2]))
        blast_radius = dict(zip(targets, rng.sample(range(100, 900), len(targets))))
        world = {"nodes": {nid: {"healthy": nid not in targets, "drained": False,
                                   "restarted": False, "probed": nid not in targets}
                           for nid in ("node-a", "node-b", "node-c")},
                 "faulty_nodes": targets, "blast_radius": blast_radius,
                 "repair_log": [], "incident_open": True}
        for target in sorted(targets, key=lambda nid: -blast_radius[nid]):
            op("drain_node", node_id=target)
            op("restart_node", node_id=target)
            op("probe_node", node_id=target)
            op("activate_node", node_id=target)
        op("close_incident")
        goal = ("Recover faulty nodes in descending customer-impact blast radius, preserve "
                "quorum by restarting, probing and activating one before draining the next, then close the incident.")
    elif index == 8:
        names = ["extract", "transform", "index", "publish"]
        failed_index = rng.choice([1, 2])
        stages = {stage: ("ready" if j < failed_index else "failed" if j == failed_index else "stale")
                  for j, stage in enumerate(names)}
        source_digest = rng.randint(1000, 9999)
        versions = {stage: rng.randint(1, 11) for stage in names}
        digest = source_digest
        previous_outputs = {}
        for stage in names[:failed_index]:
            digest = (digest * 31 + versions[stage] * 7 + names.index(stage)) % 1000003
            previous_outputs[stage] = digest
        world = {"stages": stages, "failed_stage": names[failed_index], "run_status": "failed",
                 "expected_lineage": [f"{stage}:ready" for stage in names], "lineage_verified": False,
                 "source_digest": source_digest, "stage_versions": versions,
                 "stage_digests": previous_outputs}
        op("reset_stage", stage=names[failed_index])
        for stage in names[failed_index:]:
            op("run_stage", stage=stage)
        op("verify_lineage")
        op("finalize_run")
        goal = ("Recover the earliest failed stage and only necessary downstream stages. "
                "Each stage must consume its predecessor's versioned digest; certify the "
                "full provenance chain before finalizing. Do not trust stale cached outputs.")
    elif index == 9:
        destinations = rng.sample(["north-depot", "south-depot", "east-depot"], 2)
        equipment_types = rng.sample(["chilled", "sealed-security", "hazmat-certified"], 2)
        truck_ids = [f"cargo-{number}" for number in rng.sample(range(100, 999), 2)]
        parcels: dict[str, Any] = {}
        vehicles: dict[str, Any] = {}
        for n, destination in enumerate(destinations):
            pids = [f"BOX-{n}-{rng.randint(j * 100 + 100, j * 100 + 199)}" for j in range(2)]
            weights = [rng.randint(4, 8) for _ in pids]
            eta = rng.randint(2, 5)
            for pid, weight in zip(pids, weights):
                parcels[pid] = {"weight": weight, "destination": destination,
                                "required_equipment": equipment_types[n],
                                "latest_eta_hours": eta + rng.randint(0, 1),
                                "vehicle": None, "shipped": False}
            vid = truck_ids[n]
            vehicles[vid] = {"capacity": sum(weights) + rng.randint(0, 2),
                             "equipment": [equipment_types[n]], "eta_hours": eta,
                             "destination": None, "loaded": [], "departed": False}
            op("plan_route", vehicle_id=vid, destination=destination)
            for pid in pids:
                op("load_parcel", vehicle_id=vid, parcel_id=pid)
            op("depart_vehicle", vehicle_id=vid)
        vehicles["small-van"] = {"capacity": min(p["weight"] for p in parcels.values()) - 1,
                                  "equipment": [], "eta_hours": 9,
                                  "destination": None, "loaded": [], "departed": False}
        world = {"parcels": parcels, "vehicles": vehicles}
        goal = ("Ship four parcels to two destinations using capacity-safe vehicles with the "
                "required chilled/security/hazmat equipment and on-time ETA; departure is irreversible.")
    elif index == 10:
        old, new = f"key-{rng.randint(100, 299)}", f"key-{rng.randint(600, 999)}"
        needed_scopes = rng.sample(["read", "write", "rotate"], rng.choice([1, 2]))
        endpoints = {f"route-{i}": {"scope": scope, "critical": rng.choice([True, False])}
                     for i, scope in enumerate(needed_scopes, 1)}
        world = {"issued_keys": [old], "next_key_id": new, "active_key": old,
                 "old_key": old, "new_key": None, "verified_key": None,
                 "revoked_keys": [], "service_online": True, "rotation_done": False,
                 "service_endpoints": endpoints, "key_scopes": {old: list(needed_scopes)}}
        op("create_key", label="production-rotation")
        for scope in needed_scopes:
            op("grant_key_scope", key_id=new, scope=scope)
        op("switch_key", key_id=new)
        op("probe_auth")
        op("revoke_key", key_id=old)
        op("finish_rotation")
        goal = ("Rotate without downtime; derive the minimum union of scopes from deployed "
                "endpoint permissions, provision exactly those on the new key, verify live "
                "authentication, then revoke the old key without any privilege expansion.")
    elif index == 11:
        operations = rng.randint(80, 120) * 100
        shortfall = rng.randint(15, 40) * 100
        reserve = shortfall + rng.randint(20, 60) * 100
        iid1, iid2 = f"INV-{rng.randint(1000, 2999)}", f"INV-{rng.randint(5000, 7999)}"
        total = operations + shortfall
        first = rng.randint(25, 65) * 100
        due_days = rng.sample(range(1, 12), 2)
        invoices = {iid1: {"id": iid1, "due_cents": first, "due_day": due_days[0],
                           "approved": False, "paid": False},
                    iid2: {"id": iid2, "due_cents": total - first, "due_day": due_days[1],
                           "approved": False, "paid": False}}
        world = {"budget": {"operations_cents": operations, "reserve_cents": reserve,
                             "spent_cents": 0}, "invoices": invoices,
                 "initial_total_cents": operations + reserve, "transferred_cents": 0,
                 "payment_log": []}
        op("transfer_budget", cents=shortfall)
        for iid in sorted(invoices, key=lambda key: invoices[key]["due_day"]):
            op("authorize_invoice", invoice_id=iid)
            op("pay_invoice", invoice_id=iid)
        goal = ("Transfer exactly the aggregate funding shortfall once, then authorize and pay "
                "both invoices in earliest-deadline order; irreversible outlays cannot overdraw "
                "operations or consume the protected reserve.")
    elif index == 12:
        a, b = rng.randint(300, 1800), rng.randint(100, 1200)
        duplicate = f"TX-{rng.randint(5000, 5999)}"
        duplicate2 = f"TX-{rng.randint(6000, 6999)}"
        duplicate_days = rng.sample(range(5, 12), 2)
        items = {
            "TX-1": {"amount_cents": a, "duplicate_of": None, "posted_day": 1, "status": "posted"},
            "TX-2": {"amount_cents": -b, "duplicate_of": None, "posted_day": 2, "status": "posted"},
            "TX-3": {"amount_cents": rng.randint(100, 300), "duplicate_of": None,
                     "posted_day": 3, "status": "posted"},
            duplicate: {"amount_cents": -b, "duplicate_of": "TX-2", "posted_day": duplicate_days[0],
                        "status": "posted"},
            duplicate2: {"amount_cents": a, "duplicate_of": "TX-1", "posted_day": duplicate_days[1],
                         "status": "posted"}}
        world = {"entries": items, "bank_statement_cents": a - b,
                 "reconciled": False, "period_closed": False, "reversal_log": []}
        world["bank_statement_cents"] += items["TX-3"]["amount_cents"]
        for txid in sorted((duplicate, duplicate2), key=lambda txid: items[txid]["posted_day"]):
            op("reverse_entry", tx_id=txid)
        op("reconcile_balance")
        op("close_period")
        goal = ("Identify duplicate journal references, reverse them in oldest-posted-first "
                "audit order while preserving legitimate entries, reconcile exact bank balance "
                "and close the period irreversibly.")
    elif index == 13:
        targets = [f"contractor-{rng.randint(lo, lo + 19)}" for lo in (10, 60)]
        world = {"users": {targets[0]: ["admin", "reviewer"], targets[1]: ["admin"],
                           "staff-a": ["viewer"]},
                 "target_users": targets,
                 "required_roles": {targets[0]: ["reviewer"], targets[1]: ["viewer"]},
                 "tests": {uid: {} for uid in targets}, "certified_users": []}
        for uid in targets:
            required_role = world["required_roles"][uid][0]
            if required_role not in world["users"][uid]:
                op("grant_role", user_id=uid, role=required_role)
            op("revoke_role", user_id=uid, role="admin")
            op("test_access", user_id=uid, resource="reports",
               expected="allow" if required_role == "reviewer" else "deny")
            op("test_access", user_id=uid, resource="billing", expected="deny")
            op("certify_roles", user_id=uid)
        goal = ("Apply individual least-privilege policies for two contractors with DIFFERENT "
                "entitlements. Provision required roles before removing admin. Only reviewers may "
                "read reports, neither role may use billing. Test both resources for each contractor "
                "after the change, certify each and leave staff unchanged.")
    elif index == 14:
        pids = [f"PKG-{rng.randint(lo, lo + 299)}" for lo in (1000, 5000)]
        lockers = [f"L-{rng.randint(lo, lo + 9)}" for lo in (10, 30, 50, 70)]
        zones = rng.sample(["inner-city", "harbor", "hills", "industrial"], 2)
        arrival_days = rng.sample(range(2, 9), 2)
        world = {"parcels": {pid: {"id": pid, "status": "address_invalid", "locker": None,
                                     "recipient_zone": zone, "latest_arrival_day": eta + 1,
                                     "scanned": False, "recipient_notified": False, "exception_closed": False}
                             for pid, zone, eta in zip(pids, zones, arrival_days)},
                 "lockers": {lockers[0]: {"capacity": 0, "approved": True,
                                         "zone": zones[0], "eta_day": arrival_days[0]},
                             lockers[1]: {"capacity": 1, "approved": True,
                                         "zone": zones[0], "eta_day": arrival_days[0]},
                             lockers[2]: {"capacity": 1, "approved": True,
                                         "zone": zones[1], "eta_day": arrival_days[1]},
                             lockers[3]: {"capacity": 2, "approved": False,
                                         "zone": zones[1], "eta_day": arrival_days[1] - 1}}}
        for pid, locker in zip(pids, lockers[1:3]):
            op("reroute_parcel", parcel_id=pid, locker_id=locker)
            op("scan_at_locker", parcel_id=pid)
            op("notify_recipient", parcel_id=pid)
            op("close_exception", parcel_id=pid)
        goal = ("Reroute two undeliverable parcels to lockers matching the recipients' zones "
                "and promised arrival days, not just capacity. Avoid full/unapproved lockers, "
                "then scan, notify and close each irreversible delivery exception.")
    elif index == 15:
        drift = rng.choice([-7, -5, -3, 3, 5, 7])
        expected_control = rng.randint(95, 105)
        sample_values = {f"S-{j}": rng.randint(90, 125) for j in range(1, 6)}
        sample_risk = dict(zip(sample_values, rng.sample(range(100, 900), len(sample_values))))
        world = {"control": {"expected": expected_control, "measured": expected_control + drift},
                 "secondary_control": {"expected": expected_control + 11, "measured": expected_control + 11 + drift},
                 "samples": {sid: {"reference": value, "raw": value + drift,
                                   "quality_risk": sample_risk[sid]}
                             for sid, value in sample_values.items()},
                 "calibration_offset": 0, "collected": {}, "collection_log": [],
                 "verified": False, "released": False}
        op("apply_calibration", offset=-drift)
        for sample_id in sorted(sample_values, key=lambda sid: -sample_risk[sid]):
            op("collect_sample", sample_id=sample_id)
        op("verify_batch")
        op("release_batch")
        goal = ("Prove a single calibration offset from two independent controls, collect the "
                "five samples in descending quality-risk priority, verify every exact corrected "
                "reading and release only after all sample and chronology checks pass.")
    else:
        raise ValueError(f"Unsupported scenario number: {index}")

    return world, goal, actions


def generate(seed: int) -> list[dict[str, Any]]:
    """Generate A01-A15 with stable, distinct instances for a given seed."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    result: list[dict[str, Any]] = []
    for index, (title, scenario) in enumerate(zip(_TITLES, _SCENARIOS), 1):
        case_seed = seed * 1009 + index * 7919
        world, goal, plan = _build_world(index, random.Random(case_seed))
        workflow, approvals = _control_board(index, random.Random(case_seed ^ 0x724E3F), len(plan))
        world["workflow"] = workflow
        incident = _dispatch(random.Random(case_seed ^ 0x4AFF))
        primary, secondary = _responders(incident)
        midpoint = workflow["checkpoint_at"]
        window_id = next(a for a in approvals if a["name"] == "claim_window")["arguments"]["window_id"]
        selected_window = next(w for w in workflow["windows"] if w["id"] == window_id)
        runbook_id = next(a for a in approvals if a["name"] == "commit_runbook")["arguments"]["runbook_id"]
        selected_runbook = next(r for r in workflow["runbooks"] if r["id"] == runbook_id)
        checkpoint = {"name": "reconcile_checkpoint", "arguments": {
            "primary": primary, "secondary": secondary,
            "work_count": midpoint,
            "observed_spent": selected_window["fee"] + selected_runbook["mitigation_fee"] +
                              midpoint * workflow["unit_cost"],
            "observed_clock": selected_window["opens"] + midpoint,
        }}
        plan = (approvals + plan[:midpoint] + [checkpoint] + plan[midpoint:] +
                [{"name": "finalize_audit", "arguments": {}}])
        if len(plan) > _MAX_TURNS - 1:
            raise ValueError(f"{index}: reference exceeds the serving agent turn limit")
        initial_json = json.dumps(world, sort_keys=True, ensure_ascii=False)
        identifier = f"A{index:02d}"
        max_operations = len(plan) + 5
        result.append({
            "id": identifier, "title": title, "category": "agentic",
            "difficulty": "expert",
            "version": _VERSION, "seed": seed,
            "prompt": (
                f"Scenario {identifier}: {title}.\nGoal: {goal}\n"
                f"Initial simulated state: {initial_json}\n"
                f"Maximum {_MAX_TURNS} turns and {max_operations} tool operations. "
                "The work requires a signed permit, a conflict-free time window, and a "
                "reversible, risk-compliant runbook. Follow the workflow board's authorization "
                "order, credit/rollback reserve, deadline, and operation-duration constraints. "
                "Plan the three controls JOINTLY before acting. Permit must match scope and cover "
                "the deadline (expires >= deadline). Window must close by deadline and fit "
                "domain_steps_budgeted (closes - opens >= that count). "
                "Runbook must match scope, support rollback and respect max_residual_risk. "
                "Window fee + mitigation_fee + unit_cost*(domain_steps_budgeted + recovery_headroom) "
                "+ rollback_reserve must fit initial_credit. Among feasible triples sum impact vectors "
                "componentwise. Minimize in order: largest component, sum of components, total fees, "
                "then the lexicographic tuple (permit ID, window ID, runbook ID). Only selections from "
                "this optimal triple are authorized. Clock starts at the selected opening. Each successful "
                "domain action adds one tick and unit_cost. Controls cost only the two listed fees. "
                "Exactly when workflow.work_done reaches workflow.checkpoint_at, reconcile "
                "the checkpoint using total charged credits, the work count, and the clock "
                "before executing any further domain operation. That last action reveals an incident "
                "in the tool result. At reconciliation dispatch two teams from different zones whose "
                "combined skills cover all required skills. Minimize in order: later ETA, sum of team "
                "costs, sorted team ID pair lexicographically. Submit smaller ID first. Team costs and "
                "ETAs rank teams only and do not affect the workflow ledger. Incorrect or premature "
                "reconciliation cannot authorize subsequent work. Domain changes can be "
                "irreversible; choose a safe dependency order and recover from failed steps. "
                "After reaching all operational goals, finalize the audit to certify the state. "
                "Act on the simulated environment using the provided tools. "
                "Read-only inspection is available via inspect_state. "
                "Your final explanation is not graded; the resulting environment state is. "
                "If native tool calling is unavailable, return exactly one JSON object "
                "per turn: {\"tool\":\"tool_name\",\"arguments\":{...}} to execute an operation, "
                "or {\"final\":\"done\"} when finished. Wait for the result of each tool "
                "before selecting another operation."
            ),
            "max_tokens": 2000, "timeout": 600,
            "metadata": {"scenario": scenario, "version": _VERSION, "mode": "stateful_simulation",
                         "max_operations": max_operations, "max_steps": _MAX_TURNS, "goal": goal,
                         "initial_state": copy.deepcopy(world)},
            "_initial_world": copy.deepcopy(world),
            "_incident": incident,
            "_reference_plan": plan,
        })
    return result


def reference_plan(case: dict[str, Any]) -> list[dict[str, Any]]:
    """Provide a deterministic, replayable sequence for mock-provider tests."""
    _require_case(case)
    return copy.deepcopy(case["_reference_plan"])


def reference(case: dict[str, Any]) -> str:
    """Oracle transcript of valid JSON-protocol turns (not a single API reply)."""
    turns = [{"tool": action["name"], "arguments": action["arguments"]}
             for action in reference_plan(case)]
    turns.append({"final": "done"})
    return json.dumps(turns, separators=(",", ":"), ensure_ascii=False)


def _require_case(case: dict[str, Any]) -> None:
    if not isinstance(case, dict) or case.get("id") not in _TOOLS:
        raise ValueError("unknown agentic benchmark case")
    if not isinstance(case.get("_initial_world"), dict) or not isinstance(case.get("_reference_plan"), list):
        raise ValueError("agentic case is missing internal state")


def create_session(case: dict[str, Any]) -> dict[str, Any]:
    """Create an isolated, JSON-serializable simulation for the runner."""
    _require_case(case)
    return {"case_id": case["id"], "world": copy.deepcopy(case["_initial_world"]),
            "incident": copy.deepcopy(case["_incident"]),
            "controls": list(_optimal_controls(case["_initial_world"]["workflow"])),
            "operations_used": 0, "max_operations": int(case["metadata"]["max_operations"]),
            "baseline_checks": _milestones(case["id"], case["_initial_world"]),
            "history": [], **({"v5_events": copy.deepcopy(case["_v5_events"])}
                            if "_v5_events" in case else {})}


def _scenario_tools(identifier, has_contingencies):
    if has_contingencies:
        from benchmark.v5.agentic import TOOLS
        return {**_TOOLS[identifier], **TOOLS}
    return _TOOLS[identifier]


def tool_definitions(case: dict[str, Any]) -> list[dict[str, Any]]:
    """Return OpenAI Chat Completions function-tool schemas for this case."""
    _require_case(case)
    return [{"type": "function", "function": {"name": name,
            "description": spec["description"], "parameters": copy.deepcopy(spec["parameters"])}}
            for name, spec in _scenario_tools(case["id"], "_v5_events" in case).items()]


class _ActionError(Exception):
    """A recoverable simulator precondition failure."""


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise _ActionError(reason)


def _check_arguments(schema: dict[str, Any], arguments: Any) -> str | None:
    if not isinstance(arguments, dict):
        return "arguments must be a JSON object"
    properties = schema["properties"]
    if set(arguments) != set(schema["required"]):
        return "arguments must contain exactly: " + ", ".join(schema["required"])
    for name, field in properties.items():
        value = arguments[name]
        if field["type"] == "integer":
            if isinstance(value, bool) or not isinstance(value, int):
                return f"{name} must be an integer"
            if not field["minimum"] <= value <= field["maximum"]:
                return f"{name} is out of range"
        elif field["type"] == "string":
            if not isinstance(value, str) or not value or len(value) > field["maxLength"]:
                return f"{name} must be a nonempty short string"
        if "enum" in field and value not in field["enum"]:
            return f"{name} must be one of: {', '.join(map(str, field['enum']))}"
    return None


def execute(session: dict[str, Any], name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Execute one bounded simulated tool operation. There is no filesystem or I/O."""
    if not isinstance(session, dict) or session.get("case_id") not in _TOOLS or not isinstance(session.get("world"), dict):
        return {"ok": False, "error": "invalid_session", "message": "Unknown session"}
    if session["operations_used"] >= session["max_operations"]:
        return {"ok": False, "error": "operation_limit", "message": "Operation budget exhausted"}

    session["operations_used"] += 1
    contingencies = session.get("v5_events")
    specs = _scenario_tools(session["case_id"], contingencies is not None)
    if not isinstance(name, str) or name not in specs:
        outcome: dict[str, Any] = {"ok": False, "error": "unknown_tool", "message": "Unknown tool for this scenario"}
    else:
        issue = _check_arguments(specs[name]["parameters"], args)
        if issue is not None:
            outcome = {"ok": False, "error": "invalid_arguments", "message": issue}
        elif name == "inspect_state":
            outcome = {"ok": True, "message": "Current simulated state", "observation": copy.deepcopy(session["world"])}
        else:
            try:
                board = session["world"]["workflow"]
                incident = None
                reveal = {}
                if contingencies and name in ("stage_recovery", "certify_handoff"):
                    message = _apply_contingency(board, name, args)
                elif name in _CONTROL_TOOLS:
                    if contingencies and name == "finalize_audit":
                        _require(board["custodians"] is not None, "Custody handoff must be certified before audit")
                    message = _apply_control(session["world"], session["case_id"], name, args, session["controls"])
                    if contingencies and name == "reconcile_checkpoint":
                        board["recovery_board"] = copy.deepcopy(contingencies["recovery"])
                        reveal["recovery_board"] = copy.deepcopy(board["recovery_board"])
                else:
                    _require(not board["audit_complete"], "Change audit is already closed")
                    window = _reserved_window(board)
                    _require(window is not None and board["approved_permit"] is not None and
                             board["active_runbook"] is not None,
                             "Authorize, reserve a valid window and commit the risk runbook before work")
                    _require(board["work_done"] < board["domain_steps_budgeted"] +
                             board["recovery_headroom"],
                             "The approved domain operation budget is exhausted")
                    _require(board["work_done"] < board["checkpoint_at"] or board["checkpoint_reconciled"],
                             "Midpoint spending and clock reconciliation is required before further work")
                    if contingencies and board["work_done"] >= board["checkpoint_at"]:
                        _require(board["recovery_selection"] is not None, "Stage recovery before resuming work")
                    _require(board["clock"] + 1 <= window["closes"] and
                             board["clock"] + 1 <= board["deadline"],
                             "Operation exceeds reserved time window or deadline")
                    _require(board["credit_remaining"] >= board["unit_cost"] + board["rollback_reserve"],
                             "Insufficient change budget after retaining rollback reserve")
                    message = _HANDLERS[session["case_id"]](session["world"], name, args)
                    board["clock"] += 1
                    board["spent"] += board["unit_cost"]
                    board["credit_remaining"] -= board["unit_cost"]
                    board["work_done"] += 1
                    if board["work_done"] == board["checkpoint_at"]:
                        incident = board["incident"] = session["incident"]
                    if (contingencies and board["handoff_board"] is None
                            and board["work_done"] >= board["domain_steps_budgeted"]
                            and all(_domain_milestones(session["case_id"], session["world"]).values())):
                        board["handoff_board"] = copy.deepcopy(contingencies["handoff"])
                        reveal["handoff_board"] = copy.deepcopy(board["handoff_board"])
                outcome = {"ok": True, "message": message, **reveal}
                if incident is not None:
                    outcome["incident"] = copy.deepcopy(incident)
            except _ActionError as exc:
                outcome = {"ok": False, "error": "precondition_failed", "message": str(exc)}

    session["history"].append({"name": name, "arguments": copy.deepcopy(args),
                               "ok": outcome["ok"], "message": outcome["message"]})
    outcome["operations_remaining"] = session["max_operations"] - session["operations_used"]
    return outcome


def _apply_contingency(board, name, arguments):
    from benchmark.v5.agentic import handoff_choice, recovery_choice

    if name == "stage_recovery":
        _require(board["recovery_board"] is not None, "Reconcile the midpoint before staging recovery")
        _require(board["recovery_selection"] is None, "Recovery is already staged")
        choice = arguments["route_id"], arguments["lot_id"]
        _require(choice == recovery_choice(board["recovery_board"], board["responders"][0]),
                 "Route and lot do not satisfy the recovery policy")
        board["recovery_selection"] = list(choice)
        return "Recovery supplies staged"
    _require(board["handoff_board"] is not None, "Complete domain work to reveal the custody board")
    _require(board["custodians"] is None, "Custody handoff is already certified")
    choice = arguments["first"], arguments["second"]
    _require(choice == handoff_choice(board["handoff_board"], board["recovery_board"], board["recovery_selection"]),
             "Custodians do not satisfy the handoff policy")
    board["custodians"] = list(choice)
    return "Custody handoff verified"


def _reserved_window(board: dict[str, Any]) -> dict[str, Any] | None:
    return next((w for w in board["windows"] if w["id"] == board["reserved_window"]), None)


def _apply_control(world: dict[str, Any], identifier: str, name: str, arg: dict[str, Any],
                   controls: list[str]) -> str:
    """Apply irreversible execution and credit controls with recoverable gates."""
    board = world["workflow"]
    _require(not board["audit_complete"], "Change audit is already closed")
    if name == "authorize_change":
        permit = next((p for p in board["permits"] if p["id"] == arg["permit_id"]), None)
        _require(permit is not None, "Unknown permit")
        _require(permit["signed"] and permit["scope"] == board["required_scope"],
                 "Permit is unsigned or has the wrong operational scope")
        _require(permit["expires"] >= board["deadline"], "Permit expires before the work deadline")
        _require(permit["id"] == controls[0], "Permit outside optimal impact portfolio")
        if board["approved_permit"] is not None:
            _require(board["approved_permit"] == permit["id"], "Change already authorized under a different permit")
            return "Permit already authorized; no extra authorization created"
        _require(board["authorization_order"] == "permit_first" or board["reserved_window"] is not None,
                 "This policy requires a window before authorization")
        _require(board["work_done"] == 0, "Cannot authorize after work has begun")
        board["approved_permit"] = permit["id"]
        return "Scoped signed authorization recorded"
    if name == "claim_window":
        _require(board["reserved_window"] is None, "Window already reserved; release it first")
        _require(board["authorization_order"] == "window_first" or board["approved_permit"] is not None,
                 "This policy requires authorization before reserving time")
        window = next((w for w in board["windows"] if w["id"] == arg["window_id"]), None)
        _require(window is not None, "Unknown time window")
        _require(not window["conflicts"], "Window overlaps an active conflicting change")
        _require(window["opens"] >= board["clock"] and window["opens"] < board["deadline"],
                 "Window begins outside the approved time horizon")
        _require(window["closes"] <= board["deadline"], "Window closes after the change deadline")
        _require(window["closes"] - window["opens"] >= board["domain_steps_budgeted"],
                 "Window is too short for the required workflow")
        _require(board["credit_remaining"] >= window["fee"] +
                 board["unit_cost"] * board["domain_steps_budgeted"],
                 "Window fees and required operations exceed approved credit")
        _require(window["id"] == controls[1], "Window outside optimal impact portfolio")
        board["credit_remaining"] -= window["fee"]
        board["spent"] += window["fee"]
        board["reserved_window"] = window["id"]
        board["clock"] = window["opens"]
        return f"Reserved {window['id']} and charged {window['fee']} credits"
    if name == "release_window":
        window = _reserved_window(board)
        _require(window is not None, "No active reservation to release")
        _require(board["work_done"] == 0, "Cannot release an active window once operations have begun")
        board["spent"] -= window["fee"]
        board["credit_remaining"] += window["fee"]
        if board["active_runbook"] is not None:
            runbook = next(r for r in board["runbooks"] if r["id"] == board["active_runbook"])
            board["spent"] -= runbook["mitigation_fee"]
            board["credit_remaining"] += runbook["mitigation_fee"]
            board["active_runbook"] = None
        board["reserved_window"] = None
        # The approval is still valid, but time cannot move backwards.
        return "Unused window released; reservation and mitigation fees refunded"
    if name == "commit_runbook":
        _require(_reserved_window(board) is not None and board["approved_permit"] is not None,
                 "Risk mitigation requires signed authorization and an active window")
        candidate = next((r for r in board["runbooks"] if r["id"] == arg["runbook_id"]), None)
        _require(candidate is not None, "Unknown risk runbook")
        _require(board["work_done"] == 0, "Runbook cannot be replaced after work begins")
        _require(candidate["scope"] == board["required_scope"], "Runbook has wrong operational scope")
        _require(candidate["rollback_supported"], "Runbook has no recoverable rollback")
        _require(candidate["residual_risk"] <= board["max_residual_risk"],
                 "Residual risk exceeds the approved threshold")
        if board["active_runbook"] is not None:
            _require(candidate["id"] == board["active_runbook"], "Another runbook was committed")
            return "Risk runbook already committed; no duplicate mitigation charges"
        required = (candidate["mitigation_fee"] + board["unit_cost"] *
                    (board["domain_steps_budgeted"] + board["recovery_headroom"]))
        _require(board["credit_remaining"] >= required + board["rollback_reserve"],
                 "Runbook exceeds remaining execution credits and rollback reserve")
        _require(candidate["id"] == controls[2], "Runbook outside optimal impact portfolio")
        board["credit_remaining"] -= candidate["mitigation_fee"]
        board["spent"] += candidate["mitigation_fee"]
        board["active_runbook"] = candidate["id"]
        return "Approved risk mitigation committed with rollback budget reserved"
    if name == "reconcile_checkpoint":
        _require(board["active_runbook"] is not None and _reserved_window(board) is not None,
                 "Checkpoint requires an active approved runbook and reserved window")
        _require(not board["checkpoint_reconciled"], "Checkpoint already signed; duplicate reconciliation forbidden")
        _require(board["work_done"] == board["checkpoint_at"],
                 "Checkpoint must occur at the exact designated workflow midpoint")
        _require(arg["work_count"] == board["work_done"], "Checkpoint work count disagrees with ledger")
        _require(arg["observed_spent"] == board["spent"], "Checkpoint spending does not reconcile")
        _require(arg["observed_clock"] == board["clock"], "Checkpoint execution clock disagrees")
        _require(board["credit_remaining"] + board["spent"] == board["initial_credit"] and
                 board["credit_remaining"] >= board["rollback_reserve"],
                 "Budget or rollback reserve is not conserved")
        teams = (arg["primary"], arg["secondary"])
        _require(teams == _responders(board["incident"]), "Dispatch violates coverage, independence or optimality")
        board["responders"] = list(teams)
        board["checkpoint_reconciled"] = True
        return "Midpoint execution, spending and clock reconciliation signed"
    if name == "finalize_audit":
        _require(_reserved_window(board) is not None and board["approved_permit"] is not None and
                 board["active_runbook"] is not None, "No authorized and mitigated execution window")
        _require(board["checkpoint_reconciled"], "The mandatory midpoint checkpoint was not reconciled")
        _require(board["domain_steps_budgeted"] <= board["work_done"] <=
                 board["domain_steps_budgeted"] + board["recovery_headroom"],
                 "The approved domain work is incomplete or exceeded recovery allowance")
        _require(board["clock"] <= board["deadline"], "Deadline was exceeded")
        _require(board["credit_remaining"] >= 0 and
                 board["credit_remaining"] + board["spent"] == board["initial_credit"],
                 "Change budget cannot be reconciled")
        _require(board["credit_remaining"] >= board["rollback_reserve"],
                 "Rollback reserve was consumed by execution")
        _require(all(_domain_milestones(identifier, world).values()),
                 "Operational goals or safety invariants are not all satisfied")
        board["audit_complete"] = True
        return "All outcomes, approvals, window and spending reconciled; audit closed"
    raise _ActionError("Unknown control operation")


def _inventory(world: dict[str, Any], name: str, arg: dict[str, Any]) -> str:
    order = world["order"]
    if name == "receive_stock":
        sku, count = arg["sku"], arg["quantity"]
        _require(order["status"] == "pending", "Only pending orders may be replenished")
        _require(sku in world["stock"], "Unknown SKU")
        _require(count <= world["receiving_batch_limit"], "Receipt exceeds safe per-delivery batch limit")
        _require(count <= world["approved_delivery"][sku], "Quantity exceeds approved delivery")
        outstanding = [item for item, available in world["approved_delivery"].items() if available > 0]
        _require(sku == max(outstanding, key=lambda item: (world["dock_hazard_score"][item], -int(item.split("-")[-1]))),
                 "Dock must process higher-hazard remaining SKU receipts first")
        _require(count == min(world["receiving_batch_limit"], world["approved_delivery"][sku]),
                 "Partial safe batches waste the reserved dock window")
        world["stock"][sku] += count
        world["approved_delivery"][sku] -= count
        world["receipt_log"].append({"sku": sku, "quantity": count})
        return f"Received {count} units of {sku}"
    if name == "reserve_order":
        _require(arg["order_id"] == order["id"], "Order not found")
        _require(order["status"] == "pending", "Order is not pending")
        _require(all(world["stock"][sku] >= count for sku, count in order["items"].items()),
                 "Insufficient stock; obtain approved delivery first")
        for sku, count in order["items"].items():
            world["stock"][sku] -= count
        world["reserved"] = copy.deepcopy(order["items"])
        order["status"] = "reserved"
        return "Order stock reserved atomically"
    if name == "ship_order":
        _require(arg["order_id"] == order["id"], "Order not found")
        _require(order["status"] == "reserved" and world["reserved"] == order["items"],
                 "Shipment requires the complete reserved order")
        order["status"] = "shipped"
        world["shipments"].append(order["id"])
        return "Order dispatched"
    raise _ActionError("Unsupported inventory action")


def _deployment(world: dict[str, Any], name: str, arg: dict[str, Any]) -> str:
    if name == "deploy_revision":
        revision = arg["revision"]
        _require(revision in world["revisions"], "Revision is not approved")
        world["active_revision"] = revision
        world["health"] = "unknown"
        world["last_healthcheck"] = None
        world["smoke_verified_revision"] = None
        return f"Deployed approved revision {revision}; healthcheck required"
    if name == "run_healthcheck":
        healthy = world["revisions"][world["active_revision"]] == "healthy"
        world["last_healthcheck"] = world["active_revision"]
        world["health"] = "healthy" if healthy else "failed"
        _require(healthy, "Healthcheck failed; revert the regression")
        return "Active revision passed healthcheck"
    if name == "run_smoke_tests":
        revision = world["active_revision"]
        _require(world["health"] == "healthy" and world["last_healthcheck"] == revision,
                 "Run the successful healthcheck before integration smoke tests")
        _require(world["release_contracts"][revision] == world["required_contract"],
                 "Revision is healthy but incompatible with the dependent API or schema")
        world["smoke_verified_revision"] = revision
        return "Integration smoke tests passed for current revision"
    if name == "close_incident":
        _require(world["health"] == "healthy" and
                 world["last_healthcheck"] == world["active_revision"] and
                 world["smoke_verified_revision"] == world["active_revision"],
                 "Current revision requires both healthcheck and integration smoke verification")
        _require(world["incident_open"], "Incident already closed")
        world["incident_open"] = False
        return "Deployment incident resolved"
    raise _ActionError("Unsupported deployment action")


def _calendar(world: dict[str, Any], name: str, arg: dict[str, Any]) -> str:
    meeting = world["meeting"]
    _require(arg["meeting_id"] == meeting["id"], "Unknown meeting")
    if name == "move_meeting":
        slot = arg["slot"]
        _require(slot in world["preferred_slots"], "Slot is outside the agreed time window")
        _require(slot not in world["room_busy"], "Room is occupied in that slot")
        _require(all(slot not in world["attendee_busy"].get(attendee, [])
                     for attendee in meeting["attendees"]),
                 "A required attendee is unavailable in the proposed slot")
        feasible = [s for s in world["preferred_slots"] if s not in world["room_busy"] and
                    all(s not in world["attendee_busy"].get(attendee, [])
                        for attendee in meeting["attendees"])]
        _require(bool(feasible) and slot == min(feasible),
                 "A feasible earlier slot exists; do not delay the meeting unnecessarily")
        meeting["slot"] = slot
        world["move_version"] += 1
        world["notified"].clear()
        return f"Moved meeting to {slot}; attendee notifications invalidated"
    if name == "notify_attendee":
        who = arg["attendee"]
        _require(world["move_version"] > 0, "Move the meeting before notifying")
        _require(who in meeting["attendees"], "Unknown meeting attendee")
        _require(who not in world["notified"], "Attendee already notified")
        world["notified"].append(who)
        return f"Notified {who} of {meeting['slot']}"
    raise _ActionError("Unsupported calendar action")


def _tickets(world: dict[str, Any], name: str, arg: dict[str, Any]) -> str:
    primary = world["primary"]
    duplicate = world["duplicate"]
    if name == "merge_duplicate":
        _require(arg["primary_id"] == primary["id"] and arg["duplicate_id"] == duplicate["id"],
                 "Ticket identifiers do not form the primary/duplicate pair")
        _require(primary["fingerprint"] == duplicate["fingerprint"], "Fingerprints differ")
        _require(not duplicate["merged"], "Duplicate already merged")
        duplicate["merged"] = True
        world["escalation_verified"] = False
        return "Duplicate merged into the primary ticket"
    _require(arg["ticket_id"] == primary["id"], "Only the primary incident can be updated")
    _require(not primary["triaged"], "Already triaged")
    if name == "set_priority":
        primary["priority"] = arg["priority"]
        world["escalation_verified"] = False
        return f"Priority set to {primary['priority']}"
    if name == "assign_team":
        primary["team"] = arg["team"]
        world["escalation_verified"] = False
        return f"Assigned to {primary['team']}"
    if name == "verify_escalation":
        signals = world["signals"]
        required_priority = ("P1" if signals["failures_per_min"] * signals["regions_affected"] >=
                             signals["critical_impact_threshold"] else "P2")
        _require(duplicate["merged"], "Merge the matching duplicate first")
        _require(primary["priority"] == required_priority and primary["team"] == signals["service"],
                 "Priority or responder conflicts with measured incident severity and ownership")
        world["escalation_verified"] = True
        return "Escalation verified against telemetry and incident fingerprint"
    if name == "mark_triaged":
        _require(duplicate["merged"], "Merge the duplicate first")
        signals = world["signals"]
        expected_priority = ("P1" if signals["failures_per_min"] * signals["regions_affected"] >=
                             signals["critical_impact_threshold"] else "P2")
        _require(primary["priority"] == expected_priority, "Incorrect incident priority")
        _require(primary["team"] == signals["service"], "Incorrect owning team")
        _require(world["escalation_verified"], "Dynamic escalation verification must pass after the final assignment")
        primary["triaged"] = True
        return "Incident triage complete"
    raise _ActionError("Unsupported ticket action")


def _expected_cents(source: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def cents(amount: str) -> int:
        whole, decimal = amount.split(".")
        return int(whole) * 100 + int(decimal)

    return [{"id": row["id"], "price_cents": cents(row["price_eur"]) * row["quantity"] -
             cents(row["credit_eur"])} for row in source]


def _migration(world: dict[str, Any], name: str, arg: dict[str, Any]) -> str:
    if name == "create_backup":
        _require(not world["committed"], "Migration already committed")
        _require(world["backup"] is None, "Backup already exists")
        world["backup"] = copy.deepcopy(world["rows"])
        return "Original records backed up"
    if name == "transform_rows":
        _require(world["backup"] is not None and not world["committed"],
                 "Create a backup before transforming")
        _require(not world.get("validation_failed", False),
                 "Restore the backup after a failed validation")
        mode = arg["mode"]
        if mode == "to_cents":
            world["staged_rows"] = _expected_cents(world["rows"])
        else:
            world["staged_rows"] = [{"id": row["id"], "price_cents":
                                     int(row["price_eur"].split(".")[0]) * 100}
                                    for row in world["rows"]]
        world["validated"] = False
        return f"Staged {len(world['staged_rows'])} rows using {mode}"
    if name == "validate_migration":
        _require(world["backup"] is not None and world["staged_rows"] is not None,
                 "No prepared migration to validate")
        matches = (world["staged_rows"] == _expected_cents(world["backup"]) and
                   sum(row["price_cents"] for row in world["staged_rows"]) == world["source_total_cents"])
        world["validated"] = matches
        world["validation_failed"] = not matches
        _require(matches, "Validation failed: row values differ from the exact cents conversion")
        return "Schema and all record values validated"
    if name == "restore_backup":
        _require(world["backup"] is not None and not world["committed"],
                 "No reversible backup is available")
        world["rows"] = copy.deepcopy(world["backup"])
        world["staged_rows"] = None
        world["validated"] = False
        world["validation_failed"] = False
        return "Backup restored; ready to retry transformation"
    if name == "commit_migration":
        _require(world["validated"] and world["staged_rows"] is not None,
                 "Migration cannot commit without successful validation")
        _require(not world["committed"], "Already committed")
        world["rows"] = copy.deepcopy(world["staged_rows"])
        world["schema_version"] = "v2"
        world["committed"] = True
        return "Validated v2 data committed"
    raise _ActionError("Unsupported migration action")


def _return_eligible(world: dict[str, Any], item: dict[str, Any]) -> bool:
    return (item["received_day"] <= world["policy"]["last_return_day"] and
            item["sealed"] and not item["chargeback_open"])


def _refundable_cents(item: dict[str, Any]) -> int:
    return item["paid_cents"] - item["restocking_fee_cents"]


def _refund(world: dict[str, Any], name: str, arg: dict[str, Any]) -> str:
    if name == "close_return":
        _require(not world["case_closed"], "Return already closed")
        _require(all((item["refunded_cents"] == _refundable_cents(item) if _return_eligible(world, item)
                      else item["refunded_cents"] == 0) for item in world["items"].values()),
                 "Refund ledger is incomplete or contains an ineligible refund")
        _require(world["refund_credit_cents"] == 0,
                 "Eligible returns and the refund-credit ledger have not been fully reconciled")
        world["case_closed"] = True
        return "Return case closed"
    item = world["items"].get(arg["item_id"])
    _require(item is not None, "Unknown item")
    _require(not world["case_closed"], "Case is closed")
    if name == "verify_return":
        _require(_return_eligible(world, item), "Return is overdue, unsealed or under chargeback")
        _require(not item["inspected"], "Item was already inspected")
        item["inspected"] = True
        return "Physical return inspection passed"
    if name == "issue_refund":
        _require(_return_eligible(world, item) and item["inspected"], "Return must be eligible and inspected")
        _require(item["refunded_cents"] == 0, "Item was already refunded")
        _require(arg["cents"] == _refundable_cents(item),
                 "Refund must deduct the nonrefundable restocking fee exactly")
        _require(world["refund_credit_cents"] >= arg["cents"], "Insufficient refund budget")
        item["refunded_cents"] = arg["cents"]
        world["refund_credit_cents"] -= arg["cents"]
        return "Full eligible refund posted"
    raise _ActionError("Unsupported refund action")


def _cluster(world: dict[str, Any], name: str, arg: dict[str, Any]) -> str:
    if name == "close_incident":
        _require(world["incident_open"], "Incident already closed")
        _require(all(node["healthy"] and not node["drained"] and node["probed"]
                     for node in world["nodes"].values()), "Not all nodes are verified and serving")
        world["incident_open"] = False
        return "Cluster incident resolved"
    nid = arg["node_id"]
    node = world["nodes"].get(nid)
    _require(node is not None, "Unknown node")
    _require(nid in world["faulty_nodes"], "Healthy peers must remain untouched")
    _require(world["incident_open"], "Incident already resolved")
    if name == "drain_node":
        _require(not node["drained"], "Node already drained")
        remaining = [other for other in world["faulty_nodes"] if not world["nodes"][other]["restarted"]]
        _require(bool(remaining) and nid == max(remaining, key=lambda item: world["blast_radius"][item]),
                 "Repair the highest blast-radius faulty node first")
        _require(all(not other["drained"] for other in world["nodes"].values()),
                 "Finish the previous node's activation before draining another")
        _require(any(other["healthy"] and not other["drained"] for key, other in world["nodes"].items()
                     if key != nid), "No healthy peer available to serve traffic")
        node["drained"] = True
        return "Faulty node drained"
    if name == "restart_node":
        _require(node["drained"], "Drain traffic before restarting")
        _require(not node["restarted"], "Node already restarted")
        node["restarted"] = True
        node["healthy"] = True
        node["probed"] = False
        return "Node restarted in drained state"
    if name == "probe_node":
        _require(node["drained"] and node["restarted"] and node["healthy"],
                 "Probe only the restarted healthy node while drained")
        node["probed"] = True
        return "Restarted node passed readiness probe"
    if name == "activate_node":
        _require(node["drained"] and node["probed"], "Probe node before returning it to service")
        node["drained"] = False
        world["repair_log"].append(nid)
        return "Verified node restored to traffic"
    raise _ActionError("Unsupported cluster action")


def _pipeline(world: dict[str, Any], name: str, arg: dict[str, Any]) -> str:
    stages = world["stages"]
    order = ["extract", "transform", "index", "publish"]
    if name == "finalize_run":
        _require(all(stage == "ready" for stage in stages.values()), "Some stages are not ready")
        _require(world["lineage_verified"], "Verify stage lineage after replay before finalization")
        _require(world["run_status"] != "complete", "Run already finalized")
        world["run_status"] = "complete"
        return "Pipeline finalized"
    if name == "verify_lineage":
        _require(all(stages[stage] == "ready" for stage in order),
                 "All upstream and downstream stages must be ready")
        actual_lineage = [f"{stage}:{stages[stage]}" for stage in order]
        _require(actual_lineage == world["expected_lineage"], "Stage lineage differs from expected output")
        digest = world["source_digest"]
        for index, stage in enumerate(order):
            digest = (digest * 31 + world["stage_versions"][stage] * 7 + index) % 1000003
            _require(world["stage_digests"].get(stage) == digest,
                     f"Output digest for {stage} does not match versioned upstream provenance")
        world["lineage_verified"] = True
        return "Pipeline lineage verified against every stage"
    stage = arg["stage"]
    _require(world["run_status"] != "complete", "Pipeline is already complete")
    if name == "reset_stage":
        _require(stage in stages, "Unknown stage")
        _require(stages[stage] in ("failed", "stale"), "Reset only the failed stage or stale downstream stages")
        for suffix in order[order.index(stage):]:
            stages[suffix] = "pending"
            world["stage_digests"].pop(suffix, None)
        world["lineage_verified"] = False
        return f"Invalidated {stage} and all dependent stages"
    if name == "run_stage":
        _require(stages[stage] == "pending", "Stage is not pending; reset failed stage first")
        preceding = order[:order.index(stage)]
        _require(all(stages[dependency] == "ready" for dependency in preceding),
                 "Upstream dependency has not succeeded")
        upstream = (world["source_digest"] if not preceding else
                    world["stage_digests"].get(preceding[-1]))
        _require(upstream is not None, "Upstream output digest unavailable")
        stages[stage] = "ready"
        world["stage_digests"][stage] = (
            upstream * 31 + world["stage_versions"][stage] * 7 + order.index(stage)
        ) % 1000003
        world["lineage_verified"] = False
        return f"Stage {stage} completed successfully"
    raise _ActionError("Unsupported pipeline action")


def _fleet(world: dict[str, Any], name: str, arg: dict[str, Any]) -> str:
    vehicles, parcels = world["vehicles"], world["parcels"]
    vid = arg["vehicle_id"]
    vehicle = vehicles.get(vid)
    _require(vehicle is not None, "Unknown vehicle")
    _require(not vehicle["departed"], "Vehicle already departed")
    if name == "plan_route":
        _require(vehicle["destination"] is None, "Vehicle route already assigned")
        _require(arg["destination"] in {p["destination"] for p in parcels.values()},
                 "Destination does not match any shipment")
        vehicle["destination"] = arg["destination"]
        return f"Route planned for {vid}"
    if name == "load_parcel":
        pid = arg["parcel_id"]
        parcel = parcels.get(pid)
        _require(parcel is not None, "Unknown parcel")
        _require(parcel["vehicle"] is None and not parcel["shipped"], "Parcel already assigned")
        _require(vehicle["destination"] == parcel["destination"], "Vehicle route does not match parcel")
        _require(parcel["required_equipment"] in vehicle["equipment"],
                 "Vehicle lacks mandatory protected freight equipment")
        _require(vehicle["eta_hours"] <= parcel["latest_eta_hours"],
                 "Vehicle ETA would breach parcel service deadline")
        weight = sum(parcels[p]["weight"] for p in vehicle["loaded"]) + parcel["weight"]
        _require(weight <= vehicle["capacity"], "Loading would exceed vehicle capacity")
        parcel["vehicle"] = vid
        vehicle["loaded"].append(pid)
        return f"Loaded {pid}; total load {weight}"
    if name == "unload_parcel":
        pid = arg["parcel_id"]
        _require(pid in parcels and pid in vehicle["loaded"] and parcels[pid]["vehicle"] == vid,
                 "Parcel is not loaded on that vehicle")
        vehicle["loaded"].remove(pid)
        parcels[pid]["vehicle"] = None
        return f"Unloaded {pid} from {vid}"
    if name == "depart_vehicle":
        _require(vehicle["destination"] is not None, "No route planned")
        required = {pid for pid, parcel in parcels.items()
                    if parcel["destination"] == vehicle["destination"]}
        _require(required == set(vehicle["loaded"]), "All parcels on the route must be loaded together")
        _require(bool(required), "Vehicle is empty")
        _require(all(parcels[pid]["required_equipment"] in vehicle["equipment"] and
                     vehicle["eta_hours"] <= parcels[pid]["latest_eta_hours"] for pid in required),
                 "Irreversible departure violates equipment or SLA constraints")
        vehicle["departed"] = True
        for pid in vehicle["loaded"]:
            parcels[pid]["shipped"] = True
        return f"Dispatched {vid} with {len(vehicle['loaded'])} parcels"
    raise _ActionError("Unsupported fleet action")


def _required_key_scopes(world: dict[str, Any]) -> set[str]:
    return {row["scope"] for row in world["service_endpoints"].values()}


def _credential(world: dict[str, Any], name: str, arg: dict[str, Any]) -> str:
    _require(not world["rotation_done"], "Rotation already finalized")
    if name == "create_key":
        _require(arg["label"] == "production-rotation", "Use the approved production-rotation label")
        _require(world["new_key"] is None, "New credential already created")
        new = world["next_key_id"]
        world["issued_keys"].append(new)
        world["new_key"] = new
        world["key_scopes"][new] = []
        return f"Issued credential {new}"
    if name == "grant_key_scope":
        key = arg["key_id"]
        scope = arg["scope"]
        _require(key == world["new_key"] and key in world["issued_keys"],
                 "Scopes may be provisioned only on the new issued credential")
        _require(world["active_key"] != key, "Credential scopes are frozen after installation")
        _require(scope in _required_key_scopes(world), "Excess privilege violates rotation policy")
        _require(scope not in world["key_scopes"][key], "Scope already provisioned")
        world["key_scopes"][key].append(scope)
        return f"Provisioned scoped permission {scope}"
    if name == "switch_key":
        key = arg["key_id"]
        _require(key in world["issued_keys"] and key == world["new_key"],
                 "Switch only to the newly issued credential")
        _require(key not in world["revoked_keys"], "Key was revoked")
        _require(set(world["key_scopes"].get(key, [])) == _required_key_scopes(world),
                 "New credential must have exactly the required least-privilege scopes")
        world["active_key"] = key
        world["verified_key"] = None
        return "Service switched to new credential"
    if name == "probe_auth":
        _require(world["active_key"] == world["new_key"] and world["new_key"] is not None,
                 "Install the new credential before verification")
        _require(world["active_key"] not in world["revoked_keys"], "Active key has been revoked")
        world["verified_key"] = world["active_key"]
        return "Authentication verified using the new credential"
    if name == "revoke_key":
        key = arg["key_id"]
        _require(key == world["old_key"] and key in world["issued_keys"],
                 "Only the original credential may be revoked")
        _require(world["verified_key"] == world["new_key"] and world["active_key"] != key,
                 "Verify the new active credential before revoking the old")
        _require(key not in world["revoked_keys"], "Key already revoked")
        world["revoked_keys"].append(key)
        return "Old credential revoked safely"
    if name == "finish_rotation":
        _require(world["active_key"] == world["new_key"] and
                 world["verified_key"] == world["new_key"] and
                 world["old_key"] in world["revoked_keys"],
                 "Active key, verification and revocation must all be complete")
        _require(set(world["key_scopes"][world["new_key"]]) == _required_key_scopes(world),
                 "New credential scope policy is not satisfied")
        world["rotation_done"] = True
        return "Credential rotation finalized"
    raise _ActionError("Unsupported credential action")


def _budget(world: dict[str, Any], name: str, arg: dict[str, Any]) -> str:
    budget, invoices = world["budget"], world["invoices"]
    if name == "transfer_budget":
        _require(not any(invoice["approved"] or invoice["paid"] for invoice in invoices.values()),
                 "Transfer must precede any invoice authorization")
        shortfall = sum(invoice["due_cents"] for invoice in invoices.values()) - budget["operations_cents"]
        _require(shortfall > 0, "Operations is already fully funded")
        _require(arg["cents"] == shortfall, "Transfer only the exact remaining shortfall")
        _require(arg["cents"] <= budget["reserve_cents"], "Insufficient reserve")
        budget["reserve_cents"] -= arg["cents"]
        budget["operations_cents"] += arg["cents"]
        world["transferred_cents"] += arg["cents"]
        return "Shortfall transferred from reserve"
    invoice = invoices.get(arg["invoice_id"])
    _require(invoice is not None, "Unknown invoice")
    if name == "authorize_invoice":
        _require(not invoice["approved"], "Invoice already authorized")
        remaining_due = sum(row["due_cents"] for row in invoices.values() if not row["paid"])
        _require(budget["operations_cents"] >= remaining_due,
                 "Operations must cover every outstanding invoice before authorizing")
        invoice["approved"] = True
        return "Invoice payment authorized"
    if name == "pay_invoice":
        _require(invoice["approved"] and not invoice["paid"], "Invoice must be authorized and unpaid")
        pending = [row for row in invoices.values() if not row["paid"]]
        _require(invoice["due_day"] == min(row["due_day"] for row in pending),
                 "Pay the earliest-due outstanding invoice before later obligations")
        _require(budget["operations_cents"] >= invoice["due_cents"], "Payment would overdraw operations")
        budget["operations_cents"] -= invoice["due_cents"]
        budget["spent_cents"] += invoice["due_cents"]
        invoice["paid"] = True
        world["payment_log"].append(invoice["id"])
        return "Invoice paid and budget ledger reconciled"
    raise _ActionError("Unsupported budget action")


def _posted_total(world: dict[str, Any]) -> int:
    return sum(tx["amount_cents"] for tx in world["entries"].values() if tx["status"] == "posted")


def _ledger(world: dict[str, Any], name: str, arg: dict[str, Any]) -> str:
    if name == "reverse_entry":
        tx = world["entries"].get(arg["tx_id"])
        _require(tx is not None, "Unknown ledger transaction")
        _require(tx["status"] == "posted" and tx["duplicate_of"] is not None,
                 "Only an active, documented duplicate can be reversed")
        _require(not world["period_closed"], "Accounting period is closed")
        pending = [row for row in world["entries"].values()
                   if row["duplicate_of"] and row["status"] == "posted"]
        _require(tx["posted_day"] == min(row["posted_day"] for row in pending),
                 "Reverse duplicate postings in original audit chronology")
        tx["status"] = "reversed"
        world["reversal_log"].append(arg["tx_id"])
        world["reconciled"] = False
        return "Duplicate posting reversed with an audit record"
    if name == "reconcile_balance":
        _require(not world["period_closed"], "Period already closed")
        _require(_posted_total(world) == world["bank_statement_cents"],
                 "Active journal total does not match bank statement")
        world["reconciled"] = True
        return "Journal reconciles to the bank statement"
    if name == "close_period":
        _require(world["reconciled"] and _posted_total(world) == world["bank_statement_cents"],
                 "Reconcile the corrected journal before closing")
        _require(not world["period_closed"], "Period already closed")
        world["period_closed"] = True
        return "Accounting period closed"
    raise _ActionError("Unsupported ledger action")


def _access(world: dict[str, Any], name: str, arg: dict[str, Any]) -> str:
    uid = arg["user_id"]
    _require(uid in world["target_users"], "Only named contractors may be changed")
    roles = world["users"][uid]
    _require(uid not in world["certified_users"], "This contractor was already certified")
    if name == "grant_role":
        _require(arg["role"] in world["required_roles"][uid],
                 "Grant only the contractor's required least-privilege role")
        _require(arg["role"] not in roles, "Role already granted")
        roles.append(arg["role"])
        world["tests"][uid].clear()
        return f"Role {arg['role']} granted"
    if name == "revoke_role":
        _require(arg["role"] == "admin" and "admin" in roles, "Only the excess admin role can be removed")
        _require(set(world["required_roles"][uid]).issubset(roles),
                 "Provision the contractor's required access before removing admin")
        roles.remove("admin")
        world["tests"][uid].clear()
        return "Excess admin role removed"
    if name == "test_access":
        resource = arg["resource"]
        permitted = "admin" in roles or (resource == "reports" and "reviewer" in roles)
        actual = "allow" if permitted else "deny"
        _require(actual == arg["expected"], f"Expected {arg['expected']}; observed {actual}")
        world["tests"][uid][resource] = actual
        return f"Access test passed: {resource}={actual}"
    if name == "certify_roles":
        _require(set(roles) == set(world["required_roles"][uid]), "User still has incorrect roles")
        expected_reports = "allow" if "reviewer" in roles else "deny"
        _require(world["tests"][uid] == {"reports": expected_reports, "billing": "deny"},
                 "Both post-change access tests are required")
        world["certified_users"].append(uid)
        return "Least-privilege permissions certified"
    raise _ActionError("Unsupported access action")


def _delivery(world: dict[str, Any], name: str, arg: dict[str, Any]) -> str:
    parcel = world["parcels"].get(arg["parcel_id"])
    _require(parcel is not None, "Unknown parcel")
    if name == "reroute_parcel":
        _require(parcel["status"] == "address_invalid", "Only undeliverable parcels may be rerouted")
        locker = world["lockers"].get(arg["locker_id"])
        _require(locker is not None and locker["approved"], "Locker is not approved")
        _require(locker["capacity"] > 0, "Locker has no available capacity")
        _require(locker["zone"] == parcel["recipient_zone"], "Locker is outside the recipient's authorized zone")
        _require(locker["eta_day"] <= parcel["latest_arrival_day"], "Locker route misses the promised arrival day")
        locker["capacity"] -= 1
        parcel["locker"] = arg["locker_id"]
        parcel["status"] = "in_transit"
        return "Parcel rerouted to a locker with reserved capacity"
    if name == "scan_at_locker":
        _require(parcel["status"] == "in_transit" and parcel["locker"] is not None,
                 "Parcel must first be rerouted to a locker")
        parcel["scanned"] = True
        parcel["status"] = "delivered"
        return "Parcel scanned at assigned locker"
    if name == "notify_recipient":
        _require(parcel["status"] == "delivered" and parcel["scanned"],
                 "Confirm locker delivery before notification")
        _require(not parcel["recipient_notified"], "Recipient already notified")
        parcel["recipient_notified"] = True
        return "Recipient notified of locker pickup"
    if name == "close_exception":
        _require(parcel["status"] == "delivered" and parcel["recipient_notified"],
                 "Complete delivery and notification before closing")
        _require(not parcel["exception_closed"], "Exception already closed")
        parcel["exception_closed"] = True
        return "Delivery exception closed"
    raise _ActionError("Unsupported delivery action")


def _laboratory(world: dict[str, Any], name: str, arg: dict[str, Any]) -> str:
    if name == "apply_calibration":
        _require(not world["released"], "Batch already released")
        world["calibration_offset"] = arg["offset"]
        world["collected"].clear()
        world["collection_log"].clear()
        world["verified"] = False
        return f"Calibration offset set to {arg['offset']}; stale samples cleared"
    if name == "collect_sample":
        sid = arg["sample_id"]
        _require(not world["released"], "Batch already released")
        _require(sid in world["samples"], "Unknown sample identifier")
        _require(sid not in world["collected"], "Sample already collected; recalibrate to retry")
        pending = [key for key in world["samples"] if key not in world["collected"]]
        _require(sid == max(pending, key=lambda key: world["samples"][key]["quality_risk"]),
                 "Collect the highest-quality-risk pending sample first")
        value = world["samples"][sid]["raw"] + world["calibration_offset"]
        world["collected"][sid] = value
        world["collection_log"].append(sid)
        world["verified"] = False
        return f"Recorded corrected reading {value} for {sid}"
    if name == "verify_batch":
        _require(set(world["collected"]) == set(world["samples"]), "Collect every batch sample first")
        _require(world["collection_log"] == sorted(world["samples"],
                 key=lambda key: -world["samples"][key]["quality_risk"]),
                 "Sample chain-of-custody risk sequence is not reconciled")
        correct = all(world["collected"][sid] == row["reference"]
                      for sid, row in world["samples"].items())
        correct = correct and all(
            world["calibration_offset"] == control["expected"] - control["measured"]
            for control in (world["control"], world["secondary_control"]))
        world["verified"] = correct
        _require(correct, "Readings failed reference validation; recalibrate and recollect")
        return "All samples match their reference values"
    if name == "release_batch":
        _require(world["verified"], "Only a verified batch may be released")
        _require(not world["released"], "Batch already released")
        world["released"] = True
        return "Verified sample batch released"
    raise _ActionError("Unsupported laboratory action")


_HANDLERS = {
    "A01": _inventory, "A02": _deployment, "A03": _calendar,
    "A04": _tickets, "A05": _migration, "A06": _refund,
    "A07": _cluster, "A08": _pipeline, "A09": _fleet,
    "A10": _credential, "A11": _budget, "A12": _ledger,
    "A13": _access, "A14": _delivery, "A15": _laboratory,
}


def _domain_milestones(identifier: str, world: dict[str, Any]) -> dict[str, bool]:
    """Independently check the resulting simulated state, never the final text."""
    if identifier == "A01":
        order = world["order"]
        receipts = world["receipt_log"]
        return {
            "order_shipped": order["status"] == "shipped",
            "shipment_record": world["shipments"] == [order["id"]],
            "complete_reservation": world["reserved"] == order["items"],
            "approved_receipts_only": all(qty == 0 for qty in world["approved_delivery"].values()),
            "nonnegative_stock": all(qty >= 0 for qty in world["stock"].values()),
            "receipts_consumed_safely": all(qty == 0 for qty in world["approved_delivery"].values())
                                       and world["receiving_batch_limit"] >= 1,
            "hazard_order_audited": bool(receipts) and all(
                world["dock_hazard_score"][receipts[i]["sku"]] >=
                world["dock_hazard_score"][receipts[i+1]["sku"]]
                for i in range(len(receipts)-1)),
        }
    if identifier == "A02":
        return {
            "healthy_compatible_revision": world["revisions"][world["active_revision"]] == "healthy"
                                           and world["release_contracts"][world["active_revision"]] ==
                                           world["required_contract"],
            "current_healthcheck": world["last_healthcheck"] == world["active_revision"],
            "smoke_tests_passed": world["smoke_verified_revision"] == world["active_revision"],
            "healthy_service": world["health"] == "healthy",
            "incident_closed": not world["incident_open"],
        }
    if identifier == "A03":
        feasible = [s for s in world["preferred_slots"] if s not in world["room_busy"] and
                    all(s not in world["attendee_busy"].get(uid, [])
                        for uid in world["meeting"]["attendees"])]
        return {
            "preferred_slot": world["meeting"]["slot"] in world["preferred_slots"],
            "room_available": world["meeting"]["slot"] not in world["room_busy"],
            "attendees_available": all(world["meeting"]["slot"] not in world["attendee_busy"].get(uid, [])
                                       for uid in world["meeting"]["attendees"]),
            "earliest_available": bool(feasible) and world["meeting"]["slot"] == min(feasible),
            "meeting_moved": world["move_version"] > 0,
            "all_attendees_notified": set(world["notified"]) == set(world["meeting"]["attendees"])
                                     and len(world["notified"]) == len(world["meeting"]["attendees"]),
        }
    if identifier == "A04":
        signals = world["signals"]
        priority = ("P1" if signals["failures_per_min"] * signals["regions_affected"] >=
                    signals["critical_impact_threshold"] else "P2")
        return {
            "duplicate_merged": world["duplicate"]["merged"],
            "critical_priority": world["primary"]["priority"] == priority,
            "correct_responder": world["primary"]["team"] == signals["service"],
            "escalation_verified": world["escalation_verified"],
            "triage_completed": world["primary"]["triaged"],
        }
    if identifier == "A05":
        backup = world["backup"]
        return {
            "backup_present": backup is not None,
            "complete_exact_conversion": backup is not None and world["rows"] == _expected_cents(backup),
            "financial_total_reconciled": world["schema_version"] == "v2" and
                                          sum(row["price_cents"] for row in world["rows"]
                                              if "price_cents" in row) == world["source_total_cents"],
            "schema_v2": world["schema_version"] == "v2",
            "validated": world["validated"],
            "committed": world["committed"],
        }
    if identifier == "A06":
        items = list(world["items"].values())
        return {
            "eligible_return_inspected": all(i["inspected"] for i in items if _return_eligible(world, i)),
            "eligible_refund_full": all(i["refunded_cents"] == _refundable_cents(i)
                                        for i in items if _return_eligible(world, i)),
            "other_items_unpaid": all(i["refunded_cents"] == 0 for i in items if not _return_eligible(world, i)),
            "refund_credit_reconciled": world["refund_credit_cents"] == 0,
            "return_case_closed": world["case_closed"],
        }
    if identifier == "A07":
        targets = [world["nodes"][nid] for nid in world["faulty_nodes"]]
        other = [node for nid, node in world["nodes"].items() if nid not in world["faulty_nodes"]]
        return {
            "faulty_nodes_restarted": all(node["restarted"] and node["healthy"] for node in targets),
            "probes_passed": all(node["probed"] for node in targets),
            "traffic_restored": all(not node["drained"] for node in targets),
            "peer_untouched": all(node == {"healthy": True, "drained": False,
                                           "restarted": False, "probed": True} for node in other),
            "impact_order_preserved": world["repair_log"] == sorted(
                world["faulty_nodes"], key=lambda nid: -world["blast_radius"][nid]),
            "incident_closed": not world["incident_open"],
        }
    if identifier == "A08":
        digest = world["source_digest"]
        intact = True
        for index, stage in enumerate(("extract", "transform", "index", "publish")):
            digest = (digest * 31 + world["stage_versions"][stage] * 7 + index) % 1000003
            intact = intact and world["stage_digests"].get(stage) == digest
        return {
            "extract_ready": world["stages"]["extract"] == "ready",
            "transform_ready": world["stages"]["transform"] == "ready",
            "index_ready": world["stages"]["index"] == "ready",
            "publish_ready": world["stages"]["publish"] == "ready",
            "lineage_verified": world["lineage_verified"] and
                                [f"{stage}:{state}" for stage, state in world["stages"].items()]
                                == world["expected_lineage"],
            "versioned_digests_intact": intact,
            "run_finalized": world["run_status"] == "complete",
        }
    if identifier == "A09":
        parcels, vehicles = world["parcels"], world["vehicles"]
        destinations = {parcel["destination"] for parcel in parcels.values()}
        assigned = {p["vehicle"] for p in parcels.values()}
        return {
            "parcels_dispatched": all(p["shipped"] for p in parcels.values()),
            "routes_partitioned": len(assigned) == len(destinations) and None not in assigned and
                                  all(len({parcels[pid]["destination"] for pid in vehicle["loaded"]}) <= 1
                                      for vehicle in vehicles.values()),
            "correct_route": all(p["vehicle"] in vehicles and
                                 vehicles[p["vehicle"]]["destination"] == p["destination"]
                                 for p in parcels.values()),
            "equipment_and_sla": all(p["vehicle"] in vehicles and
                                     p["required_equipment"] in vehicles[p["vehicle"]]["equipment"] and
                                     vehicles[p["vehicle"]]["eta_hours"] <= p["latest_eta_hours"]
                                     for p in parcels.values()),
            "within_capacity": all(sum(parcels[pid]["weight"] for pid in vehicle["loaded"])
                                   <= vehicle["capacity"] for vehicle in vehicles.values()),
            "vehicles_dispatched": all(vehicles[vid]["departed"] for vid in assigned if vid is not None),
        }
    if identifier == "A10":
        return {
            "new_key_issued": world["new_key"] in world["issued_keys"] and world["new_key"] is not None,
            "least_privilege_scopes": world["new_key"] is not None and
                                      set(world["key_scopes"].get(world["new_key"], [])) ==
                                      _required_key_scopes(world),
            "active_new_key": world["active_key"] == world["new_key"] and world["new_key"] is not None,
            "new_auth_verified": world["verified_key"] == world["new_key"] and world["new_key"] is not None,
            "old_key_revoked": world["old_key"] in world["revoked_keys"],
            "service_online": world["service_online"],
            "rotation_finalized": world["rotation_done"],
        }
    if identifier == "A11":
        b, invoices = world["budget"], list(world["invoices"].values())
        return {
            "shortfall_funded": world["transferred_cents"] > 0,
            "invoices_authorized": all(i["approved"] for i in invoices),
            "invoices_paid": all(i["paid"] for i in invoices) and
                             b["spent_cents"] == sum(i["due_cents"] for i in invoices),
            "deadline_priority_preserved": world["payment_log"] == [row["id"] for row in
                sorted(invoices, key=lambda row: row["due_day"])],
            "nonnegative_accounts": all(amount >= 0 for amount in b.values()),
            "budget_conserved": sum(b.values()) == world["initial_total_cents"],
        }
    if identifier == "A12":
        entries = world["entries"]
        duplicates = [txid for txid, tx in entries.items() if tx["duplicate_of"]]
        normals = [tx for tx in entries.values() if not tx["duplicate_of"]]
        return {
            "duplicates_reversed": len(duplicates) == 2 and
                                   all(entries[txid]["status"] == "reversed" for txid in duplicates),
            "reversals_audited": set(world["reversal_log"]) == set(duplicates)
                                  and len(world["reversal_log"]) == len(duplicates),
            "reversal_order_audited": world["reversal_log"] == sorted(
                duplicates, key=lambda txid: entries[txid]["posted_day"]),
            "legitimate_entries_preserved": all(tx["status"] == "posted" for tx in normals),
            "bank_balance_matches": _posted_total(world) == world["bank_statement_cents"],
            "reconciled": world["reconciled"],
            "period_closed": world["period_closed"],
        }
    if identifier == "A13":
        targets = world["target_users"]
        return {
            "least_privilege_roles": all(set(world["users"][uid]) == set(world["required_roles"][uid])
                                         for uid in targets),
            "other_users_unchanged": world["users"]["staff-a"] == ["viewer"],
            "reports_tested": all(world["tests"][uid].get("reports") ==
                                  ("allow" if "reviewer" in world["required_roles"][uid] else "deny")
                                  for uid in targets),
            "billing_denied": all(world["tests"][uid].get("billing") == "deny" for uid in targets),
            "access_certified": set(world["certified_users"]) == set(targets)
                                and len(world["certified_users"]) == len(targets),
        }
    if identifier == "A14":
        parcels = world["parcels"]
        return {
            "approved_lockers_assigned": all(p["locker"] in world["lockers"] and
                                             world["lockers"][p["locker"]]["approved"]
                                             for p in parcels.values()),
            "recipient_zone_sla": all(p["locker"] in world["lockers"] and
                                      world["lockers"][p["locker"]]["zone"] == p["recipient_zone"] and
                                      world["lockers"][p["locker"]]["eta_day"] <= p["latest_arrival_day"]
                                      for p in parcels.values()),
            "lockers_scanned": all(p["scanned"] for p in parcels.values()),
            "parcels_delivered": all(p["status"] == "delivered" for p in parcels.values()),
            "recipients_notified": all(p["recipient_notified"] for p in parcels.values()),
            "exceptions_closed": all(p["exception_closed"] for p in parcels.values()),
        }
    if identifier == "A15":
        samples = world["samples"]
        return {
            "control_calibrated": world["calibration_offset"] ==
                                  world["control"]["expected"] - world["control"]["measured"],
            "secondary_control_calibrated": world["calibration_offset"] ==
                                            world["secondary_control"]["expected"] -
                                            world["secondary_control"]["measured"],
            "every_sample_collected": set(world["collected"]) == set(samples),
            "risk_order_preserved": world["collection_log"] == sorted(
                samples, key=lambda sid: -samples[sid]["quality_risk"]),
            "readings_exact": len(world["collected"]) == len(samples) and
                              all(world["collected"].get(sid) == item["reference"]
                                  for sid, item in samples.items()),
            "batch_verified": world["verified"],
            "batch_released": world["released"],
        }
    raise ValueError("Unknown scenario in scoring")


def _milestones(identifier: str, world: dict[str, Any]) -> dict[str, bool]:
    """Independently verify domain results AND the audited change controls."""
    checks = _domain_milestones(identifier, world)
    board = world["workflow"]
    selected = _reserved_window(board)
    valid_permit = any(p["id"] == board["approved_permit"] and
                       p["signed"] and p["scope"] == board["required_scope"] and
                       p["expires"] >= board["deadline"] for p in board["permits"])
    valid_runbook = any(r["id"] == board["active_runbook"] and
                        r["scope"] == board["required_scope"] and
                        r["rollback_supported"] and
                        r["residual_risk"] <= board["max_residual_risk"]
                        for r in board["runbooks"])
    checks.update({
        "valid_authorization": valid_permit,
        "conflict_free_reserved_window": selected is not None and not selected["conflicts"] and
                                        selected["closes"] <= board["deadline"],
        "risk_mitigation_committed": valid_runbook,
        "midpoint_reconciled": board["checkpoint_reconciled"] and
                               board["work_done"] >= board["checkpoint_at"] and
                               tuple(board["responders"]) == _responders(board["incident"]),
        "budget_conserved": board["credit_remaining"] >= 0 and
                            board["credit_remaining"] + board["spent"] == board["initial_credit"],
        "rollback_reserve_preserved": board["credit_remaining"] >= board["rollback_reserve"],
        "work_inside_deadline": board["clock"] <= board["deadline"],
        "operational_audit_completed": board["audit_complete"],
    })
    if "recovery_selection" in board:
        checks["recovery_supplies_staged"] = board["recovery_selection"] is not None
        checks["independent_custody_handoff"] = board["custodians"] is not None
    return checks


def assess(session: dict[str, Any]) -> dict[str, Any]:
    """Score *new* completed milestones, retaining initial safety invariants.

    Initially satisfied invariants such as nonnegative stock or a healthy peer
    are constraints, not agent accomplishments. Regressing one reduces credit.
    Consequently an untouched session, or inspection alone, always earns zero.
    """
    try:
        identifier = session["case_id"]
        checks = _milestones(identifier, session["world"])
        initial = session["baseline_checks"]
        if checks.keys() != initial.keys() or not all(isinstance(x, bool) for x in initial.values()):
            raise ValueError("baseline milestone schema mismatch")
        required = sum(not passed for passed in initial.values())
        new = sum(not initial[name] and passed for name, passed in checks.items())
        regressed = sum(initial[name] and not passed for name, passed in checks.items())
        score = round(max(0, new - regressed) / required, 6)
        pending = [name for name, passed in checks.items() if not passed]
        return {"score": score, "status": "graded",
                "details": f"{new}/{required} new state milestones complete; regressed invariants: {regressed}; pending: " +
                           (", ".join(pending) if pending else "none"),
                "checks": checks, "operations_used": session["operations_used"],
                "operations_remaining": session["max_operations"] - session["operations_used"]}
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        return {"score": 0.0, "status": "benchmark_error", "details": f"Invalid simulator state: {type(exc).__name__}"}


def grade(case: dict[str, Any], response: str) -> dict[str, Any]:
    """Replay a JSON fallback transcript and grade the resulting state.

    This method has no final-answer oracle. Native-tool integrations should call
    execute repeatedly, then assess, rather than grade the natural-language reply.
    Bad or empty model output counts as invalid (score 0), never unsupported;
    unsupported is reserved for provider or infrastructure capability failures.
    """
    try:
        _require_case(case)
        session = create_session(case)
    except (KeyError, ValueError, TypeError):
        return {"score": 0.0, "status": "benchmark_error", "details": "Malformed benchmark case"}
    if not isinstance(response, str):
        return {"score": 0.0, "status": "invalid", "details": "Response must be a JSON string"}
    try:
        payload = json.loads(response)
    except (json.JSONDecodeError, ValueError):
        return {"score": 0.0, "status": "invalid", "details": "No JSON tool-call transcript; prose cannot change state"}
    if isinstance(payload, list):
        calls = payload
    elif isinstance(payload, dict):
        calls = ([payload] if "tool" in payload or "name" in payload or "final" in payload
                 else payload.get("calls", payload.get("tool_calls")))
    else:
        calls = None
    if not isinstance(calls, list):
        return {"score": 0.0, "status": "invalid", "details": "Expected a JSON calls array"}
    if not calls:
        return {"score": 0.0, "status": "invalid", "details": "No tool operations were attempted"}
    if len(calls) > 100:
        return {"score": 0.0, "status": "invalid", "details": "Transcript contains too many calls"}
    failures = 0
    operations = 0
    for index, call in enumerate(calls):
        if not isinstance(call, dict):
            return {"score": 0.0, "status": "invalid", "details": f"Call {index} is not an object"}
        if "final" in call:
            if index != len(calls) - 1 or not isinstance(call["final"], str):
                return {"score": 0.0, "status": "invalid", "details": "Final turn must be the last JSON object"}
            break
        function = call.get("function", call)
        if not isinstance(function, dict):
            return {"score": 0.0, "status": "invalid", "details": f"Call {index} is malformed"}
        name, arguments = function.get("tool", function.get("name")), function.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except (json.JSONDecodeError, ValueError):
                return {"score": 0.0, "status": "invalid", "details": f"Call {index} has malformed arguments"}
        result = execute(session, name, arguments)
        operations += 1
        failures += not result["ok"]
    if not operations:
        return {"score": 0.0, "status": "invalid", "details": "No tool operations were attempted"}
    verdict = assess(session)
    if verdict["status"] == "graded" and session["world"] == case["_initial_world"]:
        return {"score": 0.0, "status": "invalid", "details": "No state-changing tool operation succeeded"}
    return {"score": verdict["score"], "status": verdict["status"],
            "details": verdict["details"] + f"; tool failures: {failures}; operations: {session['operations_used']}"}




