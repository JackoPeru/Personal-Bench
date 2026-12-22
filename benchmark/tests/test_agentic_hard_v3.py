"""NOEMA A01-A15 v4.0: expert workflows, public decisions, mutants, CPU mock.

This suite never opens databases, networks, containers, browsers or a model.
All assertions target deterministic simulator state, not plausible-looking prose.
"""

from __future__ import annotations

import asyncio
import copy
import json
from collections import Counter, defaultdict

import pytest

from benchmark import agentic
from backend.core.runner_runtime import BenchmarkRunner
from backend.providers.openai import Completion


SEEDS = (0, 42, 100, 2027, 99173)


def _play(session: dict, steps: list[dict]) -> None:
    for step in steps:
        outcome = agentic.execute(session, step["name"], step["arguments"])
        assert outcome["ok"], (session["case_id"], step, outcome)


def _wrong(session: dict, name: str, arguments: dict) -> dict:
    """Rejected mutations may consume a tool turn, but not modify world state."""
    before = copy.deepcopy(session["world"])
    outcome = agentic.execute(session, name, arguments)
    assert not outcome["ok"], (session["case_id"], name, arguments, outcome)
    assert session["world"] == before, (session["case_id"], name, arguments)
    return outcome


def _public_valid_choices(case: dict) -> tuple[str, str, str]:
    """Solve authorization, scheduling and runbook choice without private plans."""
    board = case["metadata"]["initial_state"]["workflow"]
    candidates = []
    for p in board["permits"]:
        if p["scope"] != board["required_scope"] or not p["signed"] or p["expires"] < board["deadline"]:
            continue
        for w in board["windows"]:
            if w["conflicts"] or w["closes"] > board["deadline"] or w["closes"] - w["opens"] < board["domain_steps_budgeted"]:
                continue
            for r in board["runbooks"]:
                if not r["rollback_supported"] or r["scope"] != board["required_scope"] or r["residual_risk"] > board["max_residual_risk"]:
                    continue
                fees = w["fee"] + r["mitigation_fee"]
                available = board["initial_credit"] - board["rollback_reserve"] - fees
                if available // board["unit_cost"] < board["domain_steps_budgeted"] + board["recovery_headroom"]:
                    continue
                loss = [p["impact"][i] + w["impact"][i] + r["impact"][i] for i in range(3)]
                candidates.append((max(loss), sum(loss), fees, (p["id"], w["id"], r["id"])))
    assert len(candidates) >= 9
    return sorted(candidates)[0][-1]


def _dispatch_args(board: dict) -> dict:
    incident = board["incident"]
    options = []
    for a in incident["teams"]:
        for b in incident["teams"]:
            if a["zone"] == b["zone"] or a["id"] >= b["id"]:
                continue
            if set(incident["required"]).difference(a["skills"], b["skills"]):
                continue
            options.append((max(a["eta"], b["eta"]), a["cost"] + b["cost"], a["id"], b["id"]))
    assert len(options) >= 2
    _, _, primary, secondary = min(options)
    return {"primary": primary, "secondary": secondary}


@pytest.mark.parametrize("seed", SEEDS)
def test_deterministic_expert_catalog_schema_oracle_and_replay(seed: int) -> None:
    cases = agentic.generate(seed)
    assert len(cases) == 15
    assert agentic.generate(seed) == cases
    assert [case["id"] for case in cases] == [f"A{i:02d}" for i in range(1, 16)]
    for case in cases:
        ident = case["id"]
        assert case["version"] == case["metadata"]["version"] == "4.0"
        assert case["difficulty"] == "expert"
        assert "_reference_plan" not in json.dumps(case["metadata"])
        assert case["metadata"]["max_steps"] == 15
        assert json.loads(json.dumps(case["metadata"])) == case["metadata"]
        steps = agentic.reference_plan(case)
        assert 8 <= len(steps) <= 14
        assert len(steps) <= case["metadata"]["max_operations"]
        assert steps[-1] == {"name": "finalize_audit", "arguments": {}}
        assert steps[2]["name"] == "commit_runbook"
        assert any(step["name"] == "reconcile_checkpoint" for step in steps)
        permit, window, runbook = _public_valid_choices(case)
        assert {step["arguments"]["permit_id"] for step in steps if step["name"] == "authorize_change"} == {permit}
        assert {step["arguments"]["window_id"] for step in steps if step["name"] == "claim_window"} == {window}
        assert {step["arguments"]["runbook_id"] for step in steps if step["name"] == "commit_runbook"} == {runbook}
        definitions = agentic.tool_definitions(case)
        names = set()
        for definition in definitions:
            assert definition["type"] == "function"
            function = definition["function"]
            assert function["name"] not in names
            names.add(function["name"])
            schema = function["parameters"]
            assert schema["type"] == "object" and schema["additionalProperties"] is False
            assert set(schema["required"]) == set(schema["properties"])
        assert {"inspect_state", "authorize_change", "claim_window", "commit_runbook",
                "reconcile_checkpoint", "release_window", "finalize_audit"} <= names
        session = agentic.create_session(case)
        assert agentic.assess(session)["score"] == 0
        assert json.loads(json.dumps(session)) == session
        _play(session, steps)
        assert agentic.assess(session)["status"] == "graded"
        assert agentic.assess(session)["score"] == 1.0
        assert agentic.grade(case, agentic.reference(case))["score"] == 1.0


def test_public_choices_change_per_seed_without_obvious_fixed_ids() -> None:
    ids: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    modes: Counter[str] = Counter()
    special_cases: dict[str, set[object]] = defaultdict(set)
    for seed in SEEDS:
        for case in agentic.generate(seed):
            world = case["_initial_world"]
            ids[case["id"]].add(_public_valid_choices(case))
            modes[world["workflow"]["authorization_order"]] += 1
            if case["id"] == "A03":
                special_cases["slots"].add(next(step["arguments"]["slot"] for step in
                                                   agentic.reference_plan(case) if step["name"] == "move_meeting"))
            if case["id"] == "A04":
                special_cases["priority"].add(next(step["arguments"]["priority"] for step in
                                                  agentic.reference_plan(case) if step["name"] == "set_priority"))
            if case["id"] == "A07":
                special_cases["nodes"].add(len(world["faulty_nodes"]))
    assert all(len(choices) == len(SEEDS) for choices in ids.values())
    assert modes["permit_first"] > 0 and modes["window_first"] > 0
    assert len(special_cases["slots"]) > 1
    assert len(special_cases["priority"]) > 1
    assert len(special_cases["nodes"]) > 1


@pytest.mark.parametrize("seed", SEEDS)
def test_bad_shortcuts_cannot_gain_coverage_or_fake_full_success(seed: int) -> None:
    for case in agentic.generate(seed):
        steps = agentic.reference_plan(case)
        # Old v2-only domain transcripts now fail before committing the risk plan.
        old_shortcut = [{"tool": step["name"], "arguments": step["arguments"]}
                        for step in steps if step["name"] not in
                        {"authorize_change", "claim_window", "commit_runbook", "reconcile_checkpoint", "finalize_audit"}]
        verdict = agentic.grade(case, json.dumps(old_shortcut))
        assert verdict["score"] == 0 and verdict["status"] == "invalid", (seed, case["id"], verdict)
        for text in ('[]', 'plain prose', '{"final":"done"}', '[{"final":"done"}]'):
            verdict = agentic.grade(case, text)
            assert verdict["score"] == 0 and verdict["status"] == "invalid"
        partial = agentic.create_session(case)
        _play(partial, steps[:-1])
        assert 0 < agentic.assess(partial)["score"] < 1
        assert not partial["world"]["workflow"]["audit_complete"]
        assert agentic.execute(partial, "finalize_audit", {})["ok"]
        assert agentic.assess(partial)["score"] == 1
        _wrong(partial, "finalize_audit", {})


@pytest.mark.parametrize("seed", SEEDS)
def test_wrong_permit_windows_runbook_and_idempotent_authorization(seed: int) -> None:
    for case in agentic.generate(seed):
        board = case["_initial_world"]["workflow"]
        permit, window, runbook = _public_valid_choices(case)
        steps = agentic.reference_plan(case)
        session = agentic.create_session(case)
        for action in steps[:2]:
            if action["name"] == "authorize_change":
                for choice in board["permits"]:
                    if choice["id"] != permit:
                        _wrong(copy.deepcopy(session), "authorize_change", {"permit_id": choice["id"]})
            else:
                for choice in board["windows"]:
                    if choice["id"] != window:
                        _wrong(copy.deepcopy(session), "claim_window", {"window_id": choice["id"]})
            assert agentic.execute(session, action["name"], action["arguments"])["ok"]
        # Re-authorizing the same signed permit is idempotent, not a new paid action.
        state = copy.deepcopy(session["world"])
        assert agentic.execute(session, "authorize_change", {"permit_id": permit})["ok"]
        assert session["world"] == state
        for choice in board["runbooks"]:
            if choice["id"] != runbook:
                _wrong(session, "commit_runbook", {"runbook_id": choice["id"]})
        assert agentic.execute(session, "commit_runbook", {"runbook_id": runbook})["ok"]
        unchanged = copy.deepcopy(session["world"])
        assert agentic.execute(session, "commit_runbook", {"runbook_id": runbook})["ok"]
        assert session["world"] == unchanged


@pytest.mark.parametrize("seed", SEEDS)
def test_checkpoint_is_stateful_and_wrong_ledger_never_unblocks_actions(seed: int) -> None:
    for case in agentic.generate(seed):
        steps = agentic.reference_plan(case)
        checkpoint_index = next(i for i, step in enumerate(steps)
                                if step["name"] == "reconcile_checkpoint")
        early = agentic.create_session(case)
        _wrong(early, "reconcile_checkpoint", steps[checkpoint_index]["arguments"])
        session = agentic.create_session(case)
        assert '"teams":' not in case["prompt"]
        _play(session, steps[:checkpoint_index - 1])
        assert session["world"]["workflow"]["incident"] is None
        last = steps[checkpoint_index - 1]
        outcome = agentic.execute(session, last["name"], last["arguments"])
        assert outcome["ok"] and outcome["incident"] == session["world"]["workflow"]["incident"]
        board = session["world"]["workflow"]
        assert board["work_done"] == board["checkpoint_at"]
        dispatch = _dispatch_args(board)
        expected = steps[checkpoint_index]["arguments"]
        assert dispatch.items() <= expected.items()
        _wrong(copy.deepcopy(session), "reconcile_checkpoint", {**expected, "primary": dispatch["secondary"]})
        for key in ("work_count", "observed_spent", "observed_clock"):
            wrong = dict(steps[checkpoint_index]["arguments"])
            wrong[key] += 1
            _wrong(session, "reconcile_checkpoint", wrong)
        _wrong(session, steps[checkpoint_index+1]["name"], steps[checkpoint_index+1]["arguments"])
        assert agentic.execute(session, "reconcile_checkpoint", steps[checkpoint_index]["arguments"])["ok"]
        assert board["checkpoint_reconciled"]
        _wrong(session, "reconcile_checkpoint", steps[checkpoint_index]["arguments"])
        _play(session, steps[checkpoint_index+1:])
        assert agentic.assess(session)["score"] == 1


def _scenario_shortcut(case: dict) -> tuple[str, dict]:
    world = case["_initial_world"]
    ident = case["id"]
    if ident == "A01":
        return "receive_stock", {**agentic.reference_plan(case)[3]["arguments"], "quantity": 1}
    if ident == "A02":
        return "run_smoke_tests", {}
    if ident == "A03":
        return "notify_attendee", {"meeting_id": world["meeting"]["id"],
                                   "attendee": world["meeting"]["attendees"][0]}
    if ident == "A04":
        return "verify_escalation", {"ticket_id": world["primary"]["id"]}
    if ident == "A05":
        return "commit_migration", {}
    if ident == "A06":
        eligible = next(uid for uid, row in world["items"].items() if row["received_day"] <=
                        world["policy"]["last_return_day"] and not row["chargeback_open"])
        return "issue_refund", {"item_id": eligible, "cents": 1}
    if ident == "A07":
        return "restart_node", {"node_id": world["faulty_nodes"][0]}
    if ident == "A08":
        return "verify_lineage", {}
    if ident == "A09":
        first = next(iter(world["parcels"]))
        return "load_parcel", {"vehicle_id": "small-van", "parcel_id": first}
    if ident == "A10":
        return "switch_key", {"key_id": world["next_key_id"]}
    if ident == "A11":
        return "pay_invoice", {"invoice_id": next(iter(world["invoices"]))}
    if ident == "A12":
        return "reverse_entry", {"tx_id": "TX-1"}
    if ident == "A13":
        return "grant_role", {"user_id": world["target_users"][0], "role": "admin"}
    if ident == "A14":
        first = next(iter(world["parcels"]))
        blocked = next(lid for lid, locker in world["lockers"].items() if not locker["approved"])
        return "reroute_parcel", {"parcel_id": first, "locker_id": blocked}
    if ident == "A15":
        return "verify_batch", {}
    raise AssertionError(ident)


@pytest.mark.parametrize("seed", SEEDS)
def test_all_fifteen_domain_shortcuts_rejected_without_mutating_state(seed: int) -> None:
    for case in agentic.generate(seed):
        session = agentic.create_session(case)
        steps = agentic.reference_plan(case)
        _play(session, steps[:3])
        name, arguments = _scenario_shortcut(case)
        _wrong(session, name, arguments)
        assert agentic.assess(session)["score"] < 1
        _play(session, steps[3:])
        assert agentic.assess(session)["score"] == 1


def test_migration_validation_failure_requires_recovery_but_is_solvable() -> None:
    # The five acceptance seeds can all start from a pre-existing dirty backup;
    # add a small deterministic search for the clean-start recovery branch.
    case = next((item for seed in (*SEEDS, *range(32)) for item in agentic.generate(seed)
                 if item["id"] == "A05" and item["_initial_world"]["backup"] is None), None)
    assert case is not None
    session = agentic.create_session(case)
    steps = agentic.reference_plan(case)
    _play(session, steps[:3])
    assert agentic.execute(session, "create_backup", {})["ok"]
    assert agentic.execute(session, "transform_rows", {"mode": "truncate_euros"})["ok"]
    board = session["world"]["workflow"]
    assert board["work_done"] == board["checkpoint_at"]
    assert agentic.execute(session, "reconcile_checkpoint", {
        "work_count": board["work_done"], "observed_spent": board["spent"],
        "observed_clock": board["clock"], **_dispatch_args(board)})["ok"]
    failure = agentic.execute(session, "validate_migration", {})
    assert not failure["ok"]
    assert session["world"]["validation_failed"] is True
    _play(session, [{"name": "restore_backup", "arguments": {}},
                    {"name": "transform_rows", "arguments": {"mode": "to_cents"}},
                    {"name": "validate_migration", "arguments": {}},
                    {"name": "commit_migration", "arguments": {}},
                    {"name": "finalize_audit", "arguments": {}}])
    assert board["work_done"] == board["domain_steps_budgeted"] + 2
    assert agentic.assess(session)["score"] == 1


def test_healthy_but_contract_incompatible_deployment_recovers_without_fake_pass() -> None:
    case = next(case for case in agentic.generate(100) if case["id"] == "A02")
    session = agentic.create_session(case)
    _play(session, agentic.reference_plan(case)[:3])
    world = session["world"]
    misleading = next(rev for rev, health in world["revisions"].items()
                      if health == "healthy" and world["release_contracts"][rev] != world["required_contract"])
    assert agentic.execute(session, "deploy_revision", {"revision": misleading})["ok"]
    assert agentic.execute(session, "run_healthcheck", {})["ok"]
    assert agentic.assess(session)["score"] < 1
    board = world["workflow"]
    assert board["work_done"] == board["checkpoint_at"]
    assert agentic.execute(session, "reconcile_checkpoint", {
        "work_count": board["work_done"], "observed_spent": board["spent"],
        "observed_clock": board["clock"], **_dispatch_args(board)})["ok"]
    _wrong(session, "run_smoke_tests", {})
    healthy = next(rev for rev, health in world["revisions"].items()
                   if health == "healthy" and world["release_contracts"][rev] == world["required_contract"])
    _play(session, [
        {"name": "deploy_revision", "arguments": {"revision": healthy}},
        {"name": "run_healthcheck", "arguments": {}},
        {"name": "run_smoke_tests", "arguments": {}},
        {"name": "close_incident", "arguments": {}},
        {"name": "finalize_audit", "arguments": {}},
    ])
    assert board["work_done"] == board["domain_steps_budgeted"] + 2
    assert agentic.assess(session)["score"] == 1.0


def test_calendar_later_feasible_slot_is_rejected_even_if_room_is_free() -> None:
    for seed in SEEDS:
        case = agentic.generate(seed)[2]
        world = case["_initial_world"]
        move = next(step for step in agentic.reference_plan(case) if step["name"] == "move_meeting")
        later = next((slot for slot in world["preferred_slots"]
                      if slot > move["arguments"]["slot"] and slot not in world["room_busy"] and
                      all(slot not in world["attendee_busy"].get(person, [])
                          for person in world["meeting"]["attendees"])), None)
        if later is None:
            continue
        session = agentic.create_session(case)
        _play(session, agentic.reference_plan(case)[:3])
        _wrong(session, "move_meeting", {"meeting_id": world["meeting"]["id"], "slot": later})
        _play(session, agentic.reference_plan(case)[3:])
        assert agentic.assess(session)["score"] == 1


def test_ledger_newest_duplicate_first_fails_without_audit_mutation() -> None:
    for seed in SEEDS:
        case = agentic.generate(seed)[11]
        world = case["_initial_world"]
        duplicates = [txid for txid, row in world["entries"].items() if row["duplicate_of"]]
        newest = max(duplicates, key=lambda txid: world["entries"][txid]["posted_day"])
        session = agentic.create_session(case)
        _play(session, agentic.reference_plan(case)[:3])
        _wrong(session, "reverse_entry", {"tx_id": newest})
        _play(session, agentic.reference_plan(case)[3:])
        assert agentic.assess(session)["score"] == 1


@pytest.mark.parametrize("seed", SEEDS)
def test_new_v4_domain_specific_constraints_reject_expert_shortcuts(seed: int) -> None:
    for case in agentic.generate(seed):
        world = case["_initial_world"]
        session = agentic.create_session(case)
        _play(session, agentic.reference_plan(case)[:3])
        ident = case["id"]
        if ident == "A01":
            highest = max(world["dock_hazard_score"], key=world["dock_hazard_score"].get)
            lower = next(sku for sku in world["approved_delivery"] if sku != highest)
            _wrong(session, "receive_stock", {"sku": lower,
                    "quantity": min(world["approved_delivery"][lower], world["receiving_batch_limit"])})
        elif ident == "A02":
            decoy = next(rev for rev in world["revisions"] if world["revisions"][rev] == "healthy"
                         and world["release_contracts"][rev] != world["required_contract"])
            assert decoy != next(step["arguments"]["revision"] for step in agentic.reference_plan(case)
                                 if step["name"] == "deploy_revision")
        elif ident == "A03":
            assert world["preferred_slots"] and world["room_busy"]
        elif ident == "A04":
            signal = world["signals"]
            expected = "P1" if signal["failures_per_min"] * signal["regions_affected"] >= signal["critical_impact_threshold"] else "P2"
            assert expected == next(step["arguments"]["priority"] for step in agentic.reference_plan(case)
                                    if step["name"] == "set_priority")
            assert "required_priority" not in world  # no answer stored as a label
        elif ident == "A05":
            expected = agentic._expected_cents(world["rows"])
            assert len(expected) == len(world["rows"])
            assert sum(row["price_cents"] for row in expected) == world["source_total_cents"]
        elif ident == "A06":
            eligible = next((uid for uid, row in world["items"].items()
                             if agentic._return_eligible(world, row) and row["restocking_fee_cents"] > 0), None)
            if eligible:
                assert agentic.execute(session, "verify_return", {"item_id": eligible})["ok"]
                _wrong(session, "issue_refund", {"item_id": eligible,
                                                "cents": world["items"][eligible]["paid_cents"]})
            assert any(not agentic._return_eligible(world, row) for row in world["items"].values())
        elif ident == "A07":
            if len(world["faulty_nodes"]) == 2:
                lower = min(world["faulty_nodes"], key=world["blast_radius"].get)
                _wrong(session, "drain_node", {"node_id": lower})
        elif ident == "A08":
            steps = agentic.reference_plan(case)
            verification = next(i for i, step in enumerate(steps) if step["name"] == "verify_lineage")
            _play(session, steps[3:verification])
            digests = session["world"]["stage_digests"]
            digests["publish"] += 1  # white-box corruption to test independent chain validation
            _wrong(session, "verify_lineage", {})
        elif ident == "A09":
            parcel = next(iter(world["parcels"].values()))
            wrong_vehicle = next(vid for vid, vehicle in world["vehicles"].items()
                                 if vehicle["capacity"] >= parcel["weight"] and
                                 parcel["required_equipment"] not in vehicle["equipment"])
            assert agentic.execute(session, "plan_route", {
                "vehicle_id": wrong_vehicle, "destination": parcel["destination"]})["ok"]
            wrong_pid = next(pid for pid, item in world["parcels"].items() if item is parcel)
            _wrong(session, "load_parcel", {"vehicle_id": wrong_vehicle, "parcel_id": wrong_pid})
        elif ident == "A10":
            assert agentic.execute(session, "create_key", {"label": "production-rotation"})["ok"]
            extra = next(scope for scope in ("read", "write", "rotate")
                         if scope not in agentic._required_key_scopes(world))
            _wrong(session, "grant_key_scope", {"key_id": world["next_key_id"], "scope": extra})
        elif ident == "A11":
            first = next(step for step in agentic.reference_plan(case) if step["name"] == "transfer_budget")
            assert agentic.execute(session, first["name"], first["arguments"])["ok"]
            latest = max(world["invoices"], key=lambda uid: world["invoices"][uid]["due_day"])
            assert agentic.execute(session, "authorize_invoice", {"invoice_id": latest})["ok"]
            board = session["world"]["workflow"]
            assert agentic.execute(session, "reconcile_checkpoint", {
                "work_count": board["work_done"], "observed_spent": board["spent"],
                "observed_clock": board["clock"], **_dispatch_args(board)})["ok"]
            _wrong(session, "pay_invoice", {"invoice_id": latest})
        elif ident == "A12":
            assert len([row for row in world["entries"].values() if row["duplicate_of"]]) == 2
        elif ident == "A13":
            viewer = next(uid for uid in world["target_users"] if world["required_roles"][uid] == ["viewer"])
            assert agentic.execute(session, "grant_role", {"user_id": viewer, "role": "viewer"})["ok"]
            assert agentic.execute(session, "revoke_role", {"user_id": viewer, "role": "admin"})["ok"]
            _wrong(session, "test_access", {"user_id": viewer, "resource": "reports", "expected": "allow"})
        elif ident == "A14":
            pid, parcel = next(iter(world["parcels"].items()))
            wrong_locker = next(lid for lid, locker in world["lockers"].items()
                                if locker["approved"] and locker["capacity"] > 0
                                and locker["zone"] != parcel["recipient_zone"])
            _wrong(session, "reroute_parcel", {"parcel_id": pid, "locker_id": wrong_locker})
        elif ident == "A15":
            correction = world["control"]["expected"] - world["control"]["measured"]
            assert agentic.execute(session, "apply_calibration", {"offset": correction})["ok"]
            lowest = min(world["samples"], key=lambda sid: world["samples"][sid]["quality_risk"])
            _wrong(session, "collect_sample", {"sample_id": lowest})
        assert agentic.assess(session)["score"] < 1


class _ScriptedProvider:
    def __init__(self, case: dict, native: bool):
        self.steps = agentic.reference_plan(case)
        self.native = native
        self.calls = 0

    async def complete(self, **kwargs) -> Completion:
        assert (kwargs["tools"] is not None) == self.native
        step = self.steps[self.calls] if self.calls < len(self.steps) else None
        self.calls += 1
        if step is None:
            return Completion(content=json.dumps({"final": "done"}), duration=0.0001, ttft=0.00001)
        if step["name"] == "reconcile_checkpoint":
            content = kwargs["messages"][-1]["content"]
            if self.native:
                result = json.loads(content)
            else:
                rows, _ = json.JSONDecoder().raw_decode(content.removeprefix("Tool results: "))
                result = rows[-1]["result"]
            assert _dispatch_args(result).items() <= step["arguments"].items()
        if not self.native:
            return Completion(content=json.dumps({"tool": step["name"], "arguments": step["arguments"]}),
                              duration=0.0001, ttft=0.00001)
        return Completion(tool_calls=[{"id": f"call-{self.calls}", "type": "function",
            "function": {"name": step["name"], "arguments": json.dumps(step["arguments"])}
            }], duration=0.0001, ttft=0.00001)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("index", range(15))
@pytest.mark.parametrize("native", [False, True])
def test_real_runner_mocked_native_json_contract_within_15_turns(seed: int, index: int, native: bool) -> None:
    case = agentic.generate(seed)[index]
    runner = BenchmarkRunner(None)
    provider = _ScriptedProvider(case, native)
    manifest = {"tool_protocol": "native" if native else "json", "temperature": 0, "seed": seed}

    async def run():
        return await runner._agentic(case, provider, manifest, asyncio.Event(), 0,
                                     case["max_tokens"], case["timeout"])

    result = asyncio.run(run())
    assert result.grade["score"] == 1.0, (seed, case["id"], native, result.grade)
    assert result.grade["status"] == "graded"
    assert result.metrics["operations"] == len(agentic.reference_plan(case))
    assert provider.calls <= 15
    assert all(entry["outcome"]["ok"] for entry in json.loads(result.content))
