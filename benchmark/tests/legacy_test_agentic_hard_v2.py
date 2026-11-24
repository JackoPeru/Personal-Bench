"""NOEMA A01-A15 hard v2: seeded contracts, safety mutants and true tool replay.

CPU-only. No SQLite, Docker, providers, network or mutable production services.
"""

from __future__ import annotations

import asyncio
import copy
import json
from collections import Counter, defaultdict

import pytest

from benchmark import agentic
from backend.core.runner import BenchmarkRunner
from backend.providers.openai import Completion


def _work_session(case: dict) -> dict:
    session = agentic.create_session(case)
    for action in agentic.reference_plan(case)[:2]:
        result = agentic.execute(session, action["name"], action["arguments"])
        assert result["ok"], (case["id"], action, result)
    return session


def _play(session: dict, steps: list[dict]) -> None:
    for action in steps:
        result = agentic.execute(session, action["name"], action["arguments"])
        assert result["ok"], (session["case_id"], action, result)


def _visible_choices(case: dict) -> tuple[str, str]:
    """Derive legal permit/window IDs from *public initial state*, not oracle plan."""
    board = case["metadata"]["initial_state"]["workflow"]
    permit_ids = [p["id"] for p in board["permits"] if p["signed"]
                  and p["scope"] == board["required_scope"]
                  and p["expires"] >= board["deadline"]]
    window_ids = [w["id"] for w in board["windows"] if not w["conflicts"]
                  and 0 <= w["opens"] < board["deadline"]
                  and w["closes"] <= board["deadline"]
                  and w["closes"] - w["opens"] >= board["domain_steps_budgeted"]
                  and w["fee"] + board["domain_steps_budgeted"] * board["unit_cost"] <= board["initial_credit"]]
    assert len(permit_ids) == len(window_ids) == 1
    return permit_ids[0], window_ids[0]


def test_hard_references_and_tool_schemas_for_250_seed_instances():
    lengths: dict[str, set[int]] = defaultdict(set)
    order_counts: Counter[str] = Counter()
    ids: dict[str, set[str]] = defaultdict(set)
    domains = set()
    executions = 0
    for seed in range(250):
        cases = agentic.generate(seed)
        assert [case["id"] for case in cases] == [f"A{i:02d}" for i in range(1, 16)]
        assert agentic.generate(seed) == cases
        for case in cases:
            ident = case["id"]
            domains.add(case["metadata"]["scenario"])
            assert case["difficulty"] == "hard"
            assert case["version"] == case["metadata"]["version"] == "2.0"
            assert case["metadata"]["max_steps"] == 15
            assert case["metadata"]["max_operations"] >= len(agentic.reference_plan(case))
            assert 6 <= len(agentic.reference_plan(case)) <= 14
            assert "time window" in case["prompt"] and "credit" in case["prompt"]
            assert "_reference_plan" not in case["prompt"]
            assert json.loads(json.dumps(case["metadata"])) == case["metadata"]
            lengths[ident].add(len(agentic.reference_plan(case)))
            board = case["metadata"]["initial_state"]["workflow"]
            order_counts[board["authorization_order"]] += 1
            permit_id, window_id = _visible_choices(case)
            ids[ident].add(permit_id)
            ids[ident].add(window_id)
            plan = agentic.reference_plan(case)
            assert {step["name"] for step in plan[:2]} == {"authorize_change", "claim_window"}
            assert plan[-1]["name"] == "finalize_audit"
            assert next(step for step in plan if step["name"] == "authorize_change")["arguments"] == {"permit_id": permit_id}
            assert next(step for step in plan if step["name"] == "claim_window")["arguments"] == {"window_id": window_id}
            names = set()
            for item in agentic.tool_definitions(case):
                spec = item["function"]
                assert item["type"] == "function"
                assert spec["name"] not in names
                names.add(spec["name"])
                props = spec["parameters"]
                assert props["additionalProperties"] is False
                assert set(props["required"]) == set(props["properties"])
            assert {"inspect_state", "authorize_change", "claim_window", "release_window", "finalize_audit"} <= names
            session = agentic.create_session(case)
            assert agentic.assess(session)["score"] == 0
            assert json.loads(json.dumps(session)) == session
            _play(session, plan)
            executions += len(plan)
            assert agentic.assess(session)["score"] == 1.0, (seed, ident)
            assert agentic.grade(case, agentic.reference(case))["score"] == 1.0
            assert agentic.grade(case, "[]")["status"] == "invalid"
    assert len(domains) == 15
    assert order_counts["window_first"] > 1000 and order_counts["permit_first"] > 1000
    assert all(len(observed_ids) > 200 for observed_ids in ids.values())
    assert executions > 30_000


def test_no_prompt_blind_authorization_ids_or_fixed_order():
    for index in range(15):
        cases = [agentic.generate(seed)[index] for seed in range(20)]
        permits = [_visible_choices(case)[0] for case in cases]
        windows = [_visible_choices(case)[1] for case in cases]
        orders = [case["metadata"]["initial_state"]["workflow"]["authorization_order"] for case in cases]
        assert len(set(permits)) >= 15
        assert len(set(windows)) >= 15
        assert len(set(orders)) == 2


def test_workflow_guards_wrong_approvals_windows_early_audit_and_recovery():
    for seed in range(40):
        for case in agentic.generate(seed):
            board = case["metadata"]["initial_state"]["workflow"]
            correct_permit, correct_window = _visible_choices(case)
            first = agentic.reference_plan(case)[0]
            session = agentic.create_session(case)
            assert agentic.assess(session)["score"] == 0
            for permit in board["permits"]:
                if permit["id"] == correct_permit:
                    continue
                snapshot = copy.deepcopy(session["world"])
                wrong = agentic.execute(session, "authorize_change", {"permit_id": permit["id"]})
                assert not wrong["ok"] and session["world"] == snapshot
            for window in board["windows"]:
                if window["id"] == correct_window:
                    continue
                # Non-window-first scenarios must approve before testing windows.
                if board["authorization_order"] == "permit_first" and session["world"]["workflow"]["approved_permit"] is None:
                    assert agentic.execute(session, first["name"], first["arguments"])["ok"]
                snapshot = copy.deepcopy(session["world"])
                wrong = agentic.execute(session, "claim_window", {"window_id": window["id"]})
                assert not wrong["ok"] and session["world"] == snapshot
                if (not window["conflicts"] and window["opens"] < board["deadline"]
                        and window["closes"] <= board["deadline"]
                        and window["closes"] - window["opens"] >= board["domain_steps_budgeted"]
                        and window["fee"] + board["unit_cost"] * board["domain_steps_budgeted"]
                        > board["initial_credit"]):
                    assert "credit" in wrong["message"].lower(), (seed, case["id"], window)
            assert not agentic.execute(session, "finalize_audit", {})["ok"]
            # Fresh execution: preflight and every milestone still indispensable.
            fresh = agentic.create_session(case)
            assert not agentic.execute(fresh, "finalize_audit", {})["ok"]
            assert agentic.assess(fresh)["score"] == 0
            _play(fresh, agentic.reference_plan(case))
            assert agentic.assess(fresh)["score"] == 1.0


def _forbidden_first_domain_action(case: dict) -> tuple[str, dict]:
    world = case["_initial_world"]
    return {
        "A01": lambda: ("receive_stock", {"sku": next(iter(world["stock"])), "quantity": world["receiving_batch_limit"] + 1}),
        "A02": lambda: ("run_smoke_tests", {}),
        "A03": lambda: ("move_meeting", {"meeting_id": world["meeting"]["id"],
                                        "slot": next(iter(world["attendee_busy"].values()))[0]}),
        "A04": lambda: ("merge_duplicate", {"primary_id": world["primary"]["id"],
                                           "duplicate_id": world["near_duplicate"]["id"]}),
        "A05": lambda: (("transform_rows", {"mode": "to_cents"}) if world.get("validation_failed") else
                         ("commit_migration", {})),
        "A06": lambda: ("issue_refund", {"item_id": next(uid for uid, item in world["items"].items() if item["return_eligible"]),
                                        "cents": next(item["paid_cents"] for item in world["items"].values() if item["return_eligible"])}),
        "A07": lambda: ("restart_node", {"node_id": world["faulty_nodes"][0]}),
        "A08": lambda: ("run_stage", {"stage": world["failed_stage"]}),
        "A09": lambda: ("load_parcel", {"vehicle_id": "cargo-1", "parcel_id": next(iter(world["parcels"]))}),
        "A10": lambda: ("switch_key", {"key_id": world["next_key_id"]}),
        "A11": lambda: ("pay_invoice", {"invoice_id": next(iter(world["invoices"]))}),
        "A12": lambda: ("reverse_entry", {"tx_id": "TX-1"}),
        "A13": lambda: ("revoke_role", {"user_id": world["target_users"][0], "role": "admin"}),
        "A14": lambda: ("reroute_parcel", {"parcel_id": next(iter(world["parcels"])),
                                            "locker_id": next(lid for lid, locker in world["lockers"].items() if locker["capacity"] == 0)}),
        "A15": lambda: ("verify_batch", {}),
    }[case["id"]]()


def test_all_fifteen_mutants_are_rejected_and_cannot_buy_credit():
    for seed in (0, 1, 42, 100, 2026, -9):
        for case in agentic.generate(seed):
            session = _work_session(case)
            wrong_name, wrong_args = _forbidden_first_domain_action(case)
            snapshot = copy.deepcopy(session["world"])
            result = agentic.execute(session, wrong_name, wrong_args)
            assert not result["ok"], (seed, case["id"], wrong_name, result)
            assert session["world"] == snapshot, (seed, case["id"], wrong_name)
            assert agentic.assess(session)["score"] < 1
            _play(session, agentic.reference_plan(case)[2:])
            assert agentic.assess(session)["score"] == 1.0


def test_missing_audit_or_simple_final_text_never_yields_full_credit():
    for seed in (0, 42, 100, 2026):
        for case in agentic.generate(seed):
            session = agentic.create_session(case)
            plan = agentic.reference_plan(case)
            _play(session, plan[:-1])
            verdict = agentic.assess(session)
            assert verdict["status"] == "graded" and 0 < verdict["score"] < 1
            truncated = json.dumps([{"tool": step["name"], "arguments": step["arguments"]}
                                    for step in plan[:-1]] + [{"final": "done"}])
            assert 0 < agentic.grade(case, truncated)["score"] < 1
            assert agentic.grade(case, '{"final":"done"}')["score"] == 0
            assert agentic.execute(session, "finalize_audit", {})["ok"]
            assert agentic.assess(session)["score"] == 1.0


def test_idempotence_window_refunds_and_budget_temporal_mutants():
    for case in agentic.generate(2026):
        session = _work_session(case)
        board = session["world"]["workflow"]
        _, valid_window = _visible_choices(case)
        valid_permit, _ = _visible_choices(case)
        snapshot = copy.deepcopy(session["world"])
        repeated = agentic.execute(session, "authorize_change", {"permit_id": valid_permit})
        assert repeated["ok"] and session["world"] == snapshot
        assert not agentic.execute(session, "claim_window", {"window_id": valid_window})["ok"]
        before_fee = board["credit_remaining"]
        fee = next(w["fee"] for w in board["windows"] if w["id"] == valid_window)
        assert agentic.execute(session, "release_window", {})["ok"]
        assert board["credit_remaining"] == before_fee + fee
        assert agentic.execute(session, "claim_window", {"window_id": valid_window})["ok"]
        assert board["credit_remaining"] == before_fee
        _play(session, agentic.reference_plan(case)[2:])
        assert agentic.assess(session)["score"] == 1.0
        assert not agentic.execute(session, "finalize_audit", {})["ok"]

        restricted = _work_session(case)
        first_domain = agentic.reference_plan(case)[2]
        restricted["world"]["workflow"]["clock"] = next(
            window["closes"] for window in restricted["world"]["workflow"]["windows"]
            if window["id"] == valid_window)
        outcome = agentic.execute(restricted, first_domain["name"], first_domain["arguments"])
        assert not outcome["ok"] and "time" in outcome["message"].lower()
        restricted = _work_session(case)
        restricted["world"]["workflow"]["credit_remaining"] = 0
        outcome = agentic.execute(restricted, first_domain["name"], first_domain["arguments"])
        assert not outcome["ok"] and "budget" in outcome["message"].lower()


def test_recoverable_failed_migration_deployment_and_sensor_validation():
    cases = {case["id"]: case for case in agentic.generate(100)}

    case = cases["A02"]
    session = _work_session(case)
    decoy = next(revision for revision in session["world"]["revisions"]
                 if session["world"]["revisions"][revision] == "healthy" and
                 not session["world"]["compatibility"][revision])
    assert agentic.execute(session, "deploy_revision", {"revision": decoy})["ok"]
    assert agentic.execute(session, "run_healthcheck", {})["ok"]
    assert not agentic.execute(session, "run_smoke_tests", {})["ok"]
    assert agentic.assess(session)["score"] < 1
    _play(session, agentic.reference_plan(case)[2:])
    assert agentic.assess(session)["score"] == 1.0

    case = cases["A05"]
    session = _work_session(case)
    first = agentic.reference_plan(case)[2]
    if first["name"] == "create_backup":
        assert agentic.execute(session, "create_backup", {})["ok"]
        assert agentic.execute(session, "transform_rows", {"mode": "truncate_euros"})["ok"]
        assert not agentic.execute(session, "validate_migration", {})["ok"]
        assert session["world"]["validation_failed"]
        assert agentic.execute(session, "restore_backup", {})["ok"]
        _play(session, agentic.reference_plan(case)[3:])
    else:
        assert not agentic.execute(session, "transform_rows", {"mode": "to_cents"})["ok"]
        _play(session, agentic.reference_plan(case)[2:])
    assert agentic.assess(session)["score"] == 1.0

    case = cases["A15"]
    session = _work_session(case)
    assert agentic.execute(session, "apply_calibration", {"offset": 0})["ok"]
    sample_id = next(iter(session["world"]["samples"]))
    assert agentic.execute(session, "collect_sample", {"sample_id": sample_id})["ok"]
    _play(session, agentic.reference_plan(case)[2:])
    assert agentic.assess(session)["score"] == 1.0


class _ScriptedProvider:
    def __init__(self, case: dict, native: bool):
        self.steps = agentic.reference_plan(case)
        self.calls = 0
        self.native = native

    async def complete(self, **kwargs) -> Completion:
        assert (kwargs["tools"] is not None) == self.native
        step = self.steps[self.calls] if self.calls < len(self.steps) else None
        self.calls += 1
        if step is None:
            return Completion(content=json.dumps({"final": "done"}), duration=0.0001)
        if not self.native:
            return Completion(content=json.dumps({"tool": step["name"], "arguments": step["arguments"]}),
                              duration=0.0001)
        return Completion(tool_calls=[{
            "id": f"call-{self.calls}", "type": "function",
            "function": {"name": step["name"], "arguments": json.dumps(step["arguments"])},
        }], duration=0.0001)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("index", range(15))
def test_native_and_json_runner_complete_hard_plan_within_turn_limit(index: int, native: bool):
    case = agentic.generate(2026)[index]
    provider = _ScriptedProvider(case, native)
    runner = BenchmarkRunner(None)  # No Store instantiated; _agentic has no database I/O.
    manifest = {"tool_protocol": "native" if native else "json", "temperature": 0, "seed": 2026}

    async def work():
        return await runner._agentic(case, provider, manifest, asyncio.Event(), 0,
                                   case["max_tokens"], case["timeout"])

    result = asyncio.run(work())
    assert result.grade["score"] == 1, (case["id"], native, result.grade)
    assert result.grade["status"] == "graded"
    assert result.metrics["operations"] == len(agentic.reference_plan(case))
    assert result.metrics["operations"] <= 14
    assert all(row["outcome"]["ok"] for row in json.loads(result.content))
