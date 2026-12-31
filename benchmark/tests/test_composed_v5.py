"""Regression cases for v5's coupled decisions and sandbox reference contracts."""

import json

import pytest

from backend.core.catalog import grade_case, reference_answer
from backend.core.scoring_runtime import _brier_from_result
from benchmark import debugging, long_context
from benchmark.tests.test_long_context_hard_v3 import (
    authenticated_business_rows, independent_answer, independent_replay,
)
from benchmark.v5 import agentic, debugging as debug_v5, instruction_following, programming, reliability


@pytest.fixture(scope="module")
def cases():
    return debug_v5.generate(100) + agentic.generate(100) + reliability.generate(100)


def test_portfolio_reference_and_outage_depend_on_primary():
    switches_matter = 0
    for case in programming.generate(100):
        scope = {}
        # Only the checked-in reference is executed here.
        exec(reference_answer(case), scope)
        for row in case["_tests"]:
            expected = json.loads(row["expected"])
            assert json.loads(scope["solve"](row["input"])) == expected, case["id"]
            original = json.loads(row["input"])
            relaxed = {**original, "retention": 0, "switch_limit": len(original["jobs"])}
            without_switch_limits = json.loads(scope["solve"](json.dumps(relaxed)))
            assert without_switch_limits["primary"] == expected["primary"]
            switches_matter += without_switch_limits["contingency"] != expected["contingency"]
        assert max(sum(row["expected"] == other["expected"] for other in case["_tests"])
                   for row in case["_tests"]) <= 5, case["id"]
    assert switches_matter >= 60


def test_debug_journal_verifies_hidden_behavior_and_preserves_partial_grading(cases, monkeypatch):
    sizes = []

    def in_process_reference(source, sandbox_cases, timeout):
        scope = {}
        # The test below supplies only the checked-in generated reference.
        exec(source, scope)
        actual = [json.loads(scope["solve"](row["input"])) for row in sandbox_cases]
        passed = sum(answer == json.loads(row["expected"]) for answer, row in zip(actual, sandbox_cases))
        sizes.append(len(sandbox_cases))
        return {"status": "graded", "passed": passed, "total": len(sandbox_cases), "details": "reference fixture"}

    monkeypatch.setattr(debugging, "_run_candidate", in_process_reference)
    for case in cases:
        if case["category"] == "debugging":
            assert grade_case(case, reference_answer(case))["score"] == 1, case["id"]
    assert sizes == [5] * 15  # No public sample group is counted in v5.


@pytest.mark.parametrize("seed", [100, 2027])
def test_long_context_fork_has_independently_recomputed_public_evidence(seed):
    changed_by_reset = 0
    for case in long_context.generate(seed, v5=True):
        if case["category"] != "long_context":
            continue
        prompt = case["prompt"]
        independently_solved, applied = independent_answer(prompt)
        truth = json.loads(reference_answer(case))["answer"]
        assert independently_solved == truth, case["id"]
        business, _ = authenticated_business_rows(prompt)
        reset = independent_replay(prompt, business, applied, int(case["id"][1:]), reset_fork=True)
        changed_by_reset += reset != truth
    assert changed_by_reset >= 5


def test_agentic_reveals_recovery_then_handoff_and_rejects_bypassed_stages(cases):
    for case in cases:
        if case["category"] != "agentic":
            continue
        session = agentic.create_session(case)
        plan = agentic.reference_plan(case)
        tools = {item["function"]["name"] for item in agentic.tool_definitions(case)}
        assert {"stage_recovery", "certify_handoff"} <= tools
        observed = agentic.execute(session, "inspect_state", {})["observation"]["workflow"]
        assert observed["recovery_board"] is observed["handoff_board"] is None
        before_recovery = True
        for action in plan:
            name = action["name"]
            if name == "stage_recovery":
                # A known-correct action for the same case still cannot skip ordering.
                fresh = agentic.create_session(case)
                assert not agentic.execute(fresh, name, action["arguments"])["ok"]
                assert before_recovery is False
            if name == "certify_handoff":
                assert not agentic.execute(session, "finalize_audit", {})["ok"]
            result = agentic.execute(session, name, action["arguments"])
            assert result["ok"], (case["id"], name, result)
            if name == "reconcile_checkpoint":
                assert "recovery_board" in result and "handoff_board" not in result
                before_recovery = False
        assert agentic.assess(session)["score"] == 1.0


def test_reliability_reports_mean_brier_and_requires_appeal_evidence(cases):
    changed_by_appeal = 0
    for case in cases:
        if case["category"] != "reliability":
            continue
        answer = json.loads(reference_answer(case))
        changed_by_appeal += answer["original"] != answer["appeal"]
        answer["original"]["confidence"] = 0.25
        answer["appeal"]["confidence"] = 0.75
        targets = case["_panels"]
        expected = sum((answer[key]["confidence"] - targets[key]["answerability_target"]) ** 2
                       for key in answer) / 2
        verdict = grade_case(case, json.dumps(answer))
        assert _brier_from_result(verdict) == pytest.approx(expected)
    assert changed_by_appeal >= 4


def test_atomic_edits_use_precommit_reads_and_idempotency_after_failed_attempt():
    source = {"rows": [{"rid": "one", "x": 1}, {"rid": "two", "x": 2}]}
    a, b = ["one", "x"], ["two", "x"]
    swap = [{"target": a, "source": b, "op": "copy"}, {"target": b, "source": a, "op": "copy"}]
    commit = {"id": "T", "state": "posted", "guards": [], "writes": swap, "checks": []}
    rollback = {**commit, "checks": [{"op": "eq", "left": a, "right": b}]}
    journal = instruction_following._transactions(source, [rollback, commit, commit])
    assert journal == ["rollback", "applied", "duplicate"]
    assert [row["x"] for row in source["rows"]] == [2, 1]
