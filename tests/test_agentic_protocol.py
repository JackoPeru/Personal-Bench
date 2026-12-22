"""Agentic simulator and JSON/native contract checks; fully offline and CPU-only."""

from __future__ import annotations

import asyncio
import json

import pytest

from backend.core.catalog import grade_case, public_case
from backend.core.runner import BenchmarkRunner
from backend.providers.openai import Completion
from benchmark import agentic


def test_reference_sessions_and_json_schemas_across_seeds():
    for seed in range(100):
        batch = agentic.generate(seed)
        assert [case["id"] for case in batch] == [f"A{i:02d}" for i in range(1, 16)]
        assert all(case["version"] == case["metadata"]["version"] == "4.0" for case in batch)
        for case in batch:
            schemas = agentic.tool_definitions(case)
            names = set()
            for schema in schemas:
                assert schema["type"] == "function"
                function = schema["function"]
                assert function["description"]
                assert function["name"] not in names
                names.add(function["name"])
                params = function["parameters"]
                assert params["type"] == "object"
                assert params["additionalProperties"] is False
                assert set(params["required"]) == set(params["properties"])
            assert "inspect_state" in names

            session = agentic.create_session(case)
            assert agentic.assess(session)["score"] == 0
            assert json.loads(json.dumps(session)) == session
            assert json.loads(json.dumps(schemas)) == schemas
            for action in agentic.reference_plan(case):
                assert action["name"] in names
                outcome = agentic.execute(session, action["name"], action["arguments"])
                assert outcome["ok"], (seed, case["id"], action, outcome)
            assert agentic.assess(session)["score"] == 1.0, (seed, case["id"])


def test_reference_is_sequence_of_valid_json_protocol_turns():
    for case in agentic.generate(100):
        turns = json.loads(agentic.reference(case))
        actions = agentic.reference_plan(case)
        assert isinstance(turns, list)
        assert turns[-1] == {"final": "done"}
        assert turns[:-1] == [{"tool": action["name"], "arguments": action["arguments"]}
                              for action in actions]
        assert agentic.grade(case, agentic.reference(case))["score"] == 1.0

        # Keep compatibility with original full transcripts used by grading tools.
        legacy = json.dumps({"calls": actions})
        assert agentic.grade(case, legacy)["score"] == 1.0
        assert agentic.grade(case, json.dumps(turns[:-1]))["score"] == 1.0

        # A JSON-protocol turn is one tool call, not a batch or transcript.
        first = json.dumps(turns[0])
        assert agentic.grade(case, first)["status"] == "graded"


def test_zero_actions_and_inspection_never_get_credit():
    for case in agentic.generate(100):
        initial = agentic.create_session(case)
        assert agentic.assess(initial)["score"] == 0
        observed = agentic.execute(initial, "inspect_state", {})
        assert observed["ok"]
        assert agentic.assess(initial)["score"] == 0
        assert agentic.grade(case, json.dumps({"calls": [{"tool": "inspect_state", "arguments": {}}]}))["score"] == 0
        assert agentic.grade(case, json.dumps({"final": "done"}))["score"] == 0
        assert agentic.grade(case, "All operations complete")["score"] == 0


@pytest.mark.parametrize("seed", [0, 1, 42, 100, 2026, -37, 100000])
def test_empty_malformed_and_no_op_model_outputs_are_invalid_not_unsupported(seed: int):
    """Invalid model behavior must count as zero, not shrink score coverage."""
    outputs = (
        "[]", "", "  ", "plain prose", "not-json{", "null", "{}", "\"done\"",
        '[{"final":"done"}]', '{"final":"done"}',
        '{"calls":[]}', '{"tool_calls":[]}',
        '{"tool":"inspect_state","arguments":{}}',
        '[{"tool":"inspect_state","arguments":{}},{"final":"done"}]',
        '{"tool":"does_not_exist","arguments":{}}',
        '[{"tool":"does_not_exist","arguments":{}},{"final":"done"}]',
    )
    for case in agentic.generate(seed):
        for output in outputs:
            verdict = agentic.grade(case, output)
            assert verdict["status"] == "invalid", (seed, case["id"], output, verdict)
            assert verdict["score"] == 0, (seed, case["id"], output, verdict)
            normalized = grade_case(case, output)
            assert normalized["status"] == "invalid", (seed, case["id"], output, normalized)
            assert normalized["score"] == 0, (seed, case["id"], output, normalized)


@pytest.mark.parametrize("seed", [0, 1, 42, 100, 2026, -37, 100000])
def test_reference_coverage_not_degraded_by_invalid_output_fix(seed: int):
    for case in agentic.generate(seed):
        transcript = agentic.reference(case)
        assert agentic.grade(case, transcript)["score"] == 1.0
        assert grade_case(case, transcript) == {
            "score": 1.0, "status": "graded",
            "details": agentic.grade(case, transcript)["details"],
        }
        session = agentic.create_session(case)
        for action in agentic.reference_plan(case):
            result = agentic.execute(session, action["name"], action["arguments"])
            assert result["ok"], (seed, case["id"], action, result)
        assert agentic.assess(session)["score"] == 1.0


def test_partial_credit_requires_real_state_progress():
    case = agentic.generate(100)[3]  # A04 ticket triage
    session = agentic.create_session(case)
    plan = agentic.reference_plan(case)
    assert agentic.execute(session, plan[0]["name"], plan[0]["arguments"])["ok"]
    earned = agentic.assess(session)["score"]
    assert 0 < earned < 1, "A single real milestone earns only partial credit"
    invalid = agentic.execute(session, plan[-1]["name"], plan[-1]["arguments"])
    assert invalid["ok"] is False
    assert agentic.assess(session)["score"] == earned, "Rejected operations cannot earn progress"
    for action in plan[1:]:
        assert agentic.execute(session, action["name"], action["arguments"])["ok"]
    assert agentic.assess(session)["score"] == 1.0


def test_recovery_after_failed_migration_and_laboratory_calibration():
    cases = agentic.generate(100)
    migration = cases[4]
    session = agentic.create_session(migration)
    assert not agentic.execute(session, "create_backup", {})["ok"], "Unapproved changes must not proceed"
    plan = agentic.reference_plan(migration)
    # v4 makes a risk-controlled runbook commitment a prerequisite for any
    # recovery, in addition to authorization and the time window.
    for action in plan[:3]:
        assert agentic.execute(session, action["name"], action["arguments"])["ok"]
    assert not agentic.execute(session, "transform_rows", {"mode": "truncate_euros"})["ok"]
    assert not agentic.execute(session, "validate_migration", {})["ok"]
    assert agentic.execute(session, "restore_backup", {})["ok"]
    for action in plan[4:]:
        assert agentic.execute(session, action["name"], action["arguments"])["ok"]
    assert agentic.assess(session)["score"] == 1.0

    lab = cases[14]
    session = agentic.create_session(lab)
    assert not agentic.execute(session, "apply_calibration", {"offset": 0})["ok"]
    plan = agentic.reference_plan(lab)
    for action in plan[:3]:
        assert agentic.execute(session, action["name"], action["arguments"])["ok"]
    assert agentic.execute(session, "apply_calibration", {"offset": 0})["ok"]
    # The wrong but syntactically legal offset uses scarce operation budget.
    # Replaying the correct v4 reference cannot always recover the resulting
    # time/checkpoint state; it must not be silently certified as complete.
    for action in plan[3:]:
        if not agentic.execute(session, action["name"], action["arguments"])["ok"]:
            break
    assert agentic.assess(session)["score"] < 1.0
    fresh = agentic.create_session(lab)
    for action in plan:
        assert agentic.execute(fresh, action["name"], action["arguments"])["ok"]
    assert agentic.assess(fresh)["score"] == 1.0


def test_public_cases_do_not_expose_private_reference_plans():
    for case in agentic.generate(100):
        public = public_case(case)
        assert all(not field.startswith("_") for field in public)
        assert "_reference_plan" not in json.dumps(public)
        assert json.dumps(agentic.reference_plan(case), sort_keys=True) not in json.dumps(public, sort_keys=True)
        assert "a calls array" not in case["prompt"]
        assert "one JSON object" in case["prompt"]
        assert "initial_state" in public["metadata"]  # Legitimate visible environment, not hidden oracle.


class _ScriptedProvider:
    """One simulated provider output per turn, with real Chat Completions shapes."""

    def __init__(self, case: dict, native: bool):
        self.actions = agentic.reference_plan(case)
        self.native = native
        self.calls = 0

    async def complete(self, **kwargs) -> Completion:
        assert len(kwargs["messages"]) >= 1
        assert (kwargs["tools"] is not None) == self.native
        index = self.calls
        self.calls += 1
        if index >= len(self.actions):
            return Completion(content=json.dumps({"final": "done"}), duration=0.001, ttft=0.0001)
        action = self.actions[index]
        if not self.native:
            return Completion(content=json.dumps({"tool": action["name"],
                                                   "arguments": action["arguments"]}),
                              duration=0.001, ttft=0.0001)
        return Completion(tool_calls=[{
            "id": f"call_{index}", "type": "function",
            "function": {"name": action["name"], "arguments": json.dumps(action["arguments"])},
        }], duration=0.001, ttft=0.0001)


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("index", range(15))
async def test_real_runner_executes_reference_plan_in_both_protocols(native: bool, index: int):
    case = agentic.generate(100)[index]
    provider = _ScriptedProvider(case, native)
    runner = BenchmarkRunner(None)
    manifest = {"tool_protocol": "native" if native else "json", "temperature": 0, "seed": 100}
    result = await runner._agentic(case, provider, manifest, asyncio.Event(), 0,
                                   case["max_tokens"], case["timeout"])
    assert result.grade["score"] == 1.0, (case["id"], result.grade)
    assert result.metrics["operations"] == len(agentic.reference_plan(case))
    assert all(item["outcome"]["ok"] for item in json.loads(result.content))

