"""Offline contracts for transient, bounded runner compaction."""

import asyncio
from copy import deepcopy
import json

import pytest

from backend.core import runner_runtime as runner
from backend.core.catalog import reference_answer, test_by_id as lookup
from backend.providers.openai import Completion, MockProvider, ProviderError
from benchmark.v5 import agentic


def manifest(**overrides):
    return {"auto_compact": True, "tool_protocol": "native", "temperature": 0,
            "seed": 100, "enable_thinking": True, "reasoning_effort": "high", **overrides}


def completion(content="", *, reasoning="", finish="stop", calls=None, n=1):
    return Completion(content=content, reasoning_content=reasoning, finish_reason=finish,
                      tool_calls=calls or [], usage={"prompt_tokens": 10 * n, "completion_tokens": 3 * n},
                      duration=n / 10, ttft=0.01 * n)


class Script:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    async def complete(self, **options):
        self.requests.append(deepcopy(options))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def evaluate(provider, settings=None, *, case=None, window=262144):
    case = case or lookup("R04", 100)
    return asyncio.run(runner.BenchmarkRunner(None)._evaluate(
        case, {"context_window": window}, provider, settings or manifest(), asyncio.Event(), 0))


def native_call(action, index=1):
    return {"id": f"call-{index}", "type": "function", "function": {
        "name": action["name"], "arguments": json.dumps(action["arguments"])}}


def agent_case(steps=15):
    # This fixture keeps the exchange sizes used by the context-boundary tests.
    case = next(case for case in agentic.generate(100) if case["id"] == "A02")
    case["metadata"]["max_steps"] = steps
    case["_private_marker"] = "hidden-oracle-marker"
    return case


def run_agent(case, provider, *, window=None, settings=None, max_tokens=512):
    return asyncio.run(runner.BenchmarkRunner(None)._agentic(
        case, provider, settings or manifest(), asyncio.Event(), 0, max_tokens, 30, context_window=window))


def test_manifest_defaults_strict_boolean_and_legacy(monkeypatch):
    monkeypatch.setattr(runner, "sandbox_image_id", lambda: None)
    model = {"id": "fixture", "base_url": "mock://local"}
    assert runner.build_manifest(model, test_ids=["R04"])["auto_compact"] is True
    assert runner.build_manifest(model, test_ids=["R04"], auto_compact=False)["auto_compact"] is False
    for bad in (None, 0, 1, "true"):
        with pytest.raises(ValueError, match="auto_compact"):
            runner.build_manifest(model, auto_compact=bad)


def test_reasoning_only_continues_original_and_accounts_all_calls():
    case = lookup("R04", 100)
    provider = Script(completion(reasoning="transient-progress", finish="length", n=1),
                      completion("transient-checkpoint", n=2), completion(reference_answer(case), n=3))
    result = evaluate(provider, case=case)
    assert result.grade["score"] == 1
    assert len(provider.requests) == 3
    initial, summary, resumed = provider.requests
    assert "tools" not in summary
    assert summary["enable_thinking"] is False and summary["reasoning_effort"] == "none"
    assert resumed["enable_thinking"] is True and resumed["reasoning_effort"] == "high"
    assert "transient-progress" in json.dumps(summary)
    assert "transient-progress" not in json.dumps(resumed)
    assert "transient-checkpoint" in json.dumps(resumed)
    assert case["prompt"] in resumed["messages"][1]["content"]
    assert all(r["max_tokens"] <= initial["max_tokens"] for r in provider.requests)
    assert result.metrics["compactions"] == 1
    assert result.metrics["prompt_tokens"] == 60 and result.metrics["completion_tokens"] == 18
    assert result.metrics["compaction_prompt_tokens"] == 20
    assert result.metrics["compaction_completion_tokens"] == 6
    assert result.metrics["duration"] == pytest.approx(0.6)
    assert result.metrics["compaction_duration"] == pytest.approx(0.2)
    assert result.metrics["ttft"] == 0.01 and result.metrics["token_source"] == "provider"
    assert "transient-progress" not in repr(result) and "transient-checkpoint" not in repr(result)


@pytest.mark.parametrize("settings", [{"auto_compact": False}, {}])
def test_disabled_and_legacy_do_not_compact(settings):
    provider = Script(completion(reasoning="private", finish="length"))
    config = manifest()
    config.pop("auto_compact")
    config.update(settings)
    result = evaluate(provider, config)
    assert result.grade["status"] == "truncated" and len(provider.requests) == 1
    assert "private" not in repr(result)


def test_hidden_reasoning_and_complete_wrong_json_do_not_trigger():
    hidden = Script(completion(finish="length"))
    assert evaluate(hidden).grade["status"] == "truncated" and len(hidden.requests) == 1
    wrong = Script(completion('{"unexpected": 1}', finish="length"))
    result = evaluate(wrong)
    assert result.grade["score"] == 0 and result.grade["status"] == "invalid"
    assert len(wrong.requests) == 1


def test_two_checkpoints_then_truncated_without_grader_feedback(monkeypatch):
    def no_grading(*args):
        raise AssertionError("Incomplete output must not be graded")

    monkeypatch.setattr(runner, "grade_case", no_grading)
    provider = Script(completion('{"answer":', finish="length"), completion("checkpoint-one"),
                      completion('{"answer": [', finish="length"), completion("checkpoint-two"),
                      completion('{"answer": [1', finish="length"))
    result = evaluate(provider)
    assert result.grade["status"] == "truncated" and result.grade["score"] is None
    assert result.metrics["compactions"] == 2 and len(provider.requests) == 5
    assert "checkpoint-one" in json.dumps(provider.requests[3])
    assert "checkpoint-one" not in repr(result) and "checkpoint-two" not in repr(result)


def test_code_cutoff_can_be_syntactically_valid(monkeypatch):
    case = deepcopy(lookup("P01", 100))
    monkeypatch.setattr(runner.shutil, "which", lambda _: "docker")
    import sandbox.runner
    monkeypatch.setattr(sandbox.runner, "_docker_ready", lambda _: True)
    graded = []

    async def grade(self, case, content, event):
        graded.append(content)
        return {"status": "graded", "score": 1}

    monkeypatch.setattr(runner.BenchmarkRunner, "_grade_isolated", grade)
    final = "def solve(data):\n    return 'done'\n"
    provider = Script(completion("def solve(data):\n    return 0\n", finish="length"),
                      completion("finish solve"), completion(final))
    result = evaluate(provider, case=case)
    assert result.grade["score"] == 1 and graded == [final]
    assert result.metrics["compactions"] == 1
    fenced = Script(completion("```python\n" + final + "```", finish="length"))
    assert evaluate(fenced, case=case).grade["score"] == 1 and len(fenced.requests) == 1


@pytest.mark.parametrize("partial_native", [False, True])
def test_agentic_length_continues_without_executing_partial_call_or_using_turn(partial_native):
    case = agent_case(steps=1)
    action = agentic.reference_plan(case)[0]
    partial = (completion(calls=[{"id": "cut", "function": {
        "name": action["name"], "arguments": "{"}}], finish="length") if partial_native else
        completion(reasoning="agent-progress", finish="length"))
    provider = Script(partial, completion("agent-checkpoint"),
                      completion(calls=[native_call(action)], finish="tool_calls"))
    result = run_agent(case, provider)
    assert len(provider.requests) == 3 and result.metrics["operations"] == 1
    assert result.metrics["compactions"] == 1
    assert json.loads(result.content)[0]["name"] == action["name"]
    assert "tools" not in provider.requests[1] and provider.requests[1].get("tools") is None
    assert "hidden-oracle-marker" not in json.dumps(provider.requests)
    assert "agent-checkpoint" not in repr(result)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("compact", [False, True])
def test_agentic_length_never_executes_even_a_parseable_call(native, compact):
    case = agent_case(steps=1)
    action = agentic.reference_plan(case)[0]
    valid = (completion(calls=[native_call(action)], finish="length") if native else
             completion(json.dumps({"tool": action["name"], "arguments": action["arguments"]}), finish="length"))
    resumed = (completion(calls=[native_call(action)], finish="tool_calls") if native else
               completion(json.dumps({"tool": action["name"], "arguments": action["arguments"]})))
    provider = Script(valid, completion("checkpoint"), resumed) if compact else Script(valid)
    result = run_agent(case, provider, settings=manifest(auto_compact=compact, tool_protocol="native" if native else "json"))
    assert result.metrics["operations"] == (1 if compact else 0)
    assert len(provider.requests) == (3 if compact else 1)
    if not compact:
        assert result.grade["status"] == "truncated" and json.loads(result.content) == []


def test_agentic_compacts_early_preserves_ledger_latest_pair_and_prior_checkpoint():
    case = agent_case(steps=3)
    actions = agentic.reference_plan(case)

    class Verbose:
        def __init__(self):
            self.requests = []
            self.summaries = 0
            self.turn = 0

        async def complete(self, **options):
            self.requests.append(deepcopy(options))
            if options["messages"][0].get("content", "").startswith("Summarize"):
                self.summaries += 1
                return completion(f"checkpoint-{self.summaries}")
            action = actions[self.turn]
            self.turn += 1
            return completion("verbose commentary " * 3000 if self.turn < 3 else "",
                              calls=[native_call(action, self.turn)], finish="tool_calls")

    provider = Verbose()
    tools = agentic.tool_definitions(case)
    initial = runner._request_tokens([{"role": "user", "content": case["prompt"]}], tools)
    result = run_agent(case, provider, window=initial + 4096)
    assert result.metrics["compactions"] == 2 and result.metrics["operations"] == 3
    assert [row["name"] for row in json.loads(result.content)] == [a["name"] for a in actions[:3]]
    summaries = [r for r in provider.requests if r["messages"][0].get("content", "").startswith("Summarize")]
    assert len(summaries) == 2 and "checkpoint-1" in json.dumps(summaries[1])
    resumed = [r for r in provider.requests if r.get("tools") and len(r["messages"]) > 1]
    for request in resumed:
        messages = request["messages"]
        assert messages[-2]["role"] == "assistant" and messages[-2]["content"] is None
        assert messages[-1]["role"] == "tool"
        assert "executed_actions" in messages[1]["content"]
        assert runner._request_tokens(messages, tools) + request["max_tokens"] <= initial + 4096
    assert "hidden-oracle-marker" not in json.dumps(provider.requests)


def test_agentic_provider_context_rejection_recovers_without_replaying():
    case = agent_case(steps=2)
    actions = agentic.reference_plan(case)
    provider = Script(completion(calls=[native_call(actions[0])], finish="tool_calls"),
                      ProviderError("maximum context length exceeded", 400), completion("checkpoint"),
                      completion(calls=[native_call(actions[1], 2)], finish="tool_calls"))
    result = run_agent(case, provider, window=100000)
    assert len(provider.requests) == 4 and result.metrics["compactions"] == 1
    assert result.metrics["operations"] == 2
    assert [r["name"] for r in json.loads(result.content)] == [a["name"] for a in actions[:2]]
    assert provider.requests[-1]["max_tokens"] <= 512


def test_agentic_unusable_summaries_do_not_repeat_without_limit():
    case = agent_case(steps=4)
    actions = agentic.reference_plan(case)

    class Unusable:
        def __init__(self):
            self.summaries = 0
            self.turn = 0

        async def complete(self, **options):
            if options["messages"][0].get("content", "").startswith("Summarize"):
                self.summaries += 1
                return completion("unfinished private summary", finish="length")
            action = actions[self.turn]
            self.turn += 1
            return completion(calls=[native_call(action, self.turn)], finish="tool_calls")

    provider = Unusable()
    tools = agentic.tool_definitions(case)
    initial = runner._request_tokens([{"role": "user", "content": case["prompt"]}], tools)
    # Each early action fits, while the proactive headroom requests checkpoints.
    result = run_agent(case, provider, window=initial + 4456, max_tokens=4096)
    assert provider.turn == 4 and provider.summaries == 2
    assert result.metrics["compactions"] == 0 and result.metrics["operations"] == 4
    assert "unfinished private summary" not in repr(result)


def test_json_agentic_restarts_partial_without_replaying_tools():
    case = agent_case(steps=2)
    actions = agentic.reference_plan(case)
    provider = Script(completion('{"tool":', finish="length"), completion("checkpoint"),
                      *(completion(json.dumps({"tool": a["name"], "arguments": a["arguments"]}))
                        for a in actions[:2]))
    result = run_agent(case, provider, settings=manifest(tool_protocol="json"))
    assert result.metrics["compactions"] == 1 and result.metrics["operations"] == 2
    assert result.metrics["effective_tool_protocol"] == "text"
    assert [r["name"] for r in json.loads(result.content)] == [a["name"] for a in actions[:2]]


@pytest.mark.parametrize("protocol", ["json", "native"])
def test_compacted_text_exchange_drops_ignored_verbose_fields(protocol):
    case = agent_case(steps=2)
    actions = agentic.reference_plan(case)
    tools = agentic.tool_definitions(case)
    intro = case["prompt"]
    if protocol == "json":
        intro += '\nUse a JSON calls array with {name,arguments} entries, or one {"tool":"name","arguments":{...}} at a time. Available tools: ' + json.dumps(tools)
    window = runner._request_tokens([{"role": "user", "content": intro}], tools if protocol == "native" else None) + 4096
    first = {"tool": actions[0]["name"], "arguments": actions[0]["arguments"], "ignored": "verbose-marker " * 4000}
    second = {"tool": actions[1]["name"], "arguments": actions[1]["arguments"]}
    provider = Script(completion(json.dumps(first)), completion("checkpoint"), completion(json.dumps(second)))
    result = run_agent(case, provider, window=window, settings=manifest(tool_protocol=protocol))
    assert result.metrics["compactions"] == 1 and result.metrics["operations"] == 2
    resumed = provider.requests[2]["messages"]
    assert resumed[-2]["role"] == "assistant"
    assert json.loads(resumed[-2]["content"]) == {k: first[k] for k in ("tool", "arguments")}
    assert resumed[-1]["role"] == "user" and "Tool results:" in resumed[-1]["content"]
    assert json.loads(result.content)[0]["outcome"]["message"] in resumed[-1]["content"]
    assert "verbose-marker" not in json.dumps(resumed)


def test_context_preflight_includes_tools_and_never_calls_provider():
    case = agent_case()
    provider = Script()
    window = runner._request_tokens([{"role": "user", "content": case["prompt"]}]) + 512
    result = run_agent(case, provider, window=window)
    assert result.grade["status"] == "unsupported" and not provider.requests
    assert result.metrics["context_preflight"] == "blocked"


@pytest.mark.parametrize("phase", ["summary", "continuation"])
def test_compaction_errors_cannot_persist_private_diagnostics(phase):
    error = ProviderError("private-checkpoint", 500, raw_content="private-checkpoint",
                          last_sse_event="private-checkpoint")
    responses = [completion(reasoning="private-reasoning", finish="length")]
    if phase == "continuation":
        responses.append(completion("private-checkpoint"))
    provider = Script(*responses, error)
    result = evaluate(provider)
    assert result.grade["status"] == "provider_error"
    assert "private-checkpoint" not in repr(result) and "private-reasoning" not in repr(result)
    assert result.metrics["compactions"] == (1 if phase == "continuation" else 0)


def test_unusable_summary_is_bounded_and_not_persisted():
    provider = Script(completion(reasoning="private-reasoning", finish="length"),
                      completion("private-summary", finish="length"))
    result = evaluate(provider)
    assert result.grade["status"] == "truncated" and len(provider.requests) == 2
    assert result.metrics["compactions"] == 0 and result.metrics["compaction_completion_tokens"] == 3
    assert "private-summary" not in repr(result)


@pytest.mark.parametrize("cancel", [False, True])
def test_summary_shares_deadline_and_cancellation(cancel):
    async def scenario():
        started, stopped, cancel_event = asyncio.Event(), asyncio.Event(), asyncio.Event()

        class Blocking:
            def __init__(self):
                self.calls = 0

            async def complete(self, **options):
                self.calls += 1
                if self.calls == 1:
                    return completion(reasoning="progress", finish="length")
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    stopped.set()

        provider = Blocking()
        task = asyncio.create_task(runner.BenchmarkRunner(None)._evaluate(
            lookup("R04", 100), {"context_window": 262144}, provider,
            manifest(timeout=1 if cancel else 0.05), cancel_event, 0))
        await started.wait()
        if cancel:
            cancel_event.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert (await task).grade["status"] == "timeout"
        assert stopped.is_set() and provider.calls == 2

    asyncio.run(scenario())


def test_mock_never_compacts():
    provider = MockProvider({"base_url": "mock://local"})
    result = evaluate(provider)
    assert result.grade["score"] == 1 and result.metrics["compactions"] == 0
