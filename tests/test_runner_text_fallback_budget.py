"""Regression tests for mixed native/text tools and thinking token budgets."""
from __future__ import annotations

import asyncio
import json

import pytest

from backend.core.catalog import generate_catalog, reference_answer
from backend.core.runner_runtime import BenchmarkRunner, _decode_tool_text, _completion_truncated, build_manifest
from backend.providers.openai import Completion
from benchmark.v55 import agentic


def _case(id_: str) -> dict:
    return next(c for c in generate_catalog(100) if c["id"] == id_)


def _runner() -> BenchmarkRunner:
    # Evaluation methods do not need a Store; all assertions run in memory.
    return BenchmarkRunner(None)  # type: ignore[arg-type]


def _manifest() -> dict:
    return {
        "tool_protocol": "native", "temperature": 0, "seed": 100,
        "max_tokens": None, "timeout": None, "timeout_multiplier": 1.0,
    }


@pytest.mark.parametrize("content", [
    '{"tool":"certify_policy","arguments":{}}',
    '[{"name":"certify_policy","arguments":{}}]',
    '<tool_call>{"tool":"certify_policy","arguments":{}}</tool_call>',
    '<function=certify_policy>{}</function>',
    '```json\n{"name":"certify_policy","arguments":{}}\n```',
])
def test_text_parser_accepts_all_supported_formats(content):
    tools = agentic.tool_definitions(_case("A02"))
    assert _decode_tool_text(content, tools) == [
        {"name": "certify_policy", "arguments": {}}
    ]


@pytest.mark.parametrize("content", [
    "", "not json", "{}", "[]", '{"tool":"not_declared","arguments":{}}',
    '{"tool":"certify_policy","arguments":[1]}',
    '{"tool":"certify_policy","arguments":"not json"}',
    '<tool_call>{broken</tool_call>',
    '<function=evil>{}</function>',
])
def test_text_parser_does_not_execute_invalid_or_undeclared_calls(content):
    assert _decode_tool_text(content, agentic.tool_definitions(_case("A02"))) == []


class TextAgent:
    def __init__(self, case: dict, mode: str):
        self.actions = list(agentic.reference_plan(case))
        self.mode = mode
        self.index = 0

    async def complete(self, **kwargs):
        action = self.actions[self.index]
        self.index += 1
        name, args = action["name"], action["arguments"]
        representation = {
            "object": lambda: json.dumps({"tool": name, "arguments": args}),
            "array": lambda: json.dumps([{"name": name, "arguments": args}]),
            "xml": lambda: f"<tool_call>{json.dumps(action)}</tool_call>",
            "function": lambda: f"<function={name}>{json.dumps(args)}</function>",
        }
        if self.mode == "mixed" and self.index % 2 == 0:
            return Completion(tool_calls=[{
                "id": f"call-{self.index}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }], finish_reason="tool_calls")
        chosen = "object" if self.mode == "mixed" else self.mode
        return Completion(content=representation[chosen](), finish_reason="stop")


@pytest.mark.parametrize("id_", ["A02", "A04", "A06"])
@pytest.mark.parametrize("mode", ["object", "array", "xml", "function", "mixed"])
def test_native_textual_tool_calls_reach_same_score_as_json_mode(id_, mode):
    case = _case(id_)
    provider = TextAgent(case, mode)
    answer = asyncio.run(_runner()._agentic(
        case, provider, _manifest(), asyncio.Event(), 0,
        case["max_tokens"], case["timeout"],
    ))
    assert answer.grade["status"] == "graded", answer
    assert answer.grade["score"] == 1.0, answer
    assert answer.metrics["parsed_from_text"] is True
    assert answer.metrics["effective_tool_protocol"] == (
        "mixed" if mode == "mixed" else "text"
    )
    assert answer.metrics["operations"] == len(provider.actions)


class FinalAnswerProvider:
    def __init__(self, content: str, finish: str = "length"):
        self.content = content
        self.finish = finish
        self.options = None

    async def complete(self, **options):
        self.options = options
        return Completion(content=self.content, finish_reason=self.finish,
                          last_sse_event='{"choices":[{"finish_reason":"length"}]}')


def test_valid_length_completion_is_graded_and_not_provider_error():
    case = _case("R04")
    provider = FinalAnswerProvider(reference_answer(case))
    verdict = asyncio.run(_runner()._evaluate(
        case, {"context_window": 262144}, provider, _manifest(),
        asyncio.Event(), 0,
    ))
    assert verdict.grade["status"] == "graded"
    assert verdict.grade["score"] == 1.0
    assert verdict.metrics["finish_reason"] == "length"


def test_invalid_length_completion_is_truncated_with_bounded_raw():
    case = _case("R04")
    provider = FinalAnswerProvider('{"answer":')
    verdict = asyncio.run(_runner()._evaluate(
        case, {"context_window": 262144}, provider, _manifest(),
        asyncio.Event(), 0,
    ))
    assert verdict.grade["status"] == "truncated"
    assert verdict.grade["score"] is None
    assert verdict.grade["raw_content"] == '{"answer":'
    assert verdict.grade["raw_length"] == len('{"answer":')
    assert "finish_reason" in verdict.grade["last_sse_event"]


def test_truncated_unicode_response_is_bounded_by_bytes_and_preserves_length():
    data = "🔐" * 2000
    grade = _completion_truncated(Completion(finish_reason="length"), data)
    assert grade["status"] == "truncated"
    assert grade["score"] is None
    assert grade["raw_length"] == len(data)
    assert grade["raw_bytes_length"] == len(data.encode("utf-8"))
    assert len(grade["raw_content"].encode("utf-8")) <= 4096


def test_per_run_max_tokens_scales_and_timeout_multiplier_is_recorded():
    case = _case("R04")
    token_budget = case["max_tokens"] + 2048
    model = {
        "id": "safe-test-model", "name": "safe",
        "base_url": "mock://local", "tool_protocol": "native",
        "context_window": 262144,
    }
    manifest = build_manifest(model, test_ids=[case["id"]], max_tokens=token_budget,
                              timeout_multiplier=2.5, reasoning_effort="high",
                              enable_thinking=True, top_p=0.8, min_p=0.05, top_k=40)
    assert manifest["max_tokens"] == token_budget
    assert manifest["timeout_multiplier"] == 2.5
    assert manifest["enable_thinking"] is True
    assert manifest["reasoning_effort"] == "high"
    provider = FinalAnswerProvider(reference_answer(case), "stop")
    verdict = asyncio.run(_runner()._evaluate(
        case, model, provider, manifest, asyncio.Event(), 0,
    ))
    assert verdict.grade["score"] == 1.0
    assert provider.options["max_tokens"] == token_budget
    assert provider.options["timeout"] == pytest.approx(case["timeout"] * 2.5)
    assert provider.options["top_p"] == 0.8
    assert provider.options["top_k"] == 40
    assert provider.options["min_p"] == 0.05
    assert provider.options["enable_thinking"] is True
