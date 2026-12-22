"""Verify the live runner, OpenAI transport, persisted trials and report together."""

import json

import httpx
import pytest

from backend.core import runner_runtime as runner
from backend.core.catalog import reference_answer, test_by_id as lookup
from backend.core.resource_lock import resource_lease
from backend.core.scoring_runtime import compare_manifests, summarize
from backend.reporting import export_report
from backend.storage.db import Store


def test_summary_counts_unique_trials_including_failed_continuations():
    trial = {"test_id": "R01", "repetition": 0, "score": 1.0, "status": "graded",
             "metrics": {"compactions": 1, "compaction_prompt_tokens": 25,
                         "compaction_completion_tokens": 7, "compaction_duration": 0.125}}
    failed = {**trial, "repetition": 1, "score": None, "status": "timeout"}
    legacy = {**trial, "repetition": 2, "metrics": {}}
    summary = summarize({"test_ids": ["R01"], "repeats": 3},
                        [trial, failed, trial, legacy, {**trial, "test_id": "R02"}])
    assert summary["compaction"] == {
        "count": 2, "prompt_tokens": 50, "completion_tokens": 14, "duration": 0.25,
    }
    assert summary["graded"] == 2 and summary["unexpected_records"] == 2
    assert summary["capability_score"] == 100


@pytest.mark.asyncio
async def test_reasoning_cutoff_checkpoint_and_resume_are_one_durable_trial(tmp_path, monkeypatch):
    case = lookup("R01", 100)
    final = reference_answer(case)
    requests = []
    progress = "transient-partial-work-671"
    checkpoint = "temporary-checkpoint-842"

    async def transport(self, request):
        body = json.loads(request.content)
        requests.append(body)
        i = len(requests)
        delta = ({"reasoning_content": progress} if i == 1 else
                 {"content": checkpoint if i == 2 else final})
        frame = {"choices": [{"index": 0, "delta": delta,
                              "finish_reason": "length" if i == 1 else "stop"}],
                 "usage": {"prompt_tokens": i * 10, "completion_tokens": i * 3}}
        if body["stream"]:
            return httpx.Response(200, text=f"data: {json.dumps(frame)}\n\ndata: [DONE]\n\n",
                                  headers={"content-type": "text/event-stream"})
        frame["choices"][0]["message"] = delta
        return httpx.Response(200, json=frame)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", transport)
    monkeypatch.setattr(runner, "resource_lease", lambda **kw: resource_lease(tmp_path / "lock", **kw))
    monkeypatch.setattr(runner, "sandbox_image_id", lambda: None)
    db = Store(tmp_path / "data" / "test.sqlite")
    try:
        model = db.put_model({"name": "fixture", "base_url": "http://127.0.0.1:8123/v1",
                              "context_window": 32768, "provider_model": "local-test"})
        run = await runner.BenchmarkRunner(db).execute_direct(model["id"], test_ids=["R01"])
        manifest = run["manifest"]
        assert manifest["auto_compact"] is True and run["status"] == "completed"
        assert len(requests) == 3
        assert progress in json.dumps(requests[1]) and "tools" not in requests[1]
        assert checkpoint in json.dumps(requests[2]) and progress not in json.dumps(requests[2])
        assert case["prompt"] in "\n".join(m["content"] for m in requests[2]["messages"])

        report = json.loads(export_report(db, run["id"])[0])
        row, = report["results"]
        assert row["response"] == final and row["score"] == 1.0
        assert row["prompt_tokens"] == 60 and row["completion_tokens"] == 18
        assert row["token_source"] == "provider"
        costs = report["summary"]["compaction"]
        assert costs["count"] == 1 and costs["duration"] >= 0
        assert costs["prompt_tokens"] == 20 and costs["completion_tokens"] == 6
        events = db.events(run["id"])
        assert sum(event["kind"] == "test_result" for event in events) == 1
        for marker in (progress, checkpoint):
            assert marker not in json.dumps([report, events])

        off = {**manifest, "auto_compact": False}
        legacy = {k: v for k, v in off.items() if k != "auto_compact"}
        comparison = compare_manifests(manifest, off)
        assert not comparison["comparable"] and set(comparison["differences"]) == {"auto_compact"}
        assert compare_manifests(off, legacy)["comparable"]
    finally:
        db.close()
