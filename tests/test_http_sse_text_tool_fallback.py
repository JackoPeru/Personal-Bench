"""End-to-end SSE: native requests with JSON text must grade like JSON mode.

This is an isolated deterministic CPU fixture, not a real model inference.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Lock, Thread

import pytest

from backend.core import runner_runtime
from backend.core.catalog import generate_catalog
from backend.core.resource_lock import resource_lease
from backend.storage.db import Store
from benchmark.v53 import agentic


@pytest.mark.parametrize("ids", [("A02", "A04", "A06")])
def test_native_sse_json_text_matches_json_protocol_for_three_agentic_cases(
        ids, tmp_path, monkeypatch):
    cases = {c["id"]: c for c in generate_catalog(100) if c["id"] in ids}
    assert set(cases) == set(ids)
    by_prompt = {c["prompt"]: c["id"] for c in cases.values()}
    plans = {id_: agentic.reference_plan(case) for id_, case in cases.items()}
    position = {}
    requests = []
    gate = Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            return

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            size = int(self.headers.get("content-length", "0"))
            body = json.loads(self.rfile.read(size))
            first = body["messages"][0]["content"]
            # JSON mode appends protocol instructions to the same user prompt;
            # native mode sends the unmodified case prompt.
            test_id = next(id_ for prompt, id_ in by_prompt.items()
                           if first.startswith(prompt))
            protocol = "native" if body.get("tools") else "json"
            with gate:
                key = (test_id, protocol)
                index = position.get(key, 0)
                position[key] = index + 1
                requests.append({"case": test_id, "protocol": protocol, "tools": bool(body.get("tools"))})
            assert index < len(plans[test_id]), (test_id, protocol, index)
            action = plans[test_id][index]
            content = json.dumps({"tool": action["name"], "arguments": action["arguments"]})
            frames = [
                {"choices": [{"index": 0, "delta": {"content": content},
                              "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {},
                              "finish_reason": "tool_calls" if protocol == "native" else "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": 40, "completion_tokens": 12}},
                "[DONE]",
            ]
            payload = "".join("data: " + (f if isinstance(f, str) else json.dumps(f))
                              + "\n\n" for f in frames).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    task = Thread(target=server.serve_forever, daemon=True)
    task.start()

    @asynccontextmanager
    async def private_lease(*, cancel_event=None):
        async with resource_lease(tmp_path / "lease.lock", cancel_event=cancel_event):
            yield

    monkeypatch.setattr(runner_runtime, "resource_lease", private_lease)
    store = Store(tmp_path / "data" / "noema.sqlite3")
    try:
        async def execute():
            summaries = {}
            for protocol in ("native", "json"):
                name = f"mock-sse-{protocol}"
                model = store.put_model({
                    "id": name, "name": name,
                    "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                    "provider_model": name, "context_window": 262144,
                    "tool_protocol": protocol,
                })
                runner = runner_runtime.BenchmarkRunner(store)
                run = await runner.execute_direct(model["id"], test_ids=list(ids),
                                                  seed=100, repeats=1, timeout_multiplier=2)
                assert run["status"] == "completed", run
                rows = store.results(run["id"])
                assert len(rows) == len(ids)
                for row in rows:
                    assert row["status"] == "graded", row
                    assert row["score"] == 1.0, row
                    if protocol == "native":
                        assert row["metrics"]["tool_protocol"] == "native"
                        assert row["metrics"]["effective_tool_protocol"] == "text"
                        assert row["metrics"]["parsed_from_text"] is True
                summaries[protocol] = {r["test_id"]: r["score"] for r in rows}
            return summaries

        scores = asyncio.run(execute())
        assert scores["native"] == scores["json"] == dict.fromkeys(ids, 1.0)
        for protocol in ("native", "json"):
            for id_ in ids:
                assert position[(id_, protocol)] == len(plans[id_])
        assert any(x["protocol"] == "native" and x["tools"] for x in requests)
        assert any(x["protocol"] == "json" and not x["tools"] for x in requests)
    finally:
        store.close()
        server.shutdown()
        server.server_close()
        task.join(timeout=3)
