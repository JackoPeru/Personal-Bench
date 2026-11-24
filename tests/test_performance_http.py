"""Performance measurements over real localhost SSE, independent of MockProvider.

The test server is CPU-only. Its fixed 20-token usage is a protocol fixture,
not a benchmark result for any actual LLM.
"""

from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time

import pytest

from backend.metrics.performance import measure


@contextmanager
def fake_streaming_inference(*, fail_first: bool = False):
    state = {"active": 0, "max_active": 0, "received": 0, "failing": 0}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                state["received"] += 1
                index = state["received"]
                state["active"] += 1
                state["max_active"] = max(state["active"], state["max_active"])
            try:
                assert payload["stream"] is True
                assert payload["model"] == "fake-cpu-server"
                time.sleep(.07)
                if fail_first and index == 1:
                    with lock:
                        state["failing"] += 1
                    body = b'{"error":"fixture failure"}'
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for data in (
                    {"choices": [{"index": 0, "delta": {"content": "fixture "}}]},
                    {"choices": [{"index": 0, "delta": {"content": "reply"}, "finish_reason": "stop"}]},
                    {"choices": [], "usage": {"prompt_tokens": 110, "completion_tokens": 20}},
                ):
                    self.wfile.write(("data: " + json.dumps(data) + "\n\n").encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (OSError, BrokenPipeError, ConnectionResetError):
                pass
            finally:
                with lock:
                    state["active"] -= 1

    class FixtureHTTPServer(ThreadingHTTPServer):
        # The default listen backlog is only five. N=8 can otherwise drop a
        # TCP connection before the HTTP handler even receives it on Windows.
        request_queue_size = 32

    server = FixtureHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.asyncio
async def test_performance_n1_n2_n4_n8_actual_concurrent_http_sse():
    with fake_streaming_inference() as (url, state):
        data = await measure(
            {"id": "fixture-performance", "name": "CPU fixture",
             "provider_model": "fake-cpu-server", "base_url": url,
             "engine": "http-test", "quantization": "none"},
            concurrencies=[1, 2, 4, 8], output_tokens=32,
            prompt_size=128, timeout=10, capture_hardware=False,
        )
    levels = data["levels"]
    assert [item["concurrency"] for item in levels] == [1, 2, 4, 8]
    assert state["received"] == 15, {
        "server": state,
        "requests": [(level["concurrency"], [(r["status"], r.get("error")) for r in level["requests"]]) for level in levels],
    }
    assert state["active"] == 0 and state["max_active"] >= 4
    for level in levels:
        n = level["concurrency"]
        assert level["requests_requested"] == n
        assert level["requests_completed"] == n, {
            "concurrency": n,
            "requests": [(r["status"], r.get("error")) for r in level["requests"]],
        }
        assert level["generated_tokens"] == 20 * n
        assert level["token_source"] == "provider"
        assert level["mean_ttft"] is not None
        assert level["aggregate_output_tps"] > 0
        assert level["requests_per_second"] > 0
        assert level["mean_single_request_tps"] is not None
        # Independently reconcile the published metrics against measured
        # completions and wall time (all fixtures deliberately sleep 70 ms).
        assert abs(level["aggregate_output_tps"] - 20 * n / level["wall_seconds"]) < 0.03
        assert abs(level["requests_per_second"] - n / level["wall_seconds"]) < 0.03
        assert level["mean_ttft"] >= 0.05
        assert all(request["status"] == "ok" for request in level["requests"])
    assert data["prefill_duration"] is None
    assert data["prefill_tps"] is None
    assert data["hardware"] is None
    assert data["model_config_hash"]


@pytest.mark.asyncio
async def test_http_performance_failed_request_not_counted_as_generated_tokens():
    with fake_streaming_inference(fail_first=True) as (url, state):
        data = await measure(
            {"id": "fixture-performance", "name": "CPU fixture",
             "provider_model": "fake-cpu-server", "base_url": url},
            concurrencies=[2], output_tokens=20,
            prompt_size=64, timeout=2, capture_hardware=False,
        )
    [level] = data["levels"]
    assert state["failing"] == 1 and state["received"] == 2
    assert level["requests_requested"] == 2
    assert level["requests_completed"] == 1
    assert level["generated_tokens"] == 20
    assert abs(level["aggregate_output_tps"] - 20 / level["wall_seconds"]) < 0.03
    assert sorted(request["status"] for request in level["requests"]) == ["error", "ok"]
