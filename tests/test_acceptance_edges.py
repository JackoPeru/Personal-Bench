"""Security and lifecycle edges on isolated TestClient / SQLite fixtures.

All outbound discovery is monkeypatched: tests never contact a provider.
"""

from __future__ import annotations

import asyncio
import csv
import io
import importlib
import json
import subprocess
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from backend.api.app import create_app
from backend.storage.db import Store


def _manifest(model: dict, *, repeats: int = 1) -> dict:
    return {
        "dataset_version": "1.1",
        "dataset_hash": "audit-v1.1",
        "seed": 100,
        "test_ids": ["F01"],
        "repeats": repeats,
        "model": {
            "id": model["id"],
            "name": model["name"],
            "provider_model": model.get("provider_model", ""),
            "engine": model.get("engine", "test"),
        },
        "synthetic": True,
    }


def test_csv_zero_result_run_escapes_model_name_formula(tmp_path: Path) -> None:
    """Queued/cancelled reports must apply same protection as completed rows."""
    with TestClient(create_app(tmp_path / "reports.sqlite3")) as client:
        name = '=HYPERLINK("https://attacker.invalid", "Open")'
        saved = client.post(
            "/api/models",
            json={"name": name, "base_url": "mock://local", "provider_model": "fake"},
        ).json()
        run = client.app.state.store.create_run(saved["id"], _manifest(saved))
        client.app.state.store.set_run_status(run["id"], "cancelled")
        resp = client.get(f'/api/reports/{run["id"]}?format=csv')
        assert resp.status_code == 200
        rows = list(csv.DictReader(io.StringIO(resp.content.decode("utf-8-sig"))))
        assert len(rows) == 1
        assert rows[0]["model_name"].startswith("'="), rows[0]["model_name"]
        assert rows[0]["dataset_version"] == "1.1"
        assert rows[0]["run_status"] == "cancelled"


@pytest.mark.parametrize("prefix", ["=", "+", "-", "@", " \r\n=HYPERLINK", "\n=HYPERLINK"])
def test_csv_incomplete_run_sanitizes_tricky_model_cells(tmp_path: Path, prefix: str) -> None:
    with TestClient(create_app(tmp_path / "csv.sqlite3")) as client:
        saved = client.post(
            "/api/models",
            json={"name": prefix + "('danger')", "base_url": "mock://local"},
        ).json()
        run = client.app.state.store.create_run(saved["id"], _manifest(saved))
        resp = client.get(f'/api/reports/{run["id"]}?format=csv')
        cell = list(csv.DictReader(io.StringIO(resp.content.decode("utf-8-sig"))))[0]["model_name"]
        assert cell.startswith("'"), repr(cell)


def test_get_discovery_rejects_remote_trigger_but_post_supports_explicit_cloud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[tuple[str, str | None]] = []

    async def fake_discover(url: str, api_key: str | None = None) -> list[str]:
        requests.append((url, api_key))
        return ["fake-model"]

    module = importlib.import_module("backend.api.app")
    monkeypatch.setattr(module, "discover_models", fake_discover)
    with TestClient(create_app(tmp_path / "discovery.sqlite3")) as client:
        for url in (
            "http://169.254.169.254/latest/meta-data/",
            "http://192.168.1.1/v1",
            "https://example.invalid/v1",
            "http://localhost.evil.invalid/v1",
            "http://127.0.0.1@evil.invalid/v1",
        ):
            response = client.get("/api/models/discover", params={"base_url": url})
            assert response.status_code in (403, 422), (url, response.text)
        assert requests == [], requests
        local = client.get(
            "/api/models/discover", params={"base_url": "http://127.0.0.1:5000/v1"}
        )
        assert local.status_code == 200
        cloud = client.post(
            "/api/models/discover",
            json={"base_url": "https://example.invalid/v1", "api_key": "test-only-key"},
        )
        assert cloud.status_code == 200
        assert requests == [
            ("http://127.0.0.1:5000/v1", None),
            ("https://example.invalid/v1", "test-only-key"),
        ]


def test_discovery_json_post_retains_explicit_lan_and_checks_unsafe_urls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests = []

    async def fake_discover(url: str, api_key: str | None = None) -> list[str]:
        requests.append((url, api_key))
        return ["fixture"]

    module = importlib.import_module("backend.api.app")
    monkeypatch.setattr(module, "discover_models", fake_discover)
    with TestClient(create_app(tmp_path / "lan.sqlite3")) as client:
        for valid_url in (
            "http://192.168.1.18:5000/v1",
            "http://10.4.3.2:8600/v1",
            "https://lan-llm.internal.example/v1",
            "http://[::1]:5000/v1",
        ):
            model = client.post(
                "/api/models",
                json={
                    "name": "LAN fixture",
                    "base_url": valid_url,
                    "api_key": "LOCAL_SECRET",
                },
            )
            assert model.status_code == 200, (valid_url, model.text)
            assert "LOCAL_SECRET" not in model.text
            discovery = client.post(
                "/api/models/discover",
                json={"base_url": valid_url, "api_key": "LOCAL_SECRET"},
            )
            assert discovery.status_code == 200, (valid_url, discovery.text)
        assert requests == [
            (url, "LOCAL_SECRET")
            for url in (
                "http://192.168.1.18:5000/v1",
                "http://10.4.3.2:8600/v1",
                "https://lan-llm.internal.example/v1",
                "http://[::1]:5000/v1",
            )
        ]
        for unsafe in (
            "http://user:pass@192.168.1.18/v1",
            "http://192.168.1.18:99999/v1",
            "http://192.168.1.18/v1?api_key=secret",
            "http://192.168.1.18/v1#apikey=secret",
            "file:///C:/Windows/win.ini",
            "http://192.168.1.18\\@evil.example/v1",
        ):
            register = client.post("/api/models", json={"name": "bad", "base_url": unsafe})
            discover = client.post("/api/models/discover", json={"base_url": unsafe})
            assert register.status_code == 422, (unsafe, register.text)
            assert discover.status_code == 422, (unsafe, discover.text)
        assert len(requests) == 4


def test_host_header_and_cli_binding_reject_remote_entry_points(tmp_path: Path) -> None:
    with TestClient(create_app(tmp_path / "hosts.sqlite3")) as client:
        for hostname in ("evil.example", "127.0.0.1.evil.example", "169.254.169.254"):
            resp = client.get("/api/health", headers={"host": hostname})
            assert resp.status_code == 400, (hostname, resp.status_code)
        for hostname in ("localhost", "127.0.0.1", "[::1]"):
            resp = client.get("/api/health", headers={"host": hostname})
            assert resp.status_code == 200, (hostname, resp.status_code)
            assert resp.json()["dataset_version"] == "5.2-pilot2"
    root = Path(__file__).resolve().parents[1]
    run = subprocess.run(
        [
            sys.executable, "-B", "-m", "backend.cli", "--results-dir", str(tmp_path),
            "serve", "--host", "0.0.0.0", "--port", "64999",
        ],
        cwd=root, text=True, capture_output=True, timeout=15,
    )
    assert run.returncode != 0
    assert "restricted to loopback" in run.stderr


def test_cli_model_registration_rejects_url_password_and_redacts_api_key(
    tmp_path: Path,
) -> None:
    root = Path(__file__).resolve().parents[1]

    def cli(*arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-B", "-m", "backend.cli", "--results-dir", str(tmp_path), *arguments],
            cwd=root, text=True, capture_output=True, timeout=15,
        )

    insecure = cli(
        "models", "--add", "--name", "bad",
        "--base-url", "http://user:password-in-url@192.168.3.4:5000/v1",
    )
    assert insecure.returncode != 0
    assert "password-in-url" not in insecure.stdout + insecure.stderr
    secure = cli(
        "models", "--add", "--name", "LAN server",
        "--base-url", "http://192.168.3.4:5000/v1",
        "--api-key", "DO-NOT-PRINT-THIS-KEY",
    )
    assert secure.returncode == 0, secure.stderr
    assert "DO-NOT-PRINT-THIS-KEY" not in secure.stdout + secure.stderr
    listing = cli("models")
    assert listing.returncode == 0
    assert "DO-NOT-PRINT-THIS-KEY" not in listing.stdout + listing.stderr
    assert "192.168.3.4:5000/v1" in listing.stdout


def test_password_in_base_url_not_leaked_through_models_and_reports(tmp_path: Path) -> None:
    """Use the dedicated secret field; URL-embedded secrets are publicly exposed."""
    with TestClient(create_app(tmp_path / "keys.sqlite3")) as client:
        secret_url = "http://customer:private-value@127.0.0.1:5000/v1"
        response = client.post(
            "/api/models",
            json={"name": "Sensitive URL", "base_url": secret_url},
        )
        assert response.status_code == 422, response.text
        assert "private-value" not in client.get("/api/models").text
        valid = client.post(
            "/api/models",
            json={
                "name": "Safe auth header",
                "base_url": "http://127.0.0.1:5000/v1",
                "api_key": "secret-in-header",
            },
        )
        assert valid.status_code == 200
        assert valid.json()["has_api_key"] is True
        assert "secret-in-header" not in client.get("/api/models").text


def test_report_html_and_pdf_escape_untrusted_model_name(
    tmp_path: Path,
) -> None:
    with TestClient(create_app(tmp_path / "html.sqlite3")) as client:
        attack = '</script><script>alert("NOEMA_TEST")</script>'
        model = client.post(
            "/api/models",
            json={"name": attack, "base_url": "mock://local"},
        ).json()
        run = client.app.state.store.create_run(model["id"], _manifest(model))
        html_response = client.get(f'/api/reports/{run["id"]}?format=html')
        assert html_response.status_code == 200
        assert "&lt;/script&gt;&lt;script&gt;" in html_response.text
        assert attack not in html_response.text
        pdf_response = client.get(f'/api/reports/{run["id"]}?format=pdf')
        assert pdf_response.status_code == 200
        assert pdf_response.content.startswith(b"%PDF-")
        assert b"/JavaScript" not in pdf_response.content


def test_sqlite_interrupted_history_and_resume_keys_are_preserved(tmp_path: Path) -> None:
    store = Store(tmp_path / "db.sqlite3")
    model = store.put_model({"name": "CPU fixture", "base_url": "mock://local"})
    run = store.create_run(model["id"], _manifest(model, repeats=2))
    store.set_run_status(run["id"], "running")
    store.put_result({
        "run_id": run["id"], "test_id": "F01", "repetition": 0, "score": 0.8,
        "status": "graded", "response": "first", "details": {}, "metrics": {},
    })
    store.event(run["id"], "test_result", {"repetition": 0})
    store.close()
    reopened = Store(tmp_path / "db.sqlite3")
    reopened.mark_interrupted()
    assert reopened.run(run["id"])["status"] == "interrupted"
    assert reopened.completed_keys(run["id"]) == {("F01", 0)}
    assert len(reopened.results(run["id"])) == 1
    reopened.set_run_status(run["id"], "queued")
    reopened.put_result({
        "run_id": run["id"], "test_id": "F01", "repetition": 0, "score": 1.0,
        "status": "graded", "response": "should not overwrite", "details": {}, "metrics": {},
    })
    assert reopened.results(run["id"])[0]["response"] == "first"
    assert reopened.events(run["id"], 0)[0]["payload"]["repetition"] == 0
    reopened.close()


def test_api_cancel_resume_preserves_results_and_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise actual API/runner lifecycle on the synthetic CPU-only model.

    Supply only the relevant known F cases to isolate lifecycle testing from
    unrelated categories' content-generation behavior.
    """
    from backend.core import catalog as catalog_module, runner as runner_module
    from backend.providers.openai import MockProvider
    from benchmark import reliability

    def lifecycle_cases(seed: int):
        return tuple(reliability.generate(seed)[:3])

    monkeypatch.setattr(catalog_module, "generate_catalog", lifecycle_cases)
    monkeypatch.setattr(runner_module, "generate_catalog", lifecycle_cases)

    original = MockProvider.complete

    async def slow_mock(self, prompt: str = "", *, case=None, **kwargs):
        await asyncio.sleep(0.10)
        return await original(self, prompt=prompt, case=case, **kwargs)

    monkeypatch.setattr(MockProvider, "complete", slow_mock)
    with TestClient(create_app(tmp_path / "lifecycle.sqlite3")) as client:
        model = client.post(
            "/api/models", json={"name": "Lifecycle fixture", "base_url": "mock://local"},
        ).json()
        posted = client.post(
            "/api/runs",
            json={
                "model_id": model["id"],
                "suite": "reliability",
                "test_ids": ["F01", "F02", "F03"],
                "repeats": 3,
            },
        )
        assert posted.status_code == 202
        run_id = posted.json()["id"]

        def until(predicate, timeout=10):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                result = client.get(f"/api/runs/{run_id}").json()
                if predicate(result):
                    return result
                time.sleep(0.02)
            pytest.fail(f"Timed out waiting for run: {result['run']['status']}")

        partial = until(lambda result: 2 <= len(result["results"]) < 9)
        before = {
            (item["test_id"], item["repetition"]): item["response"]
            for item in partial["results"]
        }
        assert client.post(f"/api/runs/{run_id}/cancel").status_code == 200
        stopped = until(lambda result: result["run"]["status"] == "cancelled")
        assert stopped["summary"]["capability_official"] is False
        assert 2 <= len(stopped["results"]) < 9
        saved_at_cancel = {
            (item["test_id"], item["repetition"]): item["response"]
            for item in stopped["results"]
        }
        assert before.items() <= saved_at_cancel.items()
        resumed = client.post(f"/api/runs/{run_id}/resume")
        assert resumed.status_code == 200
        final = until(lambda result: result["run"]["status"] == "completed")
        assert len(final["results"]) == 9
        assert final["summary"]["graded"] == 9
        assert final["summary"]["coverage"] == 1
        assert final["summary"]["capability_official"] is False  # partial synthetic
        for result in final["results"]:
            key = result["test_id"], result["repetition"]
            if key in saved_at_cancel:
                assert result["response"] == saved_at_cancel[key]
            assert result["score"] == 1
        events = client.get(f"/api/runs/{run_id}/events").text
        assert '"event": "cancelled"' in events
        assert '"event": "resumed"' in events
        assert '"event": "completed"' in events
