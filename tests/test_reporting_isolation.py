"""Report persistence must stay beside the selected Store, never in project reports.

Only synthetic Store rows are used. Run with --basetemp under .validation.
No provider, Docker, GPU, production database or project reports are touched.
"""

from __future__ import annotations

import os
import json
from pathlib import Path

import pytest

from backend import reporting
from backend.storage.db import Store


@pytest.fixture
def report_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # The unfixed implementation reads reporting.PROJECT_ROOT. Redirect that
    # reference to an isolated sentinel even when reproducing the RED test.
    fake_project_root = tmp_path / "isolated-project-root"
    monkeypatch.setattr(reporting, "PROJECT_ROOT", fake_project_root, raising=False)
    home = tmp_path / "isolated-home"
    store = Store(home / "data" / "synthetic.sqlite3")
    try:
        model = store.put_model({
            "name": '=HYPERLINK("https://example.invalid", "synthetic")',
            "base_url": "mock://local",
            "provider_model": "fixture",
            "engine": "mock",
        })
        manifest = {
            "dataset_version": "1.2",
            "dataset_hash": "synthetic-report-test",
            "seed": 100,
            # One graded result out of two planned tests: coverage is 50%,
            # while the graded-only score remains 100/100.
            "test_ids": ["R01", "R02"],
            "repeats": 1,
            "synthetic": True,
            "model": model,
        }
        run = store.create_run(model["id"], manifest)
        store.put_result({
            "run_id": run["id"],
            "test_id": "R01",
            "repetition": 0,
            "status": "graded",
            "score": 1.0,
            "response": "=1+2",
            "details": {"details": "synthetic only"},
            "duration": 0.01,
        })
        store.set_run_status(run["id"], "completed")
        yield store, run["id"], home, fake_project_root
    finally:
        store.close()


def _capture_export(monkeypatch: pytest.MonkeyPatch) -> list[bytes]:
    original = reporting.export_report
    captured: list[bytes] = []

    def capture(store: Store, run_id: str, fmt: str = "json"):
        payload, media_type = original(store, run_id, fmt)
        captured.append(payload)
        return payload, media_type

    monkeypatch.setattr(reporting, "export_report", capture)
    return captured


@pytest.mark.parametrize("fmt", ["json", "csv", "html", "pdf"])
def test_default_folder_follows_isolated_store_and_preserves_export_bytes(
    report_fixture, monkeypatch: pytest.MonkeyPatch, fmt: str
):
    store, run_id, home, fake_project_root = report_fixture
    if fmt == "pdf":
        pytest.importorskip("reportlab")
    captured = _capture_export(monkeypatch)

    target = reporting.save_report(store, run_id, fmt)

    assert target == home / "reports" / f"NOEMA-{run_id}.{fmt}"
    assert target.read_bytes() == captured[0]
    assert list(target.parent.iterdir()) == [target]  # no leftover temp file
    assert not (fake_project_root / "reports").exists()
    if fmt == "pdf":
        assert target.read_bytes().startswith(b"%PDF")
    elif fmt == "csv":
        assert target.read_bytes().startswith(b"\xef\xbb\xbf")
        assert b"'=1+2" in target.read_bytes()
    else:
        assert b"NOEMA-100" in target.read_bytes()


@pytest.mark.parametrize("fmt", ["json", "csv", "html", "pdf"])
def test_explicit_folder_overrides_isolated_default_without_changing_bytes(
    report_fixture, monkeypatch: pytest.MonkeyPatch, fmt: str
):
    store, run_id, home, fake_project_root = report_fixture
    if fmt == "pdf":
        pytest.importorskip("reportlab")
    custom = home / "chosen-output"
    captured = _capture_export(monkeypatch)

    target = reporting.save_report(
        store, run_id, fmt, folder=str(custom) if fmt == "json" else custom
    )

    assert target == custom / f"NOEMA-{run_id}.{fmt}"
    assert target.read_bytes() == captured[0]
    assert list(custom.iterdir()) == [target]
    assert not (home / "reports").exists()
    assert not (fake_project_root / "reports").exists()


def test_replace_is_same_directory_and_previous_file_is_whole_until_swap(
    report_fixture, monkeypatch: pytest.MonkeyPatch
):
    store, run_id, home, fake_project_root = report_fixture
    reports = home / "reports"
    reports.mkdir()
    target = reports / f"NOEMA-{run_id}.json"
    target.write_bytes(b"previous-complete-report")
    captured = _capture_export(monkeypatch)
    original_replace = os.replace
    swaps: list[tuple[Path, Path]] = []

    def observe_replace(src: str | os.PathLike, dst: str | os.PathLike):
        source, destination = Path(src), Path(dst)
        assert source.parent == destination.parent == reports
        assert destination == target
        assert source != destination
        assert source.is_file()
        assert target.read_bytes() == b"previous-complete-report"
        assert source.read_bytes() == captured[0]
        swaps.append((source, destination))
        return original_replace(src, dst)

    monkeypatch.setattr(reporting.os, "replace", observe_replace)
    assert reporting.save_report(store, run_id, "json") == target
    assert len(swaps) == 1
    assert target.read_bytes() == captured[0]
    assert list(reports.iterdir()) == [target]
    assert not (fake_project_root / "reports").exists()


def test_failed_replace_keeps_existing_bytes_and_removes_temporary_file(
    report_fixture, monkeypatch: pytest.MonkeyPatch
):
    store, run_id, home, fake_project_root = report_fixture
    reports = home / "reports"
    reports.mkdir()
    target = reports / f"NOEMA-{run_id}.json"
    target.write_bytes(b"previous-complete-report")
    observed: list[Path] = []

    def fail_replace(src: str | os.PathLike, dst: str | os.PathLike):
        source, destination = Path(src), Path(dst)
        assert source.parent == destination.parent == reports
        assert source.is_file()
        observed.append(source)
        raise OSError("synthetic failure before atomic replacement")

    monkeypatch.setattr(reporting.os, "replace", fail_replace)
    with pytest.raises(OSError, match="synthetic failure"):
        reporting.save_report(store, run_id, "json")

    assert len(observed) == 1
    assert target.read_bytes() == b"previous-complete-report"
    assert list(reports.iterdir()) == [target]
    assert not observed[0].exists()
    assert not (fake_project_root / "reports").exists()


def test_failed_export_does_not_create_empty_report_directory(report_fixture):
    store, _, home, fake_project_root = report_fixture
    chosen = home / "unused-reports"

    with pytest.raises(KeyError):
        reporting.save_report(store, "missing-run", "json", folder=chosen)

    assert not chosen.exists()
    assert not (fake_project_root / "reports").exists()


def test_flat_custom_store_path_keeps_default_report_inside_private_directory(tmp_path):
    """The optional Store(path) need not live in a directory named data."""
    store = Store(tmp_path / "custom-database.sqlite3")
    try:
        model = store.put_model({"name": "trusted synthetic", "base_url": "mock://local"})
        manifest = {
            "dataset_version": "1.2", "dataset_hash": "private-test-only",
            "test_ids": ["R01"], "repeats": 1, "synthetic": True,
            "model": model,
        }
        run = store.create_run(model["id"], manifest)
        store.put_result({
            "run_id": run["id"], "test_id": "R01", "repetition": 0,
            "status": "graded", "score": 1.0, "response": "trusted",
            "details": {}, "metrics": {},
        })
        store.set_run_status(run["id"], "completed")
        output = reporting.save_report(store, run["id"], "json")
        assert output.parent == tmp_path / "reports"
        assert output.is_file()
    finally:
        store.close()


def _readable_report(
    store: Store, run_id: str, fmt: str, monkeypatch: pytest.MonkeyPatch,
) -> bytes:
    if fmt == "pdf":
        from reportlab.pdfgen import canvas

        original_canvas = canvas.Canvas

        def uncompressed_canvas(*args, **kwargs):
            # Keep the generated PDF genuine while making its first-page text
            # stream inspectable without extra PDF parsing dependencies.
            kwargs.update(pageCompression=0, invariant=1)
            return original_canvas(*args, **kwargs)

        monkeypatch.setattr(canvas, "Canvas", uncompressed_canvas)
    result, _ = reporting.export_report(store, run_id, fmt)
    return result


@pytest.mark.parametrize("fmt", ["html", "pdf"])
def test_partial_synthetic_report_prominently_disclaims_100_point_score(
    report_fixture, monkeypatch: pytest.MonkeyPatch, fmt: str
):
    store, run_id, _, _ = report_fixture
    if fmt == "pdf":
        pytest.importorskip("reportlab")
    body = _readable_report(store, run_id, fmt, monkeypatch)
    assert b"NOT OFFICIAL / SYNTHETIC" in body
    assert b"Provisional graded-only score" in body
    assert b"Coverage" in body and b"50.0%" in body
    assert body.find(b"NOT OFFICIAL / SYNTHETIC") < body.find(b"Provisional graded-only score")
    if fmt == "html":
        assert b'role="status"' in body
        assert b"Official false" in body
    else:
        assert body.startswith(b"%PDF")
        assert b"Official: false" in body

    # The presentation change must not change the score or exported metadata.
    raw_json, _ = reporting.export_report(store, run_id, "json")
    report = json.loads(raw_json)
    assert report["summary"]["capability_score"] == 100.0
    assert report["summary"]["coverage_pct"] == 50.0
    assert report["summary"]["capability_official"] is False
    assert report["run"]["manifest"]["synthetic"] is True


@pytest.mark.parametrize("fmt", ["html", "pdf"])
def test_incomplete_live_report_is_provisional_without_synthetic_label(
    report_fixture, monkeypatch: pytest.MonkeyPatch, fmt: str
):
    store, run_id, _, _ = report_fixture
    if fmt == "pdf":
        pytest.importorskip("reportlab")
    original = store.run(run_id)
    new_manifest = {**original["manifest"], "synthetic": False}
    live = store.create_run(original["model_id"], new_manifest)
    store.put_result({
        "run_id": live["id"], "test_id": "R01", "repetition": 0,
        "status": "graded", "score": 1.0, "response": "synthetic test row",
        "details": {},
    })

    body = _readable_report(store, live["id"], fmt, monkeypatch)
    assert b"NOT OFFICIAL" in body
    assert b"NOT OFFICIAL / SYNTHETIC" not in body
    assert b"Provisional graded-only score" in body
    assert b"50.0%" in body


def test_fully_graded_non_synthetic_report_remains_official(
    report_fixture, monkeypatch: pytest.MonkeyPatch
):
    from backend.core.catalog import MODULES

    store, run_id, _, _ = report_fixture
    original = store.run(run_id)
    all_ids = [f"{prefix}{n:02d}" for _, prefix, count in MODULES for n in range(1, count + 1)]
    assert len(all_ids) == 100
    manifest = {**original["manifest"], "test_ids": all_ids, "synthetic": False}
    full = store.create_run(original["model_id"], manifest)
    for test_id in all_ids:
        store.put_result({
            "run_id": full["id"], "test_id": test_id, "repetition": 0,
            "status": "graded", "score": 1.0, "response": "fixture", "details": {},
        })

    # Full coverage is necessary, not sufficient: the run must be terminal
    # completed before its summary can be designated official.
    store.set_run_status(full["id"], "completed")
    html_report = _readable_report(store, full["id"], "html", monkeypatch)
    assert b"Official capability score" in html_report
    assert b"NOT OFFICIAL" not in html_report
    assert b"Official true" in html_report
    assert b"100.0%" in html_report
    metadata, _ = reporting.export_report(store, full["id"], "json")
    assert json.loads(metadata)["summary"]["capability_official"] is True
