"""Read-only NOEMA-100 v3.0 release integrity and acceptance verifier.

Never opens the production SQLite database and never launches Docker/LLMs.
Run after the final Python suite and frontend build have completed.
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re

from backend.core.catalog import (
    DATASET_VERSION, MODULES, catalog_hash, generate_catalog,
    public_case, source_hashes,
)
from backend.core.runner_runtime import _runtime_source_sha256
from backend.core.scoring_runtime import runtime_provenance_attested
from backend.core.runner_runtime import build_manifest


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
V2_HASH = "084edc805d9dd22ce0dd2d00927a9019c99858903a9e7f6bb1069423d1306df3"
V3_HASH = "60a98cbacee04e1a11cb26d8caa253a2adfabac2f38ceb017533735f0a3267ef"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def main() -> None:
    v2 = load(ROOT / "benchmark/manifests/noema-v2.0-seed100.json")
    archive = ROOT / "benchmark/archives/noema-v2.0-seed100"
    assert v2 == load(archive / "benchmark/manifest.json")
    assert v2["sha256"] == V2_HASH and v2["dataset_version"] == "2.0"
    snapshot = load(archive / "archive-integrity.json")
    assert len(snapshot["files"]) == 13
    for item in snapshot["files"]:
        assert digest(archive / item["path"]) == item["sha256"]
    tests_snapshot = load(archive / "legacy-tests-integrity.json")
    assert len(tests_snapshot) >= 50
    for item in tests_snapshot:
        assert digest(ROOT / item["archive"]) == item["sha256"]

    manifest = load(ROOT / "benchmark/manifest.json")
    assert manifest == load(ROOT / "benchmark/manifests/noema-v3.0-seed100.json")
    assert DATASET_VERSION == manifest["dataset_version"] == "3.0"
    assert manifest["sha256"] == catalog_hash(100) == V3_HASH
    assert manifest["grader_source_sha256"] == source_hashes()
    assert manifest["categories"] == {c: n for c, _, n in MODULES}

    old = load(archive / "public-fingerprints-seed100.json")
    old_hashes = {entry["id"]: entry["prompt_sha256"]
                  for cases in old.values() for entry in cases}
    current = generate_catalog(100)
    assert len(current) == len(old_hashes) == 100
    changed = 0
    for case in current:
        assert case["version"] == "3.0"
        assert case["difficulty"] in {"expert", "very_hard"}
        public = public_case(case)
        assert not any(key.startswith("_") for key in public)
        changed += digest_data(public["prompt"]) != old_hashes[case["id"]]
    assert changed == 100

    active_runtime = _runtime_source_sha256()
    assert set(active_runtime) == {
        "scoring_runtime", "runner_runtime", "provider_openai", "sandbox_runtime",
    }
    model = {"id": "v3-integrity", "name": "v3-integrity", "base_url": "mock://local"}
    probe = build_manifest(model, test_ids=["R01"])
    assert probe["dataset_hash"] == V3_HASH
    assert probe["runtime_source_sha256"] == active_runtime
    assert runtime_provenance_attested(probe)

    stdout = (HERE / "pytest-v3-final.log").read_bytes()
    log = stdout.decode("utf-16" if stdout.startswith((b"\xff\xfe", b"\xfe\xff"))
                        else "utf-8-sig", errors="replace")
    final = re.search(
        r"(?m)^([0-9]+) passed, ([0-9]+) skipped, ([0-9]+) warning, "
        r"([0-9]+) subtests passed in ([0-9.]+)s", log,
    )
    assert final, "No successful, completed pytest-v3-final.log summary"
    assert "FAILED " not in log and "ERROR " not in log

    html = (ROOT / "frontend/dist/index.html").read_text(encoding="utf-8")
    bundle = re.search(r'/assets/(index-[^"/]+\.js)', html)
    assert bundle and (ROOT / "frontend/dist/assets" / bundle.group(1)).exists()

    print(json.dumps({
        "result": "PASS_NOEMA_V3_EXPERT_HARDNESS_FROZEN",
        "dataset_version": DATASET_VERSION,
        "dataset_fingerprint": V3_HASH,
        "historical_v2_fingerprint": V2_HASH,
        "archived_v2_source_count": len(snapshot["files"]),
        "archived_v2_test_count": len(tests_snapshot),
        "v3_cases": len(current),
        "materially_changed_prompts_count": changed,
        "pytest_passed": int(final.group(1)),
        "pytest_skipped": int(final.group(2)),
        "pytest_warnings": int(final.group(3)),
        "pytest_subtests_passed": int(final.group(4)),
        "pytest_seconds": float(final.group(5)),
        "frontend_bundle": bundle.group(1),
        "runtime_sha256": active_runtime,
        "docker_started": False,
        "real_models_used": False,
        "production_database_opened": False,
    }, ensure_ascii=False, indent=2))


def digest_data(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    main()
