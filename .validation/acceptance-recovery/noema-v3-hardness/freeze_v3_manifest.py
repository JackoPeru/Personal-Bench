"""Freeze v3.0 NOEMA catalog after every category and oracle is validated.

Uses trusted generator/reference code only. Does not modify SQLite or access any
model provider. The existing v2.0 manifest must have been archived beforehand.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
from backend.core.catalog import (DATASET_VERSION, MODULES, catalog_hash,
                                  generate_catalog, source_hashes)

ROOT = Path(__file__).resolve().parents[3]
LEGACY_HASH = "084edc805d9dd22ce0dd2d00927a9019c99858903a9e7f6bb1069423d1306df3"


def atomic_json(target: Path, payload: dict) -> None:
    data = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n",
                                 dir=str(target.parent), suffix=".tmp", delete=False) as tmp:
        tmp.write(data)
        name = tmp.name
    try:
        os.replace(name, target)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def main() -> None:
    assert DATASET_VERSION == "3.0", "Active catalog not marked 3.0"
    v2 = json.loads((ROOT / "benchmark/manifests/noema-v2.0-seed100.json").read_text("utf-8"))
    assert v2["sha256"] == LEGACY_HASH and v2["dataset_version"] == "2.0"
    archived = json.loads((ROOT / "benchmark/archives/noema-v2.0-seed100/benchmark/manifest.json").read_text("utf-8"))
    assert v2 == archived, "Version 2.0 archive changed"

    cases = generate_catalog(100)
    assert len(cases) == 100 and len(set(c["id"] for c in cases)) == 100
    expected = [f"{prefix}{i:02d}" for _, prefix, n in MODULES for i in range(1, n + 1)]
    assert [c["id"] for c in cases] == expected
    for c in cases:
        assert c["version"] == "3.0" and c["difficulty"] in {"expert", "very_hard"}, c["id"]
        assert c["prompt"] and isinstance(c["max_tokens"], int) and c["max_tokens"] > 0
    digest = catalog_hash(100)
    assert digest != LEGACY_HASH, "New v3 must not equal the historical v2 fingerprint"
    manifest = {
        "name": "NOEMA-100",
        "dataset_version": DATASET_VERSION,
        "default_seed": 100,
        "categories": {cat: count for cat, _, count in MODULES},
        "grader_source_sha256": source_hashes(),
        "sha256": digest,
    }
    path = ROOT / "benchmark/manifest.json"
    previous = json.loads(path.read_text("utf-8"))
    assert previous["dataset_version"] in ("2.0", "3.0")
    if previous["dataset_version"] == "2.0":
        assert previous == v2, "Original v2 manifest unexpectedly changed"
    else:
        if previous != manifest:
            assert "--refreeze-unreleased" in sys.argv, (
                "Refusing to overwrite an existing v3 manifest without an explicit "
                "unreleased-refreeze authorization"
            )
            # The first v3 attempt was invalidated by an independently
            # reproduced PYTHONHASHSEED-dependent generator. Retain its exact
            # metadata for audit; never present it as an official release.
            prior_receipt = Path(__file__).with_name(
                "invalidated-unreleased-v3-" + previous["sha256"][:12] + ".json"
            )
            if prior_receipt.exists():
                assert json.loads(prior_receipt.read_text("utf-8")) == previous
            else:
                atomic_json(prior_receipt, previous)
    separate = ROOT / "benchmark/manifests/noema-v3.0-seed100.json"
    if separate.exists():
        assert json.loads(separate.read_text("utf-8")) == previous
    atomic_json(path, manifest)
    atomic_json(separate, manifest)
    print("V3_DATASET_VERSION=3.0")
    print("V3_CASE_COUNT=100")
    print("V3_CATALOG_SHA256=" + digest)
    print("V2_ARCHIVED_SHA256=" + LEGACY_HASH)
    print("V3_MANIFEST=" + str(separate))


if __name__ == "__main__":
    main()

