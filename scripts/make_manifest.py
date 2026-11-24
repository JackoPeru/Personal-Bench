"""Regenerate the private dataset manifest after an intentional version change."""

from __future__ import annotations

import json
from pathlib import Path

from backend.core.catalog import DATASET_VERSION, MODULES, catalog_hash, source_hashes


def main():
    target = Path(__file__).resolve().parents[1] / "benchmark" / "manifest.json"
    obj = {"name": "NOEMA-100", "dataset_version": DATASET_VERSION,
           "default_seed": 100, "sha256": catalog_hash(100),
           "categories": {category: count for category, _, count in MODULES},
           "grader_source_sha256": source_hashes()}
    target.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
