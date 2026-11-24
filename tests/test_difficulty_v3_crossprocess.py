"""Expert dataset must be reproducible across independent Python processes.

Hash-randomized set/frozenset iteration may silently alter prompts or private
oracles even when a seed is fixed. Check actual process boundaries, not just
repeated calls under the same interpreter's hash seed. CPU-only, no providers,
Docker, production SQLite, or untrusted code execution.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
CHILD_CODE = r'''
import hashlib
import json
from backend.core.catalog import generate_catalog, public_case, reference_answer, catalog_hash

def sha(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()

rows = {}
for seed in (0, 42, 100, 2027, 99173):
    rows[str(seed)] = {
        case["id"]: {
            "public": sha(public_case(case)),
            "private": sha(case),
            "reference": hashlib.sha256(reference_answer(case).encode("utf-8")).hexdigest(),
        }
        for case in generate_catalog(seed)
    }
print(json.dumps({"catalog": catalog_hash(100), "cases": rows}, sort_keys=True))
'''


def _run(hashseed: int) -> dict:
    env = {**os.environ, "PYTHONHASHSEED": str(hashseed),
           "PYTHONDONTWRITEBYTECODE": "1"}
    completed = subprocess.run(
        [sys.executable, "-B", "-c", CHILD_CODE], cwd=ROOT, env=env,
        capture_output=True, text=True, timeout=120, check=True,
    )
    return json.loads(completed.stdout)


def test_v3_public_private_reference_and_catalog_are_process_stable():
    first = _run(0)
    second = _run(1)
    assert first == second
    manifest = json.loads((ROOT / "benchmark/manifest.json").read_text(encoding="utf-8"))
    assert first["catalog"] == manifest["sha256"]
    assert all(len(entries) == 100 for entries in first["cases"].values())
