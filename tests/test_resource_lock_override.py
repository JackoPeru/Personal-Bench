"""Private lease isolation without touching any production lock or GPU."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


def test_explicit_inference_lock_path_is_private_to_isolated_process(tmp_path):
    target = tmp_path / "isolated" / "private-inference.lock"
    env = dict(os.environ, NOEMA_INFERENCE_LOCK=str(target), NOEMA_HOME=str(tmp_path))
    script = (
        "import asyncio\n"
        "from backend.core.resource_lock import LOCK_PATH, resource_lease\n"
        f"assert str(LOCK_PATH) == {str(target)!r}\n"
        "async def main():\n"
        "    async with resource_lease():\n"
        "        assert LOCK_PATH.is_file()\n"
        "asyncio.run(main())\n"
    )
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=root, env=env, capture_output=True, text=True, timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert target.is_file() and target.read_bytes() == b"\0"
