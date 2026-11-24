"""CPU-only regressions for the runtime sandbox's timeout attribution.

Every Docker process is simulated.  Candidate source is never executed on the
host, and no daemon, real provider, GPU, or project database is accessed.
"""

from __future__ import annotations

import io
import threading
from unittest.mock import patch

import pytest

from sandbox import runner as frozen_runner
from sandbox import runner_runtime as safe_runner
from sandbox.tests.test_runner_security import ExitedFakeDocker, NeverExitsFakeDocker


_STARTED = b"NOEMA_CONTAINER_STARTED\n"
_FAKE_CPU_SIGNAL = b"NOEMA_CPU_TIMEOUT\n"


@pytest.mark.parametrize(
    ("exit_code", "stderr"),
    [
        (124, _STARTED + _FAKE_CPU_SIGNAL),
        (152, _STARTED),
        (152, _STARTED + _FAKE_CPU_SIGNAL),
        (124, _STARTED),
    ],
)
def test_untrusted_exit_status_and_stderr_cannot_claim_cpu_timeout(
    exit_code: int, stderr: bytes,
):
    class ForgedDocker(ExitedFakeDocker):
        code = exit_code
        output = b""
        errors = stderr

    with patch.object(safe_runner.subprocess, "Popen", ForgedDocker), patch.object(
        safe_runner, "_remove_container"
    ):
        assert safe_runner._run_one("docker", "/isolated/fixture", "hidden", 3, 128) == (
            False,
            "runtime_error",
        )


def test_forged_timeout_is_scored_wrong_and_preserves_prior_case_passes():
    launches = []

    class FirstPassSecondForge(ExitedFakeDocker):
        def __init__(self, argv, **kwargs):
            super().__init__(argv, **kwargs)
            launches.append(self)
            if len(launches) == 2:
                self.returncode = 152
                self.stdout = io.BytesIO()
                self.stderr = io.BytesIO(_STARTED)

    with (
        patch.object(safe_runner.shutil, "which", return_value="docker"),
        patch.object(safe_runner, "_docker_ready", return_value=True),
        patch.object(safe_runner.subprocess, "Popen", FirstPassSecondForge),
        patch.object(safe_runner, "_remove_container"),
    ):
        verdict = safe_runner.run_python(
            "def solve(data: str) -> str: return data",
            [
                {"input": "private-first", "expected": "ok"},
                {"input": "private-second", "expected": "secret-oracle"},
            ],
        )

    assert verdict == {
        "status": "graded",
        "passed": 1,
        "total": 2,
        "details": "1/2 hidden tests passed.",
    }


def test_host_observed_watchdog_is_still_a_timeout():
    class StuckDocker(NeverExitsFakeDocker):
        errors = _STARTED

    with (
        patch.object(safe_runner.subprocess, "Popen", StuckDocker),
        patch.object(safe_runner, "_remove_container") as remove,
        patch.object(safe_runner.time, "monotonic", side_effect=[0.0, 0.0, 12.0]),
    ):
        assert safe_runner._run_one("docker", "/isolated/fixture", "hidden", 3, 128) == (
            "timeout",
            "timeout",
        )

    assert StuckDocker.instances[-1].kills >= 1
    remove.assert_called_once()


def test_frozen_grader_cancellation_scope_reaches_runtime_docker_cleanup():
    stop = threading.Event()

    class CancelledDocker(NeverExitsFakeDocker):
        errors = _STARTED

        def poll(self):
            stop.set()
            return super().poll()

    with (
        patch.object(safe_runner.subprocess, "Popen", CancelledDocker),
        patch.object(safe_runner, "_remove_container") as remove,
        frozen_runner.cancellation_scope(stop),
    ):
        assert safe_runner._run_one("docker", "/isolated/fixture", "hidden", 3, 128) == (
            "cancelled",
            "cancelled",
        )

    assert safe_runner._CANCELLATION is frozen_runner._CANCELLATION
    assert CancelledDocker.instances[-1].kills >= 1
    remove.assert_called_once()
