"""Independent CPU-only checks for the Docker-only sandbox protocol.

Untrusted submission strings are never executed by these tests. The fake
Docker process records arguments, simulates stdout/stderr/exit status and
allows deterministic timeout and infrastructure failure checks.
"""

from __future__ import annotations

import ast
import io
from pathlib import Path
import subprocess
import threading
import unittest
from unittest.mock import patch

from backend.core.catalog import grade_case
from benchmark import debugging, programming
from sandbox import runner


SOURCE = "def solve(data: str) -> str:\n    return data\n"
CASES = [{"input": "hidden-input-01", "expected": "hidden-answer-01"}]


class RecordingInput(io.BytesIO):
    def __init__(self):
        super().__init__()
        self.sent = None

    def close(self):
        if self.sent is None:
            self.sent = self.getvalue()
        super().close()


class ExitedFakeDocker:
    instances = []
    code = 0
    output = b'{"answer":"ok"}'
    errors = b"NOEMA_CONTAINER_STARTED\n"

    def __init__(self, argv, **kwargs):
        assert kwargs.get("stdin") is subprocess.PIPE
        assert kwargs.get("stdout") is subprocess.PIPE
        assert kwargs.get("stderr") is subprocess.PIPE
        self.argv = argv
        self.stdin = RecordingInput()
        self.stdout = io.BytesIO(type(self).output)
        self.stderr = io.BytesIO(type(self).errors)
        self.returncode = type(self).code
        self.kills = 0
        type(self).instances.append(self)

    def poll(self):
        return self.returncode

    def wait(self, timeout):
        return self.returncode

    def kill(self):
        self.kills += 1
        self.returncode = -9


class NeverExitsFakeDocker(ExitedFakeDocker):
    def __init__(self, argv, **kwargs):
        super().__init__(argv, **kwargs)
        self.returncode = None
        self.started = threading.Event()
        self.started.set()


class RunnerProtocolTest(unittest.TestCase):
    def setUp(self):
        ExitedFakeDocker.instances = []
        NeverExitsFakeDocker.instances = []

    def test_container_harness_compiles_without_running_candidate(self):
        # Compilation is static; no host exec() of candidate source is used.
        tree = ast.parse(runner._HARNESS)
        compile(tree, "<noema-container-harness>", "exec")
        self.assertIn("NOEMA_CONTAINER_STARTED", runner._HARNESS)
        self.assertIn("NOEMA_CPU_TIMEOUT", runner._HARNESS)
        self.assertIn("signal.signal(signal.SIGXCPU, _cpu_timeout)", runner._HARNESS)
        self.assertIn("resource.setrlimit(resource.RLIMIT_CPU", runner._HARNESS)
        self.assertIn("(cpu, cpu + 16)", runner._HARNESS)
        self.assertIn('namespace["solve"](sys.stdin.read())', runner._HARNESS)

    def test_real_cli_shape_is_isolated_and_has_hard_resource_limits(self):
        with patch.object(runner.subprocess, "Popen", ExitedFakeDocker), \
                patch.object(runner, "_remove_container"):
            ok, answer = runner._run_one("docker", "C:\\scratch\\noema", "private-001", 4, 192)
        self.assertEqual((ok, answer), (True, "ok"))
        process, = ExitedFakeDocker.instances
        args = process.argv
        self.assertEqual(args[:3], ["docker", "run", "--rm"])
        self.assertEqual(args.count("--pull=never"), 1)
        self.assertEqual(args[args.index("--network") + 1], "none")
        self.assertEqual(args[args.index("--ipc") + 1], "none")
        self.assertIn("--read-only", args)
        self.assertEqual(args[args.index("--cap-drop") + 1], "ALL")
        self.assertEqual(args[args.index("--security-opt") + 1], "no-new-privileges:true")
        self.assertEqual(args[args.index("--pids-limit") + 1], "32")
        self.assertEqual(args[args.index("--cpus") + 1], "1.0")
        self.assertEqual(args[args.index("--memory") + 1], "192m")
        self.assertEqual(args[args.index("--memory-swap") + 1], "192m")
        self.assertEqual(args[args.index("--user") + 1], "65534:65534")
        self.assertIn("nofile=64:64", args)
        self.assertIn("core=0:0", args)
        self.assertIn("/tmp:rw,noexec,nosuid,nodev,size=8m", args)
        mount = args[args.index("--mount") + 1]
        self.assertEqual(mount, "type=bind,source=C:\\scratch\\noema,target=/submission,readonly")
        self.assertIn(runner._IMAGE, args)
        self.assertEqual(args[-6:], ["python", "-I", "-S", "-B", "/submission/harness.py", "4"])
        self.assertNotIn("sh", args)
        self.assertNotIn("bash", args)
        self.assertNotIn("private-001", args)
        self.assertEqual(process.stdin.sent, b"private-001")
        self.assertEqual(process.kills, 0)
        self.assertIn("resource.setrlimit(resource.RLIMIT_CPU", runner._HARNESS)
        self.assertNotIn("expected", runner._HARNESS)

    def test_timeout_forces_container_removal_and_kills_cli(self):
        # No sleep/wall-clock dependence; deadline is passed on second reading.
        with patch.object(runner.subprocess, "Popen", NeverExitsFakeDocker), \
                patch.object(runner, "_remove_container") as remove, \
                patch.object(runner.time, "monotonic", side_effect=[0.0, 10.0]):
            result = runner._run_one("docker", "/tmp/controlled", "payload", 1, 128)
        self.assertEqual(result, ("timeout", "timeout"))
        process, = NeverExitsFakeDocker.instances
        self.assertEqual(process.kills, 1)
        remove.assert_called_once()
        self.assertEqual(remove.call_args.args[0], "docker")
        self.assertTrue(remove.call_args.args[1].startswith("noema-"))

    def test_timeout_when_docker_cli_exits_during_forced_removal(self):
        # Reproduce an ordinary race: Docker CLI finishes while docker rm -f
        # runs, before the runner can signal the CLI. A timeout must remain a
        # timeout, not become a host benchmark_error from ProcessLookupError.
        processes = []

        class ExitsDuringRemove(NeverExitsFakeDocker):
            def __init__(self, argv, **kwargs):
                super().__init__(argv, **kwargs)
                processes.append(self)

            def kill(self):
                if self.returncode is not None:
                    raise ProcessLookupError("already exited")
                super().kill()

        def force_remove(*args):
            processes[-1].returncode = 0

        with patch.object(runner.shutil, "which", return_value="docker"), \
                patch.object(runner, "_docker_ready", return_value=True), \
                patch.object(runner.subprocess, "Popen", ExitsDuringRemove), \
                patch.object(runner, "_remove_container",
                             side_effect=force_remove) as remove, \
                patch.object(runner.time, "monotonic", side_effect=[0.0, 10.0]):
            result = runner.run_python(
                SOURCE, [{"input": "private", "expected": "secret"}],
                timeout=1,
            )
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["passed"], 0)
        self.assertEqual(result["total"], 1)
        self.assertNotIn("secret", str(result))
        remove.assert_called_once()

    def test_cancel_when_docker_cli_exits_before_kill(self):
        stop = threading.Event()

        class ExitOnPoll(NeverExitsFakeDocker):
            def poll(self):
                if self.returncode is None:
                    self.returncode = 0
                    stop.set()
                    return None
                return self.returncode

            def kill(self):
                raise ProcessLookupError("already exited")

        with patch.object(runner.subprocess, "Popen", ExitOnPoll), \
                patch.object(runner, "_remove_container") as remove:
            with runner.cancellation_scope(stop):
                result = runner._run_one(
                    "docker", "/tmp/controlled", "private", 1, 128,
                )
        self.assertEqual(result, ("cancelled", "cancelled"))
        remove.assert_called_once()

    def test_excess_stdout_fails_and_output_remains_bounded(self):
        class OverflowFake(ExitedFakeDocker):
            output = b"Z" * (runner._MAX_OUTPUT_BYTES + 4096)

        with patch.object(runner.subprocess, "Popen", OverflowFake), \
                patch.object(runner, "_remove_container"):
            result = runner._run_one("docker", "/tmp/controlled", "secret", 1, 128)
        self.assertEqual(result, (False, "output_limit"))

    def test_infrastructure_exits_are_distinguished_from_user_exits(self):
        for rc in (125, 126, 127):
            for started in (False, True):
                with self.subTest(exit_code=rc, container_started=started):
                    class ExitFake(ExitedFakeDocker):
                        code = rc
                        output = b""
                        errors = b"NOEMA_CONTAINER_STARTED\n" if started else b"error: no daemon"

                    with patch.object(runner.subprocess, "Popen", ExitFake), \
                            patch.object(runner, "_remove_container"):
                        result = runner._run_one("docker", "/tmp/controlled", "input", 1, 128)
                    self.assertEqual(result,
                                     (False, "runtime_error") if started else
                                     (None, "sandbox_unavailable"))

    def test_docker_probe_is_read_only_and_requires_cached_image(self):
        calls = []

        def read_only_probe(argv, **kwargs):
            calls.append((argv, kwargs))
            if argv[1:3] == ["image", "inspect"]:
                return subprocess.CompletedProcess(argv, 1, b"", b"image missing")
            return subprocess.CompletedProcess(argv, 0, b"server-version", b"")

        with patch.object(runner.subprocess, "run", side_effect=read_only_probe):
            self.assertFalse(runner._docker_ready("docker"))
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0][:2], ["docker", "info"])
        self.assertEqual(calls[1][0][:3], ["docker", "image", "inspect"])
        self.assertIn(runner._IMAGE, calls[1][0])
        for argv, kwargs in calls:
            self.assertEqual(argv[0], "docker")
            self.assertEqual(kwargs["timeout"], 6)
            self.assertIs(kwargs["stdin"], subprocess.DEVNULL)
            self.assertNotIn("pull", argv)

    def test_end_to_end_fake_docker_mount_contains_no_hidden_inputs_or_oracle(self):
        captured = []

        class InspectMountFake(ExitedFakeDocker):
            def __init__(self, argv, **kwargs):
                super().__init__(argv, **kwargs)
                mount = argv[argv.index("--mount") + 1]
                mount_dir = Path(mount.split(",source=", 1)[1].split(",target=", 1)[0])
                entries = {entry.name: entry.read_text(encoding="utf-8")
                           for entry in mount_dir.iterdir()}
                captured.append(entries)

        with patch.object(runner.shutil, "which", return_value="docker"), \
                patch.object(runner, "_docker_ready", return_value=True), \
                patch.object(runner.subprocess, "Popen", InspectMountFake), \
                patch.object(runner, "_remove_container"):
            grade = runner.run_python(
                "def solve(data): return 'ok'",
                [{"input": "CONFIDENTIAL_INPUT_8749",
                  "expected": "CONFIDENTIAL_ORACLE_8733"}],
            )
        self.assertEqual(grade["status"], "graded")
        self.assertEqual((grade["passed"], grade["total"]), (0, 1))
        self.assertEqual(len(captured), 1)
        files, = captured
        self.assertEqual(set(files), {"answer.py", "harness.py"})
        self.assertIn("def solve(data)", files["answer.py"])
        self.assertNotIn("CONFIDENTIAL_INPUT_8749", str(files))
        self.assertNotIn("CONFIDENTIAL_ORACLE_8733", str(files))

    def test_output_overflow_reaps_stuck_container(self):
        class OverflowingDocker(NeverExitsFakeDocker):
            output = b"X" * (runner._MAX_OUTPUT_BYTES + 3000)

        with patch.object(runner.subprocess, "Popen", OverflowingDocker), \
                patch.object(runner, "_remove_container") as remove:
            result = runner._run_one("docker", "/tmp/controlled", "private", 10, 128)
        self.assertEqual(result, (False, "output_limit"))
        self.assertGreaterEqual(OverflowingDocker.instances[-1].kills, 1)
        remove.assert_called_once()

    def test_cpu_rlimit_event_returns_distinct_timeout(self):
        class CPUExhausted(ExitedFakeDocker):
            code = 124
            output = b""
            errors = b"NOEMA_CONTAINER_STARTED\nNOEMA_CPU_TIMEOUT\n"

        with patch.object(runner.subprocess, "Popen", CPUExhausted), \
                patch.object(runner, "_remove_container"):
            self.assertEqual(
                runner._run_one("docker", "/tmp/controlled", "secret", 2, 128),
                ("timeout", "timeout"),
            )

        # The Linux Docker image's default SIGXCPU termination is 128+24.
        class DefaultSIGXCPU(ExitedFakeDocker):
            code = 152
            output = b""

        with patch.object(runner.subprocess, "Popen", DefaultSIGXCPU), \
                patch.object(runner, "_remove_container"):
            self.assertEqual(
                runner._run_one("docker", "/tmp/controlled", "secret", 2, 128),
                ("timeout", "timeout"),
            )

    def test_cpu_or_wall_timeout_discards_prior_passes_and_secrets(self):
        for exit_code, errors in ((124, b"NOEMA_CPU_TIMEOUT\n"), (152, b"")):
            with self.subTest(exit_code=exit_code):
                launches = []

                class FirstSucceedsSecondTimesOut(ExitedFakeDocker):
                    def __init__(self, argv, **kwargs):
                        super().__init__(argv, **kwargs)
                        launches.append(argv)
                        if len(launches) == 2:
                            self.returncode = exit_code
                            self.stdout = io.BytesIO()
                            self.stderr = io.BytesIO(b"NOEMA_CONTAINER_STARTED\n" + errors)

                with patch.object(runner.shutil, "which", return_value="docker"), \
                        patch.object(runner, "_docker_ready", return_value=True), \
                        patch.object(runner.subprocess, "Popen", FirstSucceedsSecondTimesOut), \
                        patch.object(runner, "_remove_container"):
                    result = runner.run_python(
                        SOURCE,
                        [{"input": "private-first-input", "expected": "ok"},
                         {"input": "private-second-input", "expected": "hidden-second-answer"}],
                    )
                self.assertEqual(
                    result,
                    {"status": "timeout", "passed": 0, "total": 2,
                     "details": "Sandbox execution timed out."},
                )
                self.assertEqual(len(launches), 2)
                self.assertNotIn("private-first-input", str(result))
                self.assertNotIn("hidden-second-answer", str(result))

    def test_wall_deadline_after_one_success_discards_partial_completion(self):
        launches = []

        class FirstSucceedsThenStalls(ExitedFakeDocker):
            def __init__(self, argv, **kwargs):
                super().__init__(argv, **kwargs)
                launches.append(self)
                if len(launches) == 2:
                    self.returncode = None
                    self.stdout = io.BytesIO()

        with patch.object(runner.shutil, "which", return_value="docker"), \
                patch.object(runner, "_docker_ready", return_value=True), \
                patch.object(runner.subprocess, "Popen", FirstSucceedsThenStalls), \
                patch.object(runner, "_remove_container") as remove, \
                patch.object(runner.time, "monotonic", side_effect=[0.0, 0.0, 11.0]):
            result = runner.run_python(
                SOURCE,
                [{"input": "first-private", "expected": "ok"},
                 {"input": "second-private", "expected": "secret-answer"}],
                timeout=1,
            )
        self.assertEqual(
            result,
            {"status": "timeout", "passed": 0, "total": 2,
             "details": "Sandbox execution timed out."},
        )
        self.assertEqual(len(launches), 2)
        self.assertEqual(launches[1].kills, 1)
        remove.assert_called_once()
        self.assertNotIn("secret-answer", str(result))
        self.assertNotIn("second-private", str(result))

    def test_cancellation_outranks_wall_deadline(self):
        stop_event = threading.Event()

        class StopDuringPoll(NeverExitsFakeDocker):
            def poll(self):
                stop_event.set()
                return self.returncode

        with patch.object(runner.subprocess, "Popen", StopDuringPoll), \
                patch.object(runner, "_remove_container") as remove, \
                patch.object(runner.time, "monotonic", side_effect=[0.0, 11.0]):
            with runner.cancellation_scope(stop_event):
                result = runner._run_one(
                    "docker", "/tmp/controlled", "private", 1, 128
                )
        self.assertEqual(result, ("cancelled", "cancelled"))
        remove.assert_called_once()
        self.assertEqual(StopDuringPoll.instances[-1].kills, 1)

    def test_programming_grade_preserves_timeout_status_for_upstream(self):
        class TimeoutDocker(ExitedFakeDocker):
            code = 124
            output = b""
            errors = b"NOEMA_CONTAINER_STARTED\nNOEMA_CPU_TIMEOUT\n"

        case = programming.generate(103)[0]
        with patch.object(runner.shutil, "which", return_value="docker"), \
                patch.object(runner, "_docker_ready", return_value=True), \
                patch.object(runner.subprocess, "Popen", TimeoutDocker), \
                patch.object(runner, "_remove_container"):
            result = programming.grade(case, programming.reference(case))
        # The backend catalog converts timeout into an absent official score.
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["score"], 0)
        self.assertNotIn(case["_tests"][0]["input"], str(result))

    def test_resource_exhaustion_and_runtime_failure_remain_non_timeout(self):
        for rc, expected in ((137, "resource_limit"), (1, "runtime_error"),
                             (124, "runtime_error")):
            with self.subTest(rc=rc):
                class FailingDocker(ExitedFakeDocker):
                    code = rc
                    output = b""

                with patch.object(runner.subprocess, "Popen", FailingDocker), \
                        patch.object(runner, "_remove_container"):
                    self.assertEqual(
                        runner._run_one("docker", "/tmp/controlled", "hidden", 2, 128),
                        (False, expected),
                    )

    def test_unicode_invalid_source_and_cases_are_rejected_without_subprocess(self):
        with patch.object(runner.shutil, "which") as which, \
                patch.object(runner.subprocess, "Popen") as popen:
            invalid_source = runner.run_python(
                "def solve(data):\n    return '" + chr(0xD800) + "'\n", CASES,
            )
            invalid_fixture = runner.run_python(
                SOURCE, [{"input": "\ud800", "expected": "ok"}],
            )
            invalid_oracle = runner.run_python(
                SOURCE, [{"input": "ok", "expected": "\udfff"}],
            )
            invalid_module = runner.run_python(
                "def solve(data):\n    return data\nreturn 'illegal at module level'\n", CASES,
            )
            which.assert_not_called()
            popen.assert_not_called()
        self.assertEqual(invalid_source["status"], "invalid")
        self.assertEqual(invalid_fixture["status"], "benchmark_error")
        self.assertEqual(invalid_oracle["status"], "benchmark_error")
        self.assertEqual(invalid_module["status"], "invalid")

    def test_all_35_reference_and_wrong_responses_never_execute_on_host_without_docker(self):
        # No candidate Python execution, even for a trusted reference, when
        # daemon is unavailable. Covers both P and D integration paths.
        reference_count = wrong_count = 0
        with patch.object(runner.shutil, "which", return_value=None), \
                patch.object(runner.subprocess, "Popen") as popen, \
                patch.object(runner.subprocess, "run") as run:
            for module, count in ((programming, 20), (debugging, 15)):
                cases = module.generate(20261118)
                self.assertEqual(len(cases), count)
                for case in cases:
                    with self.subTest(case=case["id"]):
                        reference_result = module.grade(case, module.reference(case))
                        wrong_result = module.grade(case, SOURCE)
                        self.assertEqual(reference_result["status"], "unsupported")
                        self.assertEqual(wrong_result["status"], "unsupported")
                        if module is debugging:
                            self.assertIsNone(reference_result["score"])
                            self.assertIsNone(wrong_result["score"])
                        else:
                            self.assertIn(reference_result["score"], (0, None))
                            self.assertIn(wrong_result["score"], (0, None))
                        # The catalog is the canonical scoring contract:
                        # Docker-unavailable evaluations cannot be official.
                        canonical_reference = grade_case(
                            case, module.reference(case)
                        )
                        canonical_wrong = grade_case(case, SOURCE)
                        for canonical in (canonical_reference, canonical_wrong):
                            self.assertEqual(canonical["status"], "unsupported")
                            self.assertIsNone(canonical["score"])
                        reference_count += 1
                        wrong_count += 1
            popen.assert_not_called()
            run.assert_not_called()
        self.assertEqual((reference_count, wrong_count), (35, 35))


if __name__ == "__main__":
    unittest.main()
