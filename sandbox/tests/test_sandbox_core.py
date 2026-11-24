"""General Docker isolation/cancellation tests preserved during v3 migration.

All tests mock Docker and must never execute submitted model source on host.
The v2 programming-specific contracts are retained separately as legacy.
"""

import io
import threading
import unittest
from unittest.mock import patch

from sandbox import runner

class SandboxTest(unittest.TestCase):
    def test_pre_cancelled_scope_skips_docker_and_does_not_execute_code(self):
        event = threading.Event()
        event.set()
        with patch.object(runner.shutil, "which") as which, \
                patch.object(runner.subprocess, "Popen") as popen:
            with runner.cancellation_scope(event):
                result = runner.run_python(
                    "def solve(data):\n    raise RuntimeError('must not run')",
                    [{"input": "private", "expected": "answer"}],
                )
            which.assert_not_called()
            popen.assert_not_called()
        self.assertEqual(
            result,
            {"status": "cancelled", "passed": 0, "total": 1,
             "details": "Sandbox execution cancelled."},
        )

    def test_nested_scope_restores_previous_event_on_exception(self):
        outer = threading.Event()
        inner = threading.Event()
        outer.set()
        self.assertFalse(runner._cancelled())
        with runner.cancellation_scope(outer):
            self.assertTrue(runner._cancelled())
            with self.assertRaisesRegex(RuntimeError, "intentional"):
                with runner.cancellation_scope(inner):
                    self.assertFalse(runner._cancelled())
                    raise RuntimeError("intentional")
            self.assertTrue(runner._cancelled())
            observed_from_other_thread = []
            separate = threading.Thread(
                target=lambda: observed_from_other_thread.append(runner._cancelled())
            )
            separate.start()
            separate.join(timeout=2)
            self.assertEqual(observed_from_other_thread, [False])
        self.assertFalse(runner._cancelled())

    def test_cancelled_between_cases_discards_partial_passes(self):
        event = threading.Event()
        cases = [{"input": "first", "expected": "ok"},
                 {"input": "second", "expected": "ok"}]

        def first_case(*args):
            event.set()
            return True, "ok"

        with patch.object(runner.shutil, "which", return_value="docker"), \
                patch.object(runner, "_docker_ready", return_value=True), \
                patch.object(runner, "_run_one", side_effect=first_case) as run_one:
            with runner.cancellation_scope(event):
                result = runner.run_python("def solve(data): return 'ok'", cases)
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(result["passed"], 0)
        self.assertEqual(result["total"], len(cases))
        self.assertEqual(run_one.call_count, 1)

    def test_cancellation_while_checking_docker_outranks_unavailable(self):
        event = threading.Event()

        def unavailable_after_cancel(*args):
            event.set()
            return False

        with patch.object(runner.shutil, "which", return_value="docker"), \
                patch.object(runner, "_docker_ready",
                             side_effect=unavailable_after_cancel), \
                patch.object(runner.subprocess, "Popen") as popen:
            with runner.cancellation_scope(event):
                result = runner.run_python(
                    "def solve(data): return data",
                    [{"input": "private", "expected": "private"}],
                )
            popen.assert_not_called()
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(result["passed"], 0)

    def test_background_cancel_kills_process_and_forcibly_removes_container(self):
        event = threading.Event()
        process_started = threading.Event()
        created = []
        results = []
        errors = []
        cases = [{"input": "first-secret", "expected": "first-answer"},
                 {"input": "second-secret", "expected": "second-answer"}]

        class FakeRunningDocker:
            def __init__(self, argv, **kwargs):
                self.argv = argv
                self.stdin = io.BytesIO()
                self.stdout = io.BytesIO()
                self.stderr = io.BytesIO()
                self.returncode = None
                self.killed = threading.Event()
                created.append(self)
                process_started.set()

            def poll(self):
                return self.returncode

            def wait(self, timeout):
                return self.returncode

            def kill(self):
                self.returncode = -9
                self.killed.set()

        def grade_in_worker():
            try:
                with runner.cancellation_scope(event):
                    results.append(
                        runner.run_python("def solve(data): return data", cases)
                    )
            except Exception as exc:
                errors.append(exc)

        with patch.object(runner.shutil, "which", return_value="docker"), \
                patch.object(runner, "_docker_ready", return_value=True), \
                patch.object(runner.subprocess, "Popen", FakeRunningDocker), \
                patch.object(runner, "_remove_container") as remove:
            worker = threading.Thread(target=grade_in_worker)
            worker.start()
            self.assertTrue(process_started.wait(timeout=3))
            self.assertTrue(worker.is_alive())
            event.set()
            worker.join(timeout=4)
            self.assertFalse(worker.is_alive(), "Worker must respond to cancellation.")
            self.assertEqual(errors, [])
            self.assertEqual(len(created), 1, "Second input must not launch.")
            self.assertTrue(created[0].killed.is_set())
            self.assertEqual(
                results,
                [{"status": "cancelled", "passed": 0, "total": 2,
                  "details": "Sandbox execution cancelled."}],
            )
            remove.assert_called_once()
            self.assertEqual(remove.call_args.args[0], "docker")
            self.assertTrue(remove.call_args.args[1].startswith("noema-"))
            self.assertNotIn("first-secret", created[0].argv)
            self.assertNotIn("second-secret", created[0].argv)

    def test_docker_infrastructure_exit_is_unsupported_not_wrong_answer(self):
        # 125/126/127 are Docker CLI launch errors, not a model test failure.
        for exit_code in (125, 126, 127, 1, 137):
            with self.subTest(exit_code=exit_code):
                calls = []

                class FakeExitedDocker:
                    def __init__(self, argv, **kwargs):
                        calls.append(argv)
                        self.stdin = io.BytesIO()
                        self.stdout = io.BytesIO()
                        self.stderr = io.BytesIO(b"docker/container error")
                        self.returncode = exit_code

                    def poll(self):
                        return self.returncode

                    def wait(self, timeout):
                        return self.returncode

                    def kill(self):
                        self.returncode = -9

                with patch.object(runner.shutil, "which", return_value="docker"), \
                        patch.object(runner, "_docker_ready", return_value=True), \
                        patch.object(runner.subprocess, "Popen", FakeExitedDocker), \
                        patch.object(runner, "_remove_container"):
                    result = runner.run_python(
                        "def solve(data): return data",
                        [{"input": "private-case", "expected": "private-case"}],
                    )
                self.assertEqual(
                    result["status"],
                    "unsupported" if exit_code in (125, 126, 127) else "graded",
                )
                self.assertEqual(result["passed"], 0)
                self.assertEqual(len(calls), 1)
                self.assertNotIn("private-case", calls[0])

    def test_daemon_failure_after_success_discards_partial_score(self):
        launch_count = []

        class FakeDocker:
            def __init__(self, argv, **kwargs):
                launch_count.append(argv)
                self.stdin = io.BytesIO()
                self.stderr = io.BytesIO()
                if len(launch_count) == 1:
                    self.returncode = 0
                    self.stdout = io.BytesIO(b'{"answer":"ok"}')
                else:
                    self.returncode = 125
                    self.stdout = io.BytesIO()

            def poll(self):
                return self.returncode

            def wait(self, timeout):
                return self.returncode

            def kill(self):
                self.returncode = -9

        with patch.object(runner.shutil, "which", return_value="docker"), \
                patch.object(runner, "_docker_ready", return_value=True), \
                patch.object(runner.subprocess, "Popen", FakeDocker), \
                patch.object(runner, "_remove_container"):
            result = runner.run_python(
                "def solve(data): return 'ok'",
                [{"input": "first", "expected": "ok"},
                 {"input": "second", "expected": "ok"}],
            )
        self.assertEqual(result["status"], "unsupported")
        self.assertEqual(result["passed"], 0)
        self.assertEqual(result["total"], 2)
        self.assertEqual(len(launch_count), 2)

    def test_output_capture_bounded_and_oracle_absent_from_container(self):
        stream = io.BytesIO(b"x" * (runner._MAX_OUTPUT_BYTES + 10_000))
        captured = bytearray()
        overflow = threading.Event()
        runner._limited_read(stream, captured, overflow)
        self.assertTrue(overflow.is_set())
        self.assertEqual(len(captured), runner._MAX_OUTPUT_BYTES)
        self.assertNotIn("expected", runner._HARNESS)

    def test_malformed_source_never_runs(self):
        with patch.object(runner.shutil, "which") as which:
            for source in ("", "import os", "def solve(", "def nope(data): pass",
                           "def solve(x): return x\n" + "a" * 66000):
                result = runner.run_python(source, [{"input": "{}", "expected": ""}])
                self.assertEqual(result["status"], "invalid")
            which.assert_not_called()

    def test_no_local_exec_when_docker_missing(self):
        with patch.object(runner.shutil, "which", return_value=None):
            result = runner.run_python(
                "def solve(data: str) -> str:\n    return 'ok'\n",
                [{"input": "secret", "expected": "ok"}],
            )
            marker = chr(96) * 3
            fenced_result = runner.run_python(
                marker + "python\ndef solve(data):\n    return data\n" + marker,
                [{"input": "secret", "expected": "secret"}],
            )
        self.assertEqual(result["status"], "unsupported")
        self.assertEqual(fenced_result["status"], "unsupported")
        self.assertEqual(result["passed"], 0)

    def test_bad_internal_fixture_returns_benchmark_error(self):
        result = runner.run_python("def solve(data): return data",
                                   [{"input": "a"}])
        self.assertEqual(result["status"], "benchmark_error")

    def test_container_isolation_flags_and_one_input_only(self):
        observed = {}

        class FakeProcess:
            def __init__(self, argv, **kwargs):
                observed["argv"] = argv
                self.stdin = io.BytesIO()
                self.stdout = io.BytesIO(b'{"answer":"ok"}')
                self.stderr = io.BytesIO()
                self.returncode = 0

            def poll(self):
                return self.returncode

            def wait(self, timeout):
                return self.returncode

            def kill(self):
                self.returncode = -9

        with patch.object(runner.subprocess, "Popen", FakeProcess), \
                patch.object(runner, "_remove_container"):
            good, output = runner._run_one(
                "docker", "/tmp/noema-test", "one-hidden-input", 3, 128
            )
        self.assertTrue(good)
        self.assertEqual(output, "ok")
        args = observed["argv"]
        for flag, value in (
            ("--network", "none"),
            ("--read-only", "--ipc"),
            ("--cap-drop", "ALL"),
            ("--memory", "128m"),
            ("--memory-swap", "128m"),
            ("--user", "65534:65534"),
            ("--pull=never", "--name"),
        ):
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertNotIn("one-hidden-input", args)
        self.assertNotIn("expected-secret", args)
        self.assertNotIn("sh", args)
        self.assertNotIn("bash", args)



