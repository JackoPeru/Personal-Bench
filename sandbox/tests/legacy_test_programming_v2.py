"""Run from workspace root: python -m unittest sandbox.tests.test_programming."""

import io
import itertools
import json
import random
import threading
import unittest
from unittest.mock import Mock, patch

from benchmark import programming
from sandbox import runner


class ProgrammingCasesTest(unittest.TestCase):
    def test_exactly_twenty_unique_reproducible_tasks(self):
        cases = programming.generate(20261117)
        self.assertEqual([c["id"] for c in cases],
                         [f"P{i:02d}" for i in range(1, 21)])
        self.assertEqual(cases, programming.generate(20261117))
        self.assertNotEqual(
            [c["_tests"] for c in cases],
            [c["_tests"] for c in programming.generate(20261118)],
        )
        for case in cases:
            self.assertEqual(case["category"], "programming")
            self.assertEqual(case["version"], "2.0")
            self.assertEqual(case["seed"], 20261117)
            self.assertEqual(len(case["_tests"]), 12)
            self.assertEqual(len(case["metadata"]["public_examples"]), 2)
            self.assertTrue(case["prompt"].startswith(case["title"]))
            self.assertNotIn("_tests", case["prompt"])
            public_inputs = {e["input"] for e in case["metadata"]["public_examples"]}
            self.assertTrue(all(t["input"] not in public_inputs for t in case["_tests"]))

    def test_reference_executable_and_all_tests_match_oracle(self):
        for seed in (0, 1, 37, -31):
            for case in programming.generate(seed):
                with self.subTest(seed=seed, id=case["id"]):
                    namespace = {}
                    # Trusted source authored in this module, never a submission.
                    exec(programming.reference(case), namespace)
                    self.assertTrue(callable(namespace.get("solve")))
                    for sample in (case["metadata"]["public_examples"] +
                                   [{"input": c["input"], "output": c["expected"]}
                                    for c in case["_tests"]]):
                        actual = namespace["solve"](sample["input"])
                        self.assertIsInstance(actual, str)
                        self.assertEqual(actual, sample["output"])

    def test_fixed_public_examples_for_hard_v20(self):
        """Frozen examples catch format drift; independent solvers live in hard-v2 tests."""
        known = {
            "P01": "[10,4]",
            "P02": "[7,5,8]",
            "P03": '[["red","blue"],["blue","red"]]',
            "P04": "3",
            "P05": "1",
            "P06": '{"length":4,"starts":[0]}',
            "P07": '{"order":["a","b","c"],"unique":false,"layers":[["a","b"],["c"]]}',
            "P08": "4",
            "P09": '["11100","220","192"]',
            "P10": '{"min":2,"ways":1}',
            "P11": '{"matrix":[[1,4],[2,5],[3,6]],"sums":[12]}',
            "P12": '{"maxima":[4,12,12,8],"medians":["3","7","15/2","11/2"]}',
            "P13": "/real/z",
            "P14": '{"message":"AB","missing":[],"corrupt":[1]}',
            "P15": "13",
            "P16": "29B1",
            "P17": "[1,1]",
            "P18": '{"cuts":1,"ways":1}',
            "P19": '["run","two words","x y"]',
            "P20": "-7",
        }
        for case in programming.generate(0):
            with self.subTest(id=case["id"]):
                self.assertEqual(
                    case["metadata"]["public_examples"][0]["output"],
                    known[case["id"]],
                )

    def test_private_oracle_not_in_public_projection(self):
        public_keys = ("id", "title", "category", "difficulty", "version",
                       "seed", "prompt", "max_tokens", "timeout", "metadata")
        for case in programming.generate(47):
            projection = {key: case[key] for key in public_keys}
            serialized = json.dumps(projection)
            self.assertNotIn('"_tests"', serialized)
            self.assertNotIn('"_memory_mb"', serialized)
            self.assertNotIn('"expected"', serialized)
            self.assertNotIn('"reference"', serialized)

    def test_grade_statuses_are_scored_conservatively(self):
        case = programming.generate(4)[0]
        with patch.object(programming, "run_python", return_value={
            "status": "graded", "passed": 3, "total": 12,
            "details": "3/12 hidden tests passed.",
        }):
            self.assertEqual(programming.grade(case, "def solve(data):return 'x'"),
                             {"score": 0.25, "status": "graded",
                              "details": "3/12 hidden tests passed."})
        with patch.object(programming, "run_python", return_value={
            "status": "unsupported", "passed": 0, "total": 12,
            "details": "Docker missing.",
        }):
            answer = programming.grade(case, programming.reference(case))
            self.assertEqual((answer["score"], answer["status"]),
                             (0.0, "unsupported"))
        with patch.object(programming, "run_python", return_value={
            "status": "cancelled", "passed": 0, "total": 12,
            "details": "Sandbox execution cancelled.",
        }):
            answer = programming.grade(case, programming.reference(case))
            self.assertEqual((answer["score"], answer["status"]),
                             (0.0, "cancelled"))

    def test_v20_algorithm_edges_against_independent_bruteforce(self):
        """New P02/P06/P15 independent exhaustive checks, not v1 helpers."""
        rng = random.Random(3811)
        closers = {')': '(', ']': '[', '}': '{'}

        def balanced(text):
            opened = []
            for char in text:
                if char in "([{":
                    opened.append(char)
                elif char in closers and opened and opened[-1] == closers[char]:
                    opened.pop()
                else:
                    return False
            return not opened

        for _ in range(60):
            segments = [sorted([rng.randint(-6, 6), rng.randint(-6, 6)])
                        for _ in range(rng.randint(0, 6))]
            live = [tuple(part) for part in segments]
            events = []
            union_counts = []
            def covered():
                return len({point for a, b in live for point in range(a, b + 1)})
            union_counts.append(covered())
            for _event in range(rng.randint(0, 8)):
                if live and rng.random() < .45:
                    a, b = live.pop(rng.randrange(len(live)))
                    events.append(["remove", a, b])
                else:
                    a, b = sorted((rng.randint(-12, 12), rng.randint(-12, 12)))
                    live.append((a, b))
                    events.append(["add", a, b])
                union_counts.append(covered())
            answer = programming._SOLVERS["P02"](
                json.dumps({"segments": segments, "events": events})
            )
            self.assertEqual(json.loads(answer), union_counts)

            brackets = "".join(rng.choice("()[]{}x") for _ in range(rng.randint(0, 12)))
            valid_substrings = [(b - a, a)
                                for a in range(len(brackets))
                                for b in range(a + 1, len(brackets) + 1)
                                if balanced(brackets[a:b])]
            length = max([entry[0] for entry in valid_substrings], default=0)
            expected = {"length": length,
                        "starts": sorted({a for size, a in valid_substrings if size == length})}
            self.assertEqual(json.loads(programming._SOLVERS["P06"](
                json.dumps({"text": brackets})
            )), expected)

            jobs = []
            for _job in range(rng.randint(0, 8)):
                start = rng.randint(-4, 12)
                jobs.append({"start": start, "end": start + rng.randint(1, 5),
                             "value": rng.randint(-3, 15),
                             "group": rng.choice(["a", "b", "c", "d"])})
            cooldown = rng.randint(0, 3)
            optimal = 0
            for subset_size in range(len(jobs) + 1):
                for subset in itertools.combinations(jobs, subset_size):
                    ordered = sorted(subset, key=lambda job: job["start"])
                    if len({job["group"] for job in ordered}) != len(ordered):
                        continue
                    if any(second["start"] < first["end"] + cooldown
                           for first, second in zip(ordered, ordered[1:])):
                        continue
                    optimal = max(optimal, sum(job["value"] for job in ordered))
            self.assertEqual(int(programming._SOLVERS["P15"](
                json.dumps({"jobs": jobs, "cooldown": cooldown})
            )), optimal)

    def test_fraction_parser_precedence_and_errors(self):
        known = {
            "-(-2)*3/4": "3/2",
            "1/3+1/6": "1/2",
            "1 - 2 - 3": "-4",
            "2/(3-3)": "DIV0",
            "(2+3)(4+5)": "ERROR",
            "1/0/0": "DIV0",
            "1 + * 2": "ERROR",
            "-(1+2)*-4": "12",
            "4/2/2": "1",
            "1/ (2+3": "ERROR",
        }
        for expr, expected in known.items():
            with self.subTest(expr=expr):
                self.assertEqual(
                    programming._SOLVERS["P20"](json.dumps({"expression": expr})), expected
                )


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


if __name__ == "__main__":
    unittest.main()
