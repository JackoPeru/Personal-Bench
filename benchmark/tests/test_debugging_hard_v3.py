"""CPU-only v3 debugging acceptance against trusted repository-authored sources.

Never execute a candidate/model submission on the host. The mock Docker runner
accepts only checked-in trusted reference, deliberately broken and mutant code.
"""

from __future__ import annotations

import collections
import json
import unittest
from unittest.mock import patch

from benchmark import debugging
from backend.core.catalog import public_case
from sandbox import runner as sandbox_runner


SEEDS = (0, 42, 100, 2027, 99173)
IDS = [f"D{i:02d}" for i in range(1, 16)]


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _trusted_sources():
    return frozenset(
        source for spec in debugging._SPECS
        for source in (spec["fixed"], spec["buggy"], *spec["negative_mutants"])
    )


TRUSTED = _trusted_sources()


def _trusted_execute(source: str, values):
    canonical = source.rstrip() + "\n"
    if canonical not in TRUSTED:
        raise AssertionError("Untrusted source must never run on the host")
    namespace = {"__name__": "_authored_debugging_v3_fixture_"}
    exec(compile(canonical, "<authored-debugging-v3-fixture>", "exec"), namespace)
    return json.loads(namespace["solve"](_json({"tests": values})))


def _fails(source, values, expected):
    try:
        return _trusted_execute(source, values) != expected
    except Exception:
        return True


class DebuggingHardV3(unittest.TestCase):
    def test_specs_private_and_deterministic_for_all_required_seeds(self):
        for seed in SEEDS:
            batch = debugging.generate(seed)
            self.assertEqual(batch, debugging.generate(seed))
            self.assertEqual([c["id"] for c in batch], IDS)
            for case in batch:
                with self.subTest(seed=seed, task=case["id"]):
                    self.assertEqual(case["version"], "4.0")
                    self.assertEqual(case["timeout"], 600)
                    self.assertEqual(case["difficulty"], "expert")
                    self.assertEqual(case["metadata"]["hidden_regressions"], 23)
                    self.assertEqual(case["metadata"]["answer_contract"],
                                     "complete_python_source_solve")
                    self.assertEqual(len(case["_public_tests"]), 3)
                    self.assertEqual(len(case["_hidden_tests"]), 23)
                    self.assertEqual(len(case["_negative_mutants"]), 3)
                    self.assertGreaterEqual(case["max_tokens"], 5000)
                    self.assertNotEqual(case["_buggy_source"], debugging.reference(case))
                    self.assertNotIn(debugging.reference(case), case["prompt"])
                    outward = public_case(case)
                    self.assertFalse(any(key.startswith("_") for key in outward))
                    keys = [debugging._test_key(v) for v in case["_hidden_tests"]]
                    public = {debugging._test_key(v) for v in case["_public_tests"]}
                    self.assertEqual(len(keys), len(set(keys)))
                    self.assertFalse(public.intersection(keys))
                    for code in (case["_buggy_source"], debugging.reference(case),
                                 *case["_negative_mutants"]):
                        self.assertIn(code, TRUSTED)

    def test_independent_expected_vs_reference_and_batch_reordering(self):
        observed = 0
        for seed in SEEDS:
            for case in debugging.generate(seed):
                with self.subTest(seed=seed, task=case["id"]):
                    values = case["_public_tests"] + case["_hidden_tests"]
                    expected = [debugging._v4_oracle(case["id"], value)
                                for value in values]
                    self.assertEqual(expected, case["_public_expected"] +
                                     case["_hidden_expected"])
                    actual = _trusted_execute(debugging.reference(case), values)
                    self.assertEqual(actual, expected)
                    # Identical and reversed entries do not share mutable state.
                    rearranged = values[::-1] + [values[0], values[-1]]
                    answers = expected[::-1] + [expected[0], expected[-1]]
                    self.assertEqual(
                        _trusted_execute(debugging.reference(case), rearranged),
                        answers,
                    )
                    observed += len(values)
        self.assertEqual(observed, len(SEEDS) * len(IDS) * 26)

    def test_all_45_single_fault_mutants_and_combined_bug_fail_hidden_only(self):
        killed = 0
        for seed in SEEDS:
            for case in debugging.generate(seed):
                with self.subTest(seed=seed, task=case["id"]):
                    tests, expected = case["_hidden_tests"], case["_hidden_expected"]
                    self.assertTrue(_fails(case["_buggy_source"], tests, expected),
                                    "The combined bug escaped private regressions")
                    for i, mutant in enumerate(case["_negative_mutants"], 1):
                        self.assertTrue(_fails(mutant, tests, expected),
                                        f"Single-fault mutant {i} escaped")
                        killed += 1
        self.assertEqual(killed, len(SEEDS) * len(IDS) * 3)

    def test_hidden_outputs_do_not_collapse_to_constant_answer(self):
        for seed in SEEDS:
            for case in debugging.generate(seed):
                answers = [_json(v) for v in case["_hidden_expected"]]
                mode = collections.Counter(answers).most_common(1)[0][1]
                self.assertLess(mode / len(answers), 0.65, (seed, case["id"]))

    def test_representative_adversarial_families_present(self):
        for seed in SEEDS:
            cases = {case["id"]: case for case in debugging.generate(seed)}
            self.assertTrue(any(x["op"] == "remove"
                                for x in cases["D01"]["_hidden_tests"][0]["operations"]))
            self.assertTrue(any(x["op"] == "rollback"
                                for x in cases["D02"]["_hidden_tests"][0]["operations"]))
            self.assertTrue(any(offset != 0 for offset in
                                cases["D03"]["_hidden_tests"][0]["offsets"]))
            self.assertTrue(any(x["op"] == "flip"
                                for x in cases["D04"]["_hidden_tests"][0]["operations"]))
            self.assertTrue(any(x["seconds"] > 0
                                for x in cases["D08"]["_hidden_tests"][0]["windows"]))
            self.assertTrue(any(len(chunk) < 5
                                for chunk in cases["D12"]["_hidden_tests"][0]["chunks"]))
            self.assertIn("Straße", "".join(
                cases["D12"]["_hidden_tests"][0]["chunks"]))
            self.assertIn("STRASSE", "".join(
                cases["D12"]["_hidden_tests"][0]["chunks"]))
            self.assertTrue(any(item["requires"] for test in
                                cases["D14"]["_hidden_tests"] for item in test["items"]))
            self.assertTrue(any(x["op"] == "remove"
                                for x in cases["D15"]["_hidden_tests"][0]["operations"]))

    def test_grader_sandbox_isolation_and_hidden_grouping(self):
        seed = 100
        groups_seen = []

        def authored_fake_docker(code, *, cases, timeout, memory_mb):
            original = code.split("\n\nimport json as _noema_json\n", 1)[0]
            self.assertIn(original.rstrip() + "\n", TRUSTED)
            self.assertEqual((timeout, memory_mb), (8, 128))
            self.assertEqual(len(cases), 6)
            groups_seen.append([len(json.loads(row["input"])["tests"])
                                for row in cases])
            passed = 0
            for row in cases:
                try:
                    passed += _trusted_execute(original, json.loads(
                        row["input"])["tests"]) == json.loads(row["expected"])
                except Exception:
                    pass
            return {"status": "graded", "total": len(cases), "passed": passed,
                    "details": "trusted sandbox fixture"}

        with patch.object(sandbox_runner, "run_python",
                          side_effect=authored_fake_docker):
            for case in debugging.generate(seed):
                with self.subTest(task=case["id"]):
                    accepted = debugging.grade(case, debugging.reference(case))
                    self.assertEqual((accepted["status"], accepted["score"]),
                                     ("graded", 1.0))
                    for source in (case["_buggy_source"], *case["_negative_mutants"]):
                        rejected = debugging.grade(case, source)
                        self.assertEqual(rejected["status"], "graded")
                        self.assertLess(rejected["score"], 1.0)
                        self.assertNotIn("_hidden", rejected["details"])
        self.assertEqual(len(groups_seen), len(IDS) * 5)
        self.assertTrue(all(sizes == [3, 5, 5, 5, 5, 3]
                            for sizes in groups_seen))

    def test_invalid_submissions_never_reach_execution_boundary(self):
        case = debugging.generate(100)[0]
        malformed = [
            None, "", 123, "def solve(",
            "def solve(data): return 0\nreturn 1",
            "def solve(data): return 'OK'\n#" + "a" * 65536,
            "def solve(data): return 'OK'\n#" + "\u00e9" * 33000,
            "def solve(data): return '\ud800'",
        ]
        with patch.object(sandbox_runner, "run_python",
                          side_effect=AssertionError("must not run")) as boundary:
            for submission in malformed:
                with self.subTest(kind=str(type(submission)),
                                  size=len(str(submission))):
                    result = debugging.grade(case, submission)
                    self.assertEqual((result["status"], result["score"]),
                                     ("invalid", 0.0))
            boundary.assert_not_called()


if __name__ == "__main__":
    unittest.main()
