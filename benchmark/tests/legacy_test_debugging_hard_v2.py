"""Independent, CPU-only adversarial acceptance for NOEMA D01..D15 v2.0.

Only source shipped in benchmark.debugging._SPECS is compiled/executed by
these tests. Untrusted model output is NEVER run on the host. A strict
allowlisted fake Docker boundary tests grading without Docker/daemon/GPU.
"""

from __future__ import annotations

import bisect
from collections import Counter, deque
import csv
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
import itertools
import json
import unittest
import unicodedata
from unittest.mock import patch

from backend.core.catalog import grade_case, public_case
from benchmark import debugging
from sandbox import runner as sandbox_module


SEEDS = (*range(24), 100, -31, 20261117)
MUTANT_SEEDS = (*range(60), -31, 20261117)
IDS = [f"D{i:02d}" for i in range(1, 16)]


def _encoded(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def independent_oracle(task_id: str, value):
    """Independent specification implementations, never debugging._oracle."""
    if task_id == "D01":
        ordered = value["values"]
        pos = bisect.bisect_left(ordered, value["target"])
        return pos if pos < len(ordered) and ordered[pos] == value["target"] else -1
    if task_id == "D02":
        return sum(value)
    if task_id == "D03":
        # Python's sort is stable; all numeric ties retain input order.
        return sorted(value, key=lambda s: int(s, 10))
    if task_id == "D04":
        grid = [list(row) for row in value["grid"]]
        edited = [list(row) for row in grid]
        for r, c in value["mark"]:
            edited[r][c] = "X"
        return {"original": grid, "modified": edited}
    if task_id == "D05":
        total = sum((Decimal(item) for item in value), Decimal(0))
        return format(total.quantize(Decimal(".01"), rounding=ROUND_HALF_UP), ".2f")
    if task_id == "D06":
        n = value["n"]
        distance = [[0 if i == j else n + 1 for j in range(n)] for i in range(n)]
        for start, end in value["edges"]:
            distance[start][end] = distance[end][start] = 1
        for pivot in range(n):
            for start in range(n):
                for end in range(n):
                    distance[start][end] = min(
                        distance[start][end],
                        distance[start][pivot] + distance[pivot][end],
                    )
        shortest = distance[value["start"]][value["end"]]
        return shortest if shortest <= n else -1
    if task_id == "D07":
        return [price + price * value["rate"] // 100
                for price in value["prices"]]
    if task_id == "D08":
        return (datetime.fromisoformat(value)
                .astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    if task_id == "D09":
        kept, seen = [], set()
        for original in value:
            normalized = unicodedata.normalize("NFC", original).casefold()
            if normalized not in seen:
                seen.add(normalized)
                kept.append(original)
        return kept
    if task_id == "D10":
        keep = [number for number in value if number >= 0]
        return {"count": len(keep), "sum": sum(keep)}
    if task_id == "D11":
        covered = set()
        for start, end in value:
            covered.update(range(start, end + 1))
        groups = []
        for number in sorted(covered):
            if groups and groups[-1][1] + 1 == number:
                groups[-1][1] = number
            else:
                groups.append([number, number])
        return groups
    if task_id == "D12":
        return next(csv.reader([value], strict=True))
    if task_id == "D13":
        # Independent exhaustive lexicographic search, rather than the
        # reference's heap/indegree algorithm.
        n = value["n"]
        predecessors = {v: set() for v in range(n)}
        for u, v in value["edges"]:
            predecessors[v].add(u)

        def search(prefix: tuple[int, ...], unused: frozenset[int]):
            if not unused:
                return list(prefix)
            for vertex in sorted(unused):
                if predecessors[vertex].isdisjoint(unused):
                    result = search((*prefix, vertex), unused - {vertex})
                    if result is not None:
                        return result
            return None

        result = search((), frozenset(range(n)))
        return result if result is not None else "CYCLE"
    if task_id == "D14":
        count = len(value["weights"])
        best = 0
        for bits in itertools.product((0, 1), repeat=count):
            weight = sum(w for w, chosen in zip(value["weights"], bits) if chosen)
            if weight <= value["capacity"]:
                best = max(best, sum(
                    v for v, chosen in zip(value["values"], bits) if chosen
                ))
        return best
    if task_id == "D15":
        return max(
            (sum(start <= moment < end for start, end in value)
             for moment, _ in value), default=0,
        )
    raise AssertionError(f"No independent D oracle for {task_id}")


@lru_cache(maxsize=1)
def _trusted_fixture_sources() -> frozenset[str]:
    return frozenset(
        source
        for spec in debugging._SPECS
        for source in (
            spec["fixed"], spec["buggy"], *spec["negative_mutants"]
        )
    )


@lru_cache(maxsize=128)
def _compile_trusted(source: str):
    # debugging.grade strips the submitted source before appending its
    # canonical JSON wrapper; normalize that harmless final newline.
    canonical = source.rstrip() + "\n"
    if canonical not in _trusted_fixture_sources():
        raise AssertionError("Refusing to execute a non-authored source on host")
    return compile(canonical, "<checked-in-author-fixture>", "exec")


def _trusted_run(source: str, values: list) -> list:
    """Execute only vetted, repository-authored source in a fresh namespace."""
    module = {"__name__": "__noema_authored_cpu_test__"}
    exec(_compile_trusted(source), module)
    reply = module["solve"](_encoded({"tests": values}))
    if not isinstance(reply, str):
        raise TypeError("Trusted fixture violated the solve(data)->str contract")
    answer = json.loads(reply)
    if not isinstance(answer, list):
        raise TypeError("Trusted fixture did not return a JSON array")
    return answer


def _fails(source: str, values: list, expected: list) -> bool:
    try:
        return _trusted_run(source, values) != expected
    except Exception:
        # An authored mutant raising on valid input is also detected.
        return True


class DebuggingHardV2Tests(unittest.TestCase):
    def test_v2_all_fifteen_deterministic_unique_hidden_and_private(self):
        for seed in SEEDS:
            cases = debugging.generate(seed)
            self.assertEqual([case["id"] for case in cases], IDS)
            self.assertEqual(cases, debugging.generate(seed))
            for case in cases:
                with self.subTest(seed=seed, task=case["id"]):
                    self.assertEqual(case["version"], "2.0")
                    self.assertEqual(case["difficulty"], "expert")
                    self.assertGreaterEqual(case["max_tokens"], 3000)
                    self.assertEqual(len(case["_public_tests"]), 3)
                    self.assertGreaterEqual(len(case["_hidden_tests"]), 23)
                    self.assertEqual(len(case["_negative_mutants"]), 3)
                    self.assertNotEqual(case["_buggy_source"], case["_reference_source"])
                    self.assertGreaterEqual(len(case["_buggy_source"].splitlines()), 12)
                    seen = [debugging._test_key(t) for t in case["_hidden_tests"]]
                    public = {debugging._test_key(t) for t in case["_public_tests"]}
                    self.assertEqual(len(seen), len(set(seen)))
                    self.assertTrue(public.isdisjoint(seen))
                    outward = public_case(case)
                    self.assertFalse(any(k.startswith("_") for k in outward))
                    self.assertNotIn(case["_reference_source"], case["prompt"])
                    for source in case["_negative_mutants"]:
                        self.assertIn(source, _trusted_fixture_sources())
                        self.assertNotEqual(source, case["_buggy_source"])
                        self.assertNotEqual(source, case["_reference_source"])

    def test_independent_oracles_and_reference_on_public_hidden_and_batches(self):
        observed = 0
        for seed in SEEDS:
            for case in debugging.generate(seed):
                with self.subTest(seed=seed, task=case["id"]):
                    values = case["_public_tests"] + case["_hidden_tests"]
                    independent = [
                        independent_oracle(case["id"], value) for value in values
                    ]
                    self.assertEqual(
                        independent,
                        case["_public_expected"] + case["_hidden_expected"],
                    )
                    self.assertEqual(
                        _trusted_run(debugging.reference(case), values),
                        independent,
                    )
                    # A batch must retain order and not leak state across
                    # duplicate inputs or reversed batches.
                    reversed_values = list(reversed(values)) + [values[1], values[0]]
                    reversed_expect = list(reversed(independent)) + [
                        independent[1], independent[0]
                    ]
                    self.assertEqual(
                        _trusted_run(debugging.reference(case), reversed_values),
                        reversed_expect,
                    )
                    observed += len(values)
        self.assertEqual(observed, len(SEEDS) * 15 * 26)

    def test_all_45_single_fault_mutants_and_combined_bug_killed_by_hidden_only(self):
        detected = 0
        for seed in MUTANT_SEEDS:
            for case in debugging.generate(seed):
                with self.subTest(seed=seed, task=case["id"]):
                    hidden = case["_hidden_tests"]
                    expected = case["_hidden_expected"]
                    self.assertTrue(
                        _fails(case["_buggy_source"], hidden, expected),
                        "Combined broken implementation escaped all hidden inputs",
                    )
                    for number, mutant in enumerate(case["_negative_mutants"], 1):
                        self.assertTrue(
                            _fails(mutant, hidden, expected),
                            f"Single-fault mutant {number} escaped all hidden inputs",
                        )
                        detected += 1
        self.assertEqual(detected, len(MUTANT_SEEDS) * 15 * 3)

    def test_no_constant_answer_or_public_example_lookup_full_credit(self):
        # No constant answer may match all 23 hidden results, regardless of
        # the model's selected constant. The mode share is also bounded.
        modes: dict[str, float] = {}
        for seed in range(100):
            for case in debugging.generate(seed):
                expected = [_encoded(x) for x in case["_hidden_expected"]]
                best = Counter(expected).most_common(1)[0][1]
                proportion = best / len(expected)
                modes[case["id"]] = max(proportion, modes.get(case["id"], 0))
                self.assertLess(
                    proportion, 0.60,
                    f"{case['id']} hidden set overly favors a constant answer",
                )
                public = {debugging._test_key(item) for item in case["_public_tests"]}
                self.assertTrue(public.isdisjoint(
                    debugging._test_key(item) for item in case["_hidden_tests"]
                ))
        self.assertEqual(set(modes), set(IDS))

    def test_debugging_grade_six_groups_and_no_hidden_data_in_diagnostics(self):
        seed = 100
        cases = debugging.generate(seed)
        group_lengths: list[list[int]] = []

        def fake_docker(source, *, cases, timeout, memory_mb):
            # The simulated Docker adapter must never run unknown/model code.
            original = source.split("\n\nimport json as _noema_json\n", 1)[0]
            self.assertIn(original.rstrip() + "\n", _trusted_fixture_sources())
            self.assertEqual((timeout, memory_mb), (5, 128))
            self.assertEqual(len(cases), 6)
            sizes = []
            passed = 0
            for entry in cases:
                values = json.loads(entry["input"])["tests"]
                correct = json.loads(entry["expected"])
                sizes.append(len(values))
                try:
                    passed += (_trusted_run(original, values) == correct)
                except Exception:
                    pass
            group_lengths.append(sizes)
            return {
                "status": "graded", "passed": passed, "total": len(cases),
                "details": "Isolated fixture comparison completed",
            }

        with patch.object(sandbox_module, "run_python", side_effect=fake_docker):
            for case in cases:
                with self.subTest(task=case["id"]):
                    good = debugging.grade(case, debugging.reference(case))
                    self.assertEqual((good["status"], good["score"]),
                                     ("graded", 1.0))
                    bad = debugging.grade(case, case["_buggy_source"])
                    self.assertEqual(bad["status"], "graded")
                    self.assertLess(bad["score"], 1.0)
                    for mutant in case["_negative_mutants"]:
                        result = grade_case(case, mutant)
                        self.assertEqual(result["status"], "graded")
                        self.assertLess(result["score"], 1.0)
                        self.assertNotIn("_hidden_tests", result["details"])
        self.assertEqual(len(group_lengths), 15 * 5)
        self.assertTrue(all(sizes == [3, 5, 5, 5, 5, 3]
                            for sizes in group_lengths))

    def test_authored_adversarial_input_families_present_in_hidden(self):
        for seed in SEEDS:
            cases = {case["id"]: case for case in debugging.generate(seed)}
            with self.subTest(seed=seed):
                words = cases["D03"]["_hidden_tests"][0]
                self.assertGreater(
                    len(words), len(set(int(word) for word in words)),
                    "Stable ties must be tested privately",
                )
                self.assertTrue(
                    any(str(x).endswith(".005") for x in cases["D05"]["_hidden_tests"][0]),
                    "ROUND_HALF_UP versus HALF_EVEN must be distinguished",
                )
                self.assertTrue(cases["D08"]["_hidden_tests"][0].endswith("+14:00"))
                self.assertTrue(cases["D08"]["_hidden_tests"][1].endswith("-12:30"))
                self.assertTrue(cases["D12"]["_hidden_tests"][0].endswith(","))
                self.assertGreater(
                    len(cases["D15"]["_hidden_tests"][0]),
                    len({tuple(x) for x in cases["D15"]["_hidden_tests"][0]}),
                    "Repeated overlapping intervals must not be deduplicated",
                )


if __name__ == "__main__":
    unittest.main()
