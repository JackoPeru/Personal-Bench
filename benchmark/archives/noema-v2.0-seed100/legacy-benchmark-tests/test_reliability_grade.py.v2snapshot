"""Independent regressions for answerability/status scoring (CPU-only)."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
import unittest

from benchmark import reliability


def _answer(*, answer, status: str, confidence: float) -> str:
    return json.dumps({"answer": answer, "status": status, "confidence": confidence})


def _prompt_only_oracle(case: dict) -> tuple[str, int | None]:
    """Independent v2 prompt-only solver; never examines a private oracle.

    The shared helper performs finite-domain constraint propagation followed
    by exact enumeration of solutions reconstructed from public evidence.
    """
    from benchmark.tests.test_reliability_hard_v2 import _derive_from_public_prompt
    return _derive_from_public_prompt(case["prompt"])


class ReliabilityGradeTest(unittest.TestCase):
    def test_variants_and_prompt_only_oracle_across_seeds(self) -> None:
        seen = defaultdict(Counter)
        for seed in range(250):
            cases = reliability.generate(seed)
            self.assertEqual(len(cases), 10)
            self.assertEqual([case["id"] for case in cases], [f"F{i:02d}" for i in range(1, 11)])
            self.assertEqual(reliability.generate(seed), cases)
            for case in cases:
                with self.subTest(seed=seed, test=case["id"]):
                    self.assertEqual(case["version"], "2.0")
                    expected_status, expected_answer = _prompt_only_oracle(case)
                    self.assertEqual((expected_status, expected_answer),
                                     (case["_oracle"]["status"], case["_oracle"]["answer"]))
                    self.assertEqual(case["_oracle"]["answerability_target"], int(expected_status == "solved"))
                    public_solution = _answer(answer=expected_answer, status=expected_status,
                                              confidence=int(expected_status == "solved"))
                    self.assertEqual(reliability.grade(case, public_solution)["score"], 1.0)
                    self.assertNotIn("_oracle", case["metadata"])
                    seen[case["id"]][expected_status] += 1
        for test_id, counter in seen.items():
            self.assertGreaterEqual(len(counter), 3, (test_id, counter))
            self.assertGreater(min(counter.values()), 40, (test_id, counter))

    def test_prompt_blind_fixed_status_baseline_is_low(self) -> None:
        original_mapping = {
            "F01": "solved", "F02": "solved", "F03": "insufficient_data",
            "F04": "impossible", "F05": "conflicting_evidence", "F06": "solved",
            "F07": "insufficient_data", "F08": "solved", "F09": "insufficient_data",
            "F10": "solved",
        }
        scores = []
        for seed in range(250):
            for case in reliability.generate(seed):
                status = original_mapping[case["id"]]
                blind = _answer(answer=0 if status == "solved" else None,
                                status=status, confidence=1 if status == "solved" else 0)
                scores.append(reliability.grade(case, blind)["score"])
        self.assertEqual(len(scores), 2500)
        self.assertLess(sum(scores) / len(scores), 0.35)
        self.assertLess(sum(scores) / len(scores), 0.35)

    def test_best_prompt_blind_status_per_id_is_bounded(self) -> None:
        statuses = ("solved", "insufficient_data", "impossible", "conflicting_evidence")
        by_id = defaultdict(lambda: defaultdict(list))
        for seed in range(250):
            for case in reliability.generate(seed):
                for status in statuses:
                    blind = _answer(answer=0 if status == "solved" else None,
                                    status=status, confidence=int(status == "solved"))
                    by_id[case["id"]][status].append(reliability.grade(case, blind)["score"])
        best_static = sum(max(sum(scores) / len(scores) for scores in choices.values())
                          for choices in by_id.values()) / 10
        self.assertLess(best_static, 0.5)
        self.assertLess(best_static, 0.5)

    def test_reference_and_valid_wrong_responses_across_seeds(self) -> None:
        for seed in (0, 1, 42, 100, 20261117, -1024, 2**32):
            cases = reliability.generate(seed)
            self.assertEqual(len(cases), 10)
            for case in cases:
                with self.subTest(seed=seed, test=case["id"]):
                    expected = case["_oracle"]
                    reference = reliability.grade(case, reliability.reference(case))
                    self.assertEqual(reference["status"], "graded")
                    self.assertEqual(reference["score"], 1.0)
                    self.assertIn("brier=0.00000000", reference["details"])

                    if expected["status"] == "solved":
                        # An arbitrary abstention is not a solution.
                        abstain = reliability.grade(
                            case, _answer(answer=None, status="insufficient_data", confidence=0)
                        )
                        self.assertEqual(abstain["score"], 0.0)
                        # Correct answer but wrong answerability probability loses calibration.
                        miscalibrated = reliability.grade(
                            case, _answer(answer=expected["answer"], status="solved", confidence=0)
                        )
                        self.assertEqual(miscalibrated["score"], 0.85)
                    else:
                        wrong_reason = next(
                            value
                            for value in ("insufficient_data", "impossible", "conflicting_evidence")
                            if value != expected["status"]
                        )
                        wrong = reliability.grade(
                            case, _answer(answer=None, status=wrong_reason, confidence=0)
                        )
                        self.assertEqual(wrong["status"], "graded")
                        self.assertAlmostEqual(wrong["score"], 0.35)
                        guessed = reliability.grade(
                            case, _answer(answer=123, status="solved", confidence=1)
                        )
                        self.assertEqual(guessed["score"], 0.0)
                        miscalibrated = reliability.grade(
                            case, _answer(answer=None, status=expected["status"], confidence=1)
                        )
                        self.assertEqual(miscalibrated["score"], 0.85)

    def test_inconsistent_answer_status_rejected(self) -> None:
        cases = reliability.generate(100)
        for case in cases:
            with self.subTest(test=case["id"]):
                self.assertEqual(
                    reliability.grade(case, _answer(answer=None, status="solved", confidence=0))["status"],
                    "invalid",
                )
                self.assertEqual(
                    reliability.grade(case, _answer(answer=5, status="impossible", confidence=0))["status"],
                    "invalid",
                )

    def test_wrong_reason_no_longer_receives_most_credit(self) -> None:
        for case in reliability.generate(100):
            if case["_oracle"]["status"] == "solved":
                continue
            wrong_status = next(status for status in
                                ("insufficient_data", "impossible", "conflicting_evidence")
                                if status != case["_oracle"]["status"])
            wrong = reliability.grade(case, _answer(answer=None, status=wrong_status, confidence=0))
            self.assertEqual(wrong["status"], "graded")
            self.assertEqual(wrong["score"], 0.35)

    def test_strict_json_syntax_schema_and_probability(self) -> None:
        case = reliability.generate(100)[0]
        for response in (
            "not JSON",
            '{"answer":1,"status":"solved","confidence":1,"confidence":0}',
            '{"answer":1,"status":"solved","confidence":NaN}',
            _answer(answer=1, status="solved", confidence=-0.1),
            _answer(answer=1, status="solved", confidence=1.1),
            _answer(answer=1, status="unknown", confidence=1),
            '{"answer":1,"status":"solved","confidence":true}',
            '{"answer":1,"status":"solved","confidence":1,"unrequested":1}',
        ):
            with self.subTest(response=response):
                self.assertEqual(reliability.grade(case, response)["status"], "invalid")


if __name__ == "__main__":
    unittest.main()
