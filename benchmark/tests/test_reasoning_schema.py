"""CPU-only output-contract regressions for R01..R20.

Only authored generator/reference content is used; no untrusted code is run.
"""

from __future__ import annotations

import json
from functools import lru_cache
import unittest

from backend.core.catalog import grade_case
from benchmark import reasoning


SEEDS = (*range(30), -17, 20261117)


@lru_cache(maxsize=None)
def _cached_cases(seed: int):
    """Build each costly expert instance once for independent schema checks."""
    return reasoning.generate(seed)


def _correct(case: dict) -> dict:
    return json.loads(reasoning.reference(case))


class ReasoningSchemaTests(unittest.TestCase):
    def test_all_references_score_one_and_version_3_0(self):
        for seed in SEEDS:
            cases = _cached_cases(seed)
            self.assertEqual([case["id"] for case in cases],
                             [f"R{number:02d}" for number in range(1, 21)])
            for case in cases:
                with self.subTest(seed=seed, task=case["id"]):
                    self.assertEqual(case["version"], "3.0")
                    self.assertIn('Return only valid JSON with the key "answer"',
                                  case["prompt"])
                    correct = reasoning.reference(case)
                    self.assertEqual(set(_correct(case)), {"answer"})
                    direct = reasoning.grade(case, correct)
                    self.assertEqual((direct["status"], direct["score"]),
                                     ("graded", 1.0))
                    catalog = grade_case(case, correct)
                    self.assertEqual((catalog["status"], catalog["score"]),
                                     ("graded", 1.0))
                    null = reasoning.grade(case, '{"answer":null}')
                    self.assertEqual((null["status"], null["score"]),
                                     ("graded", 0.0))

    def test_extra_root_keys_never_score_full(self):
        for seed in SEEDS:
            for case in _cached_cases(seed):
                with self.subTest(seed=seed, task=case["id"]):
                    correct = _correct(case)
                    for key in ("explanation", "extra", "_answer"):
                        altered = {**correct, key: "not requested"}
                        response = json.dumps(altered, ensure_ascii=False)
                        result = reasoning.grade(case, response)
                        self.assertEqual((result["status"], result["score"]),
                                         ("invalid", 0.0))
                    for invalid in ({}, {"explanation": "no answer"}):
                        result = reasoning.grade(case, json.dumps(invalid))
                        self.assertEqual((result["status"], result["score"]),
                                         ("invalid", 0.0))

    def test_nested_extra_keys_rejected_missing_keys_partial(self):
        tested = 0
        for seed in SEEDS:
            for case in _cached_cases(seed):
                expected = case["_answer"]
                if not isinstance(expected, dict):
                    continue
                tested += 1
                with self.subTest(seed=seed, task=case["id"]):
                    self.assertGreater(len(expected), 1)
                    altered = {**expected, "irrelevant_answer_field": "x"}
                    extra = reasoning.grade(
                        case, json.dumps({"answer": altered}, ensure_ascii=False))
                    self.assertEqual((extra["status"], extra["score"]),
                                     ("invalid", 0.0))

                    missing = dict(expected)
                    missing.pop(next(iter(expected)))
                    expected_partial = (len(expected) - 1) / len(expected)
                    for _ in range(2):
                        partial = reasoning.grade(
                            case, json.dumps({"answer": missing},
                                             ensure_ascii=False))
                        self.assertEqual(partial["status"], "graded")
                        self.assertEqual(partial["score"], expected_partial)
                        self.assertLess(partial["score"], 1.0)

                    empty = reasoning.grade(case, '{"answer":{}}')
                    self.assertEqual((empty["status"], empty["score"]),
                                     ("graded", 0.0))
        # v3 can increase the number of compositional multi-field answers;
        # require broad coverage rather than pinning the v1.3 count of 16.
        self.assertGreaterEqual(tested, len(SEEDS) * 16)

    def test_duplicate_json_keys_are_invalid_at_any_depth(self):
        for seed in SEEDS:
            for case in _cached_cases(seed):
                with self.subTest(seed=seed, task=case["id"]):
                    answer = json.dumps(case["_answer"], ensure_ascii=False)
                    duplicated_root = ('{"answer":' + answer +
                                       ',"answer":' + answer + '}')
                    responses = [duplicated_root]
                    responses.append('{"answer":' + answer +
                                     ',"\\u0061nswer":' + answer + '}')
                    if isinstance(case["_answer"], dict):
                        fields = list(case["_answer"].items())
                        body = ",".join(
                            json.dumps(key) + ":" + json.dumps(value, ensure_ascii=False)
                            for key, value in fields)
                        first_key, first_value = fields[0]
                        body += ("," + json.dumps(first_key) + ":" +
                                 json.dumps(first_value, ensure_ascii=False))
                        responses.append('{"answer":{' + body + '}}')
                    for response in responses:
                        result = reasoning.grade(case, response)
                        self.assertEqual((result["status"], result["score"]),
                                         ("invalid", 0.0))

    def test_nonfinite_and_invalid_json_are_rejected(self):
        bad_numbers = ("NaN", "Infinity", "-Infinity", "1e9999", "-1e9999")
        for seed in SEEDS:
            for case in _cached_cases(seed):
                with self.subTest(seed=seed, task=case["id"]):
                    for token in bad_numbers:
                        for response in (
                            '{"answer":' + token + '}',
                            '{"answer":{"nested":' + token + '}}',
                        ):
                            result = reasoning.grade(case, response)
                            self.assertEqual((result["status"], result["score"]),
                                             ("invalid", 0.0))
                    fenced = (chr(96) * 3 + "json\n" +
                              reasoning.reference(case) + "\n" + chr(96) * 3)
                    for response in ("", "[]", '{"answer":1} trailing', fenced):
                        result = reasoning.grade(case, response)
                        self.assertEqual((result["status"], result["score"]),
                                         ("invalid", 0.0))

    def test_type_exactness_and_deep_json_guard(self):
        cases = _cached_cases(100)
        integer_tasks = 0
        for case in cases:
            expected = case["_answer"]
            if type(expected) is int:
                integer_tasks += 1
                altered = reasoning.grade(
                    case, json.dumps({"answer": float(expected)}))
                self.assertEqual((altered["status"], altered["score"]),
                                 ("graded", 0.0))
                boolean = reasoning.grade(
                    case, json.dumps({"answer": bool(expected)}))
                self.assertEqual((boolean["status"], boolean["score"]),
                                 ("graded", 0.0))
            elif isinstance(expected, dict):
                for key, value in expected.items():
                    if type(value) is int:
                        altered = {**expected, key: True}
                        result = reasoning.grade(
                            case, json.dumps({"answer": altered}))
                        self.assertEqual(result["status"], "graded")
                        self.assertLess(result["score"], 1.0)
        self.assertGreater(integer_tasks, 0)

        # Prime handles the catalog's size/depth preflight. Direct grading
        # must also classify JSON decoder recursion as invalid, not a crash.
        deep = '{"answer":' + "[" * 5000 + "0" + "]" * 5000 + "}"
        for case in cases:
            with self.subTest(task=case["id"], deep_json=True):
                result = reasoning.grade(case, deep)
                self.assertEqual((result["status"], result["score"]),
                                 ("invalid", 0.0))

    def test_catalog_rejects_oversized_and_overdeep_responses(self):
        # Size/depth preflight belongs to prime's central catalog, not the
        # reasoning generator. Exercise the integration without changing it.
        huge = json.dumps({"answer": "x" * 1_048_576})
        deep = '{"answer":' + "[" * 300 + "0" + "]" * 300 + "}"
        for case in _cached_cases(0):
            with self.subTest(task=case["id"]):
                for response in (huge, deep):
                    result = grade_case(case, response)
                    self.assertEqual((result["status"], result["score"]),
                                     ("invalid", 0.0))

        # Brackets inside a quoted JSON string are not nesting.
        quoted_brackets = json.dumps({"answer": "[" * 300})
        result = grade_case(reasoning.generate(0)[2], quoted_brackets)
        self.assertEqual((result["status"], result["score"]),
                         ("graded", 0.0))


if __name__ == "__main__":
    unittest.main()
