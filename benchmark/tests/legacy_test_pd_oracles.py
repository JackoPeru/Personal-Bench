"""Independent, CPU-only P01..P20/D01..D15 oracle acceptance tests.

Only authored benchmark reference and deliberately broken fixture code is
executed in the test interpreter. Never execute model output on the host.
The mock Docker bridge has a strict allowlist of those trusted sources.
"""

from __future__ import annotations

import ast
import bisect
from collections import Counter, deque
import csv
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from functools import lru_cache
import itertools
import json
import random
import re
import unittest
import unicodedata
from unittest.mock import patch

from backend.core.catalog import grade_case, public_case
from benchmark import debugging, programming
from sandbox import runner as sandbox_runner


SEEDS = (0, 1, 17, 100, 20261117, -31)


def compact(value: object) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def independent_topological(vertices, edges):
    """Exhaustive lexicographic DFS; detects cycles by exhausting choices."""
    before = {(a, b) for a, b in edges}
    vertices = tuple(sorted(vertices))

    def search(prefix, remaining):
        if not remaining:
            return list(prefix)
        for vertex in remaining:
            if any(b == vertex and a in remaining for a, b in before):
                continue
            found = search((*prefix, vertex), tuple(v for v in remaining if v != vertex))
            if found is not None:
                return found
        return None

    return search((), vertices)


def independent_programming(task_id: str, value: dict) -> str:
    """Independent specifications, not calls into programming._pXX."""
    if task_id == "P01":
        return str(sum(abs(n) * (-1 if i & 1 else 1)
                       for i, n in enumerate(value["numbers"])) % 97)
    if task_id == "P02":
        covered = set()
        for start, stop in value["segments"]:
            covered.update(range(min(start, stop), max(start, stop) + 1))
        return str(len(covered))
    if task_id == "P03":
        tokens = value["tokens"]
        counts = Counter(tokens)
        ordered = sorted(counts, key=lambda s: (-counts[s], tokens.index(s)))
        return compact(ordered[:max(0, value["k"])])
    if task_id == "P04":
        grid = value["grid"]
        start = tuple(value["start"])
        target = tuple(value["target"])
        rows, cols = len(grid), len(grid[0]) if grid else 0

        def valid(loc):
            r, c = loc
            return 0 <= r < rows and 0 <= c < cols and grid[r][c] == "."

        if not valid(start) or not valid(target):
            return "-1"
        reached = {start}
        frontier = {start}
        distance = 0
        while frontier:
            if target in frontier:
                return str(distance)
            neighbors = {(r + dr, c + dc) for r, c in frontier
                         for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0))}
            frontier = {xy for xy in neighbors if valid(xy)} - reached
            reached.update(frontier)
            distance += 1
        return "-1"
    if task_id == "P05":
        a, b = value["a"], value["b"]
        table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
        for i in range(len(a) + 1):
            table[i][0] = i
        for j in range(len(b) + 1):
            table[0][j] = j
        for i in range(1, len(a) + 1):
            for j in range(1, len(b) + 1):
                table[i][j] = min(table[i - 1][j] + 1,
                                  table[i][j - 1] + 1,
                                  table[i - 1][j - 1] + int(a[i - 1] != b[j - 1]))
        return str(table[-1][-1])
    if task_id == "P06":
        text = value["text"]
        longest = 0
        for i in range(len(text)):
            balance = 0
            for j in range(i, len(text)):
                balance += 1 if text[j] == "(" else -1
                if balance < 0:
                    break
                if balance == 0:
                    longest = max(longest, j - i + 1)
        return str(longest)
    if task_id == "P07":
        order = independent_topological(value["vertices"], value["edges"])
        return compact(order) if order is not None else "CYCLE"
    if task_id == "P08":
        return compact([[ch, sum(1 for _ in group)]
                        for ch, group in itertools.groupby(value["text"])])
    if task_id == "P09":
        n = value["number"]
        bits = []
        while n:
            bit = n & 1
            bits.append(str(bit))
            n = (bit - n) // 2
        return "".join(reversed(bits)) if bits else "0"
    if task_id == "P10":
        coins = tuple(sorted(set(value["coins"])))

        @lru_cache(None)
        def best(amount):
            if amount == 0:
                return 0
            candidates = [best(amount - coin) for coin in coins if coin <= amount]
            valid = [result for result in candidates if result >= 0]
            return 1 + min(valid) if valid else -1

        return str(best(value["amount"]))
    if task_id == "P11":
        matrix = value["matrix"]
        if not matrix or not matrix[0]:
            return "[]"
        rows, cols = len(matrix), len(matrix[0])
        return compact([[matrix[rows - r - 1][c] for r in range(rows)]
                        for c in range(cols)])
    if task_id == "P12":
        numbers, width = value["numbers"], value["window"]
        return compact([max(numbers[i:i + width])
                        for i in range(len(numbers) - width + 1)]
                       if 1 <= width <= len(numbers) else [])
    if task_id == "P13":
        result = []
        for atom in value["path"].split("/"):
            if atom == "..":
                result = result[:-1]
            elif atom not in ("", "."):
                result.append(atom)
        return "/" + "/".join(result)
    if task_id == "P14":
        fragments = value["fragments"]
        seqs = range(value["start"], value["start"] + value["count"])
        missing = [i for i in seqs if not any(f["seq"] == i for f in fragments)]
        if missing:
            message = None
        else:
            message = "".join(next(f["payload"] for f in fragments if f["seq"] == i)
                              for i in seqs)
        return compact({"message": message, "missing": missing})
    if task_id == "P15":
        jobs = sorted(value["jobs"], key=lambda job: job["start"])

        @lru_cache(None)
        def best(i, available_at):
            if i >= len(jobs):
                return 0
            skip = best(i + 1, available_at)
            job = jobs[i]
            take = (job["value"] + best(i + 1, job["end"])
                    if job["start"] >= available_at else -10**9)
            return max(skip, take)

        return str(best(0, -10**30))
    if task_id == "P16":
        checksum = 0
        for byte in bytes.fromhex(value["hex"]):
            checksum = (((checksum * 2) & 255) | (checksum >> 7)) ^ byte
        return format(checksum, "02X")
    if task_id == "P17":
        parent = value["parent"]
        answers = []
        for u, v in value["queries"]:
            ancestors = []
            while u != -1:
                ancestors.append(u)
                u = parent[u]
            while v not in ancestors:
                v = parent[v]
            answers.append(v)
        return compact(answers)
    if task_id == "P18":
        text = value["text"]

        @lru_cache(None)
        def min_parts(i):
            if i == len(text):
                return 0
            return min(1 + min_parts(j) for j in range(i + 1, len(text) + 1)
                       if text[i:j] == text[i:j][::-1])

        return str(max(0, min_parts(0) - 1))
    if task_id == "P19":
        line = value["line"]
        finished = []
        current = []
        open_quote = False
        escaped = False
        in_token = False
        for ch in line:
            if escaped:
                current.append(ch)
                escaped = False
                in_token = True
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                open_quote = not open_quote
                in_token = True
            elif ch in " \t" and not open_quote:
                if in_token:
                    finished.append("".join(current))
                    current = []
                    in_token = False
            else:
                current.append(ch)
                in_token = True
        if escaped or open_quote:
            return "ERROR"
        if in_token:
            finished.append("".join(current))
        return compact(finished)
    if task_id == "P20":
        # Independent validation via Python expression AST. Generated operands
        # are small integers; Python AST is only used for parsing test data.
        try:
            tree = ast.parse(value["expression"].strip(), mode="eval")

            def arithmetic(node):
                if isinstance(node, ast.Expression):
                    return arithmetic(node.body)
                if isinstance(node, ast.Constant) and type(node.value) is int:
                    return Fraction(node.value)
                if isinstance(node, ast.UnaryOp):
                    n = arithmetic(node.operand)
                    if isinstance(node.op, ast.UAdd):
                        return n
                    if isinstance(node.op, ast.USub):
                        return -n
                if isinstance(node, ast.BinOp):
                    a, b = arithmetic(node.left), arithmetic(node.right)
                    if isinstance(node.op, ast.Add):
                        return a + b
                    if isinstance(node.op, ast.Sub):
                        return a - b
                    if isinstance(node.op, ast.Mult):
                        return a * b
                    if isinstance(node.op, ast.Div):
                        return a / b
                raise ValueError("unsupported arithmetic")

            return str(arithmetic(tree))
        except ZeroDivisionError:
            return "DIV0"
        except (SyntaxError, ValueError, RecursionError):
            return "ERROR"
    raise AssertionError(f"No independent P oracle: {task_id}")


def independent_debugging(task_id: str, value):
    """Separate D oracles; input and output are one entry, not a batch."""
    if task_id == "D01":
        values = value["values"]
        i = bisect.bisect_left(values, value["target"])
        return i if i < len(values) and values[i] == value["target"] else -1
    if task_id == "D02":
        return sum(value)
    if task_id == "D03":
        return sorted(value, key=lambda text: int(text, 10))
    if task_id == "D04":
        original = [list(row) for row in value["grid"]]
        modified = [list(row) for row in value["grid"]]
        for r, c in value["mark"]:
            modified[r][c] = "X"
        return {"original": original, "modified": modified}
    if task_id == "D05":
        amount = sum((Decimal(x) for x in value), Decimal("0"))
        return str(amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    if task_id == "D06":
        n = value["n"]
        distance = [[0 if i == j else n + 1 for j in range(n)] for i in range(n)]
        for u, v in value["edges"]:
            distance[u][v] = distance[v][u] = 1
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    distance[i][j] = min(distance[i][j], distance[i][k] + distance[k][j])
        result = distance[value["start"]][value["end"]]
        return -1 if result > n else result
    if task_id == "D07":
        return [price + (price * value["rate"]) // 100 for price in value["prices"]]
    if task_id == "D08":
        return (datetime.fromisoformat(value).astimezone(timezone.utc)
                .strftime("%Y-%m-%dT%H:%M:%SZ"))
    if task_id == "D09":
        result, seen = [], set()
        for entry in value:
            normalized = unicodedata.normalize("NFC", entry).casefold()
            if normalized not in seen:
                seen.add(normalized)
                result.append(entry)
        return result
    if task_id == "D10":
        filtered = tuple(i for i in value if i >= 0)
        return {"count": len(filtered), "sum": sum(filtered)}
    if task_id == "D11":
        covered = set()
        for start, stop in value:
            covered.update(range(start, stop + 1))
        output = []
        for number in sorted(covered):
            if output and number == output[-1][1] + 1:
                output[-1][1] = number
            else:
                output.append([number, number])
        return output
    if task_id == "D12":
        return next(csv.reader([value], strict=True))
    if task_id == "D13":
        result = independent_topological(range(value["n"]), value["edges"])
        return result if result is not None else "CYCLE"
    if task_id == "D14":
        pairs = list(zip(value["weights"], value["values"]))
        return max((sum(v for w, v in chosen) for bits in itertools.product((0, 1), repeat=len(pairs))
                    for chosen in [[pair for bit, pair in zip(bits, pairs) if bit]]
                    if sum(w for w, v in chosen) <= value["capacity"]), default=0)
    if task_id == "D15":
        return max((sum(start <= moment < end for start, end in value)
                    for moment, _ in value), default=0)
    raise AssertionError(f"No independent D oracle: {task_id}")


def trusted_solve(source: str):
    """Execute *only* repository-authored reference/bug fixture source."""
    namespace = {"__name__": "__authored_reference__"}
    exec(compile(source, "<repository-authored-fixture>", "exec"), namespace)
    return namespace["solve"]


class PAndDOracleTests(unittest.TestCase):
    def test_p_v20_public_hidden_unique_reproducible_and_trusted_references(self):
        """New 12-case private contracts, with independent P checks in hard-v2 tests.

        Only author-controlled reference implementations are executed; generated
        model submissions never run on the Windows host.
        """
        from benchmark.tests.test_programming_hard_v2 import independent_weighted_grid

        for seed in SEEDS:
            cases = programming.generate(seed)
            self.assertEqual([case["id"] for case in cases],
                             [f"P{i:02d}" for i in range(1, 21)])
            self.assertEqual(cases, programming.generate(seed))
            for case in cases:
                with self.subTest(seed=seed, id=case["id"]):
                    self.assertEqual(case["version"], "2.0")
                    public = case["metadata"]["public_examples"]
                    hidden = case["_tests"]
                    self.assertEqual((len(public), len(hidden)), (2, 12))
                    self.assertEqual(case["metadata"]["hidden_test_count"], 12)
                    keys = [entry["input"] for entry in hidden]
                    self.assertEqual(len(keys), len(set(keys)))
                    self.assertFalse(set(keys).intersection(
                        entry["input"] for entry in public))
                    visible = public_case(case)
                    self.assertNotIn("_tests", visible)
                    self.assertNotIn("_oracle", visible)
                    self.assertNotIn("_memory_mb", visible)
                    source = programming.reference(case)
                    solve = trusted_solve(source)
                    for row in public:
                        self.assertEqual(solve(row["input"]), row["output"])
                    for row in hidden:
                        actual = solve(row["input"])
                        self.assertEqual(actual, row["expected"])
                        if case["id"] == "P04":
                            self.assertEqual(int(row["expected"]),
                                independent_weighted_grid(json.loads(row["input"])))
                        self.assertNotEqual(actual, "NOEMA_DELIBERATELY_WRONG")

    def test_d_public_hidden_unique_reproducible_and_independent(self):
        for seed in SEEDS:
            cases = debugging.generate(seed)
            self.assertEqual([case["id"] for case in cases],
                             [f"D{i:02}" for i in range(1, 16)])
            self.assertEqual(cases, debugging.generate(seed))
            for case in cases:
                with self.subTest(seed=seed, id=case["id"]):
                    self.assertEqual(case["version"], "2.0")
                    public = case["_public_tests"]
                    hidden = case["_hidden_tests"]
                    self.assertEqual((len(public), len(hidden)), (3, 23))
                    keys = [debugging._test_key(v) for v in hidden]
                    self.assertEqual(len(set(keys)), 23)
                    self.assertFalse(set(keys).intersection(debugging._test_key(v) for v in public))
                    values = public + hidden
                    expected = case["_public_expected"] + case["_hidden_expected"]
                    correct_source = debugging.reference(case)
                    buggy_source = case["_buggy_source"]
                    reference = trusted_solve(correct_source)
                    buggy = trusted_solve(buggy_source)
                    payload = compact({"tests": values})
                    independent = [independent_debugging(case["id"], x) for x in values]
                    self.assertEqual(expected, independent)
                    self.assertEqual(json.loads(reference(payload)), independent)
                    self.assertNotEqual(json.loads(buggy(payload)), independent,
                                        "A deliberately buggy D source passed every case")
                    self.assertNotEqual(
                        json.loads(buggy(compact({"tests": hidden}))),
                        case["_hidden_expected"],
                        "The hidden regressions alone must detect the authored bug")

    def test_d_hidden_mutants_for_100_seeds(self):
        """Detect coverage regressions even for seeds with lucky random inputs."""
        for seed in range(100):
            for case in debugging.generate(seed):
                with self.subTest(seed=seed, id=case["id"]):
                    seen = [debugging._test_key(v) for v in case["_hidden_tests"]]
                    self.assertEqual(len(seen), len(set(seen)))
                    self.assertFalse(set(seen).intersection(
                        debugging._test_key(v) for v in case["_public_tests"]))
                    buggy = trusted_solve(case["_buggy_source"])
                    response = json.loads(buggy(compact({"tests": case["_hidden_tests"]})))
                    self.assertNotEqual(response, case["_hidden_expected"])

    def test_d_reference_regression_edges(self):
        """D external-contract edge cases, independent from trusted source.

        New P01-P20 external-contract adversarial checks run separately in
        benchmark/tests/test_programming_hard_v2.py.
        """
        d_cases = {
            "D01": {"values": [-5, -5, 0, 1, 1], "target": 1},
            "D02": [-1, 0, 1],
            "D03": ["-02", "-2", "+2", "002", "10", "2"],
            "D04": {"grid": [["a", "b"]], "mark": [[0, 0], [0, 1]]},
            "D05": ["1.005", "-1.000", "0.005"],
            "D06": {"n": 5, "edges": [[0, 1], [1, 2], [0, 3], [3, 4], [4, 2]],
                    "start": 0, "end": 2},
            "D07": {"rate": 17, "prices": [0, 1, 100, 100]},
            "D08": "2024-01-01T00:15:00+14:00",
            "D09": ["Straße", "STRASSE", "ﬃ", "ffi", "İ", "i\u0307"],
            "D10": [-4, 0, 3, -8, 6],
            "D11": [[-2, 0], [1, 1], [3, 5], [2, 2]],
            "D12": '"hello, world","x""y",',
            "D13": {"n": 5, "edges": [[0, 1], [0, 2], [3, 4]]},
            "D14": {"capacity": 7, "weights": [3, 3, 4], "values": [8, 8, 10]},
            "D15": [[0, 1], [1, 2], [1, 2], [2, 3]],
        }
        d = {case["id"]: case for case in debugging.generate(100)}
        for task_id, payload in d_cases.items():
            with self.subTest(task_id=task_id):
                solve = trusted_solve(debugging.reference(d[task_id]))
                self.assertEqual(json.loads(solve(compact({"tests": [payload]})))[0],
                                 independent_debugging(task_id, payload))

    def test_p_wrong_score_without_executing_submission(self):
        for case in programming.generate(100):
            with self.subTest(id=case["id"]):
                # The submitted string is NEVER run; this mock models the
                # Docker grader rejecting each deliberately wrong answer.
                with patch.object(programming, "run_python", return_value={
                    "status": "graded", "passed": 0, "total": 12,
                    "details": "0/8 hidden tests passed.",
                }) as sandbox:
                    result = programming.grade(case,
                        "def solve(data: str) -> str: return 'NOEMA_DELIBERATELY_WRONG'")
                    self.assertEqual((result["status"], result["score"]), ("graded", 0))
                    self.assertEqual(sandbox.call_count, 1)

    def test_d_reference_and_bug_grading_six_groups_trusted_only(self):
        cases = debugging.generate(100)
        authorized = {debugging.reference(case).strip() for case in cases}
        authorized.update(case["_buggy_source"].strip() for case in cases)
        invoked = []

        def fake_sandbox(source, cases, timeout=5, memory_mb=128):
            # The only executed source MUST be from the checked-in, authored
            # references or broken fixtures, never an LLM submission.
            if source.split("\n\nimport json as _noema_json\n", 1)[0].strip() not in authorized:
                raise AssertionError("untrusted source passed to test fake sandbox")
            self.assertEqual(len(cases), 6)
            invoked.append(1)
            solve = trusted_solve(source)
            passed = sum(solve(entry["input"]) == entry["expected"] for entry in cases)
            return {"status": "graded", "passed": passed,
                    "total": len(cases), "details": "trusted-source mock"}

        with patch.object(sandbox_runner, "run_python", side_effect=fake_sandbox):
            for case in cases:
                good = debugging.grade(case, debugging.reference(case))
                bad = debugging.grade(case, case["_buggy_source"])
                self.assertEqual(good["status"], "graded")
                self.assertEqual(good["score"], 1.0)
                self.assertEqual(bad["status"], "graded")
                self.assertLess(bad["score"], 1.0)
        self.assertEqual(len(invoked), 30)

    def test_reject_invalid_d_source_before_sandbox(self):
        example = debugging.generate(100)[0]
        invalid = [
            None, "", 99, "def solve(",
            "def solve(data): return 3\nreturn 2",
            "def solve(data): return '" + chr(0xD800) + "'",
            "def solve(data): return ''\n#" + "x" * 65536,
            "def solve(data): return ''\n#" + "\u00e9" * 33000,
        ]
        with patch.object(sandbox_runner, "run_python",
                          side_effect=AssertionError("no host or Docker execution")) as sandbox:
            for source in invalid:
                result = debugging.grade(example, source)
                self.assertEqual((result["status"], result["score"]), ("invalid", 0.0))
            sandbox.assert_not_called()

    def test_d_timeout_and_cancelled_propagate_without_scores(self):
        """Interrupted grading never turns a partial pass into a model failure."""
        cases = debugging.generate(100)
        for case in cases:
            self.assertEqual(case["version"], "2.0")
            for interrupted in ("timeout", "cancelled"):
                with self.subTest(id=case["id"], status=interrupted):
                    calls = []

                    def fake_sandbox(source, *, cases, timeout, memory_mb):
                        calls.append((cases, timeout, memory_mb))
                        # The test never executes source. A reference program
                        # serves solely as a valid parsed submission fixture.
                        self.assertEqual([len(json.loads(c["input"])["tests"])
                                          for c in cases], [3, 5, 5, 5, 5, 3])
                        self.assertEqual((timeout, memory_mb), (5, 128))
                        return {"status": interrupted, "passed": 5, "total": 6,
                                "details": f"Isolated sandbox {interrupted}."}

                    with patch.object(sandbox_runner, "run_python",
                                      side_effect=fake_sandbox):
                        response = debugging.reference(case)
                        direct = debugging.grade(case, response)
                        catalog = grade_case(case, response)
                    for result in (direct, catalog):
                        self.assertEqual(result["status"], interrupted)
                        self.assertIsNone(result["score"])
                        self.assertNotIn("5/6", result["details"])
                    self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
