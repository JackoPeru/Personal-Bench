"""NOEMA-100: fifteen deterministic, behavior-graded Python debugging problems.

Candidate answers must contain complete Python source defining solve(data: str) -> str.
Each invocation receives JSON {"tests": [...]} and must return a JSON array of
answers, in input order. The broken program is public; regression inputs and
expected outputs are private to the grading process.
"""

from __future__ import annotations

import ast
import csv
from datetime import datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import heapq
import json
import random
import re
import textwrap
import unicodedata
from collections import deque
from typing import Any


_VERSION = "3.0"
_CATEGORY = "debugging"
_PUBLIC_TESTS = 3
_HIDDEN_TESTS = 23
_MAX_SOURCE_BYTES = 64 * 1024


def _source(code: str) -> str:
    return textwrap.dedent(code).strip() + "\n"


def _seed_for(seed: int, id_: str) -> int:
    digest = hashlib.sha256(f"NOEMA-100/{_VERSION}/{seed}/{id_}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _test_key(test: Any) -> str:
    """Canonical identity of a JSON input, independent of object key order."""
    return json.dumps(test, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _build_case(spec: dict[str, Any], seed: int) -> dict[str, Any]:
    id_ = spec["id"]
    public = spec["public"]
    if len(public) != _PUBLIC_TESTS:
        raise RuntimeError(f"{id_}: expected exactly {_PUBLIC_TESTS} public examples")
    rng = random.Random(_seed_for(seed, id_))
    seen = {_test_key(test) for test in public}
    hidden = []
    attempts = 0
    while len(hidden) < _HIDDEN_TESTS:
        if attempts >= 10_000:
            raise RuntimeError(f"{id_}: could not generate {_HIDDEN_TESTS} unique hidden inputs")
        test = _random_test(id_, rng, attempts)
        attempts += 1
        key = _test_key(test)
        if key in seen:
            continue
        seen.add(key)
        hidden.append(test)
    public_expected = [_oracle(id_, t) for t in public]
    hidden_expected = [_oracle(id_, t) for t in hidden]
    samples = "\n".join(
        f"  {json.dumps(value, ensure_ascii=False)} -> {json.dumps(answer, ensure_ascii=False)}"
        for value, answer in zip(public, public_expected)
    )
    prompt = (
        f"Python debugging task {id_}: {spec['title']}\n\n"
        f"Contract: {spec['description']}\n\n"
        "The supplied implementation has several behavioral defects that can "
        "interact across a batch. Return the COMPLETE corrected Python "
        "source, with a callable solve(data: str) -> str. Input is a JSON "
        "object with a 'tests' array; output is a JSON array of answers in "
        "the same order. You may add imports/helpers, but preserve the "
        "input/output contract. Do not return a patch, explanation, or a "
        "hardcoded list of sample answers.\n\n"
        f"Buggy program:\n```python\n{spec['buggy']}```\n"
        "Public examples (individual entries in the tests array, followed "
        f"by the corresponding answer):\n{samples}"
    )
    return {
        "id": id_,
        "title": spec["title"],
        "category": _CATEGORY,
        "difficulty": spec["difficulty"],
        "version": _VERSION,
        "seed": seed,
        "prompt": prompt,
        "max_tokens": 5200,
        "timeout": 8,
        "metadata": {
            "language": "python",
            "task_type": "executable_debugging",
            "public_examples": len(public),
            "hidden_regressions": len(hidden),
            "answer_contract": "complete_python_source_solve",
        },
        "_buggy_source": spec["buggy"],
        "_reference_source": spec["fixed"],
        "_negative_mutants": spec["negative_mutants"],
        "_public_tests": public,
        "_hidden_tests": hidden,
        "_public_expected": public_expected,
        "_hidden_expected": hidden_expected,
    }


def generate(seed: int) -> list[dict[str, Any]]:
    """Generate exactly D01–D15. Same integer seed => identical cases."""
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    return [_build_case(spec, seed) for spec in _SPECS]


def reference(case: dict[str, Any]) -> str:
    """Fully corrected, executable Python source."""
    return case["_reference_source"]


def _extract_source(response: str) -> str | None:
    if not isinstance(response, str) or not response or len(response) > _MAX_SOURCE_BYTES:
        return None
    # Check before stripping wrappers or parsing AST. Malformed Unicode, even
    # in comments and unused literals, cannot be written into the Docker mount.
    try:
        if len(response.encode("utf-8")) > _MAX_SOURCE_BYTES:
            return None
    except UnicodeError:
        return None
    source = response.strip()
    if source.startswith("```"):
        match = re.fullmatch(r"```(?:python|py)?\s*\n(.*?)\n```\s*", source, re.S | re.I)
        if match is None:
            return None
        source = match.group(1)
    try:
        parsed = ast.parse(source)
    except (SyntaxError, UnicodeError, ValueError, RecursionError, MemoryError):
        return None
    if not any(isinstance(n, ast.FunctionDef)
               and n.name == "solve" for n in parsed.body):
        return None
    # ast.parse accepts some invalid module constructs (e.g. a top-level
    # return or break). Compile for validation only; never execute on host.
    try:
        compile(parsed, "<noema-submission>", "exec")
    except (SyntaxError, UnicodeError, ValueError, OverflowError,
            RecursionError, MemoryError):
        return None
    return source


def _run_candidate(source: str, cases: list[dict[str, str]], timeout: int) -> dict[str, Any]:
    """All untrusted code is delegated to the shared isolated Docker sandbox."""
    try:
        from sandbox.runner import run_python
    except (ImportError, ModuleNotFoundError):
        return {"status": "unsupported", "passed": 0, "total": len(cases),
                "details": "sandbox.runner is unavailable"}
    # Normalization makes grading independent of whitespace, JSON key order,
    # escaping and formatting; the sandbox compares normalized JSON strings.
    wrapped = (
        source + "\n\n"
        "import json as _noema_json\n"
        "_noema_original_solve = solve\n"
        "def solve(data: str) -> str:\n"
        "    answer = _noema_original_solve(data)\n"
        "    parsed = _noema_json.loads(answer)\n"
        '    return _noema_json.dumps(parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":"))\n'
    )
    try:
        result = run_python(wrapped, cases=cases, timeout=timeout, memory_mb=128)
    except (TypeError, AttributeError) as exc:
        return {"status": "benchmark_error", "passed": 0, "total": len(cases),
                "details": f"sandbox interface error: {type(exc).__name__}"}
    except Exception as exc:
        return {"status": "benchmark_error", "passed": 0, "total": len(cases),
                "details": f"sandbox execution error: {type(exc).__name__}"}
    return result


def grade(case: dict[str, Any], response: str) -> dict[str, Any]:
    """Grade observable behavior on public and seeded hidden regression cases.

    No textual matching, judge model, or direct execution of candidate code.
    """
    source = _extract_source(response)
    if source is None:
        return {"score": 0.0, "status": "invalid",
                "details": "Submit valid complete Python source defining solve(data: str) -> str."}
    tests = case["_public_tests"] + case["_hidden_tests"]
    expected = case["_public_expected"] + case["_hidden_expected"]
    # One sandbox per group; tests remain behavior-based and groups retain
    # partial credit without launching 26 containers for each task.
    groups = [(tests[:_PUBLIC_TESTS], expected[:_PUBLIC_TESTS])]
    groups.extend((tests[i:i + 5], expected[i:i + 5])
                  for i in range(_PUBLIC_TESTS, len(tests), 5))
    cases = [
        {"input": json.dumps({"tests": inputs}, ensure_ascii=False, separators=(",", ":")),
         "expected": json.dumps(outputs, sort_keys=True, ensure_ascii=False, separators=(",", ":"))}
        for inputs, outputs in groups
    ]
    result = _run_candidate(source, cases, int(case["timeout"]))
    if not isinstance(result, dict):
        return {"score": None, "status": "benchmark_error",
                "details": "Sandbox returned an invalid result."}
    status = result.get("status", "benchmark_error")
    if status in ("timeout", "cancelled", "unsupported", "benchmark_error"):
        # These terminate the evaluation without a valid score, regardless
        # of any groups that may have passed before interruption.
        return {"score": None, "status": status,
                "details": result.get("details", "Sandbox produced no diagnostic.")}
    if status == "invalid":
        return {"score": 0.0, "status": status,
                "details": result.get("details", "Sandbox rejected the submission.")}
    if status != "graded":
        return {"score": None, "status": "benchmark_error",
                "details": "Sandbox returned an unrecognized status."}
    total = result.get("total", 0)
    passed = result.get("passed", 0)
    if type(total) is not int or total != len(cases) or type(passed) is not int or not 0 <= passed <= total:
        return {"score": None, "status": "benchmark_error",
                "details": "Malformed sandbox result."}
    return {"score": passed / total,
            "status": status,
            "details": result.get("details", "Sandbox produced no diagnostic.")}


# V3 tasks: each public program deliberately contains interacting faults in
# state transitions, boundary decisions and output assembly. The previous
# task contracts remain in the frozen v2 archive; these challenges use richer
# operations and independent trusted expected-value algorithms below.
_V3_TASKS: dict[str, dict[str, Any]] = {}


_V3_TASKS.update({
    "D01": {
        "title": "Mutable ordered multiset with rank and interval queries",
        "description": "For each test, initialize a sorted multiset from values. Process operations in order: add(x) inserts one; remove(x) deletes ONE occurrence if present; rank(x) reports count strictly less than x; count(lo,hi) reports elements in the inclusive range (zero when lo > hi); select(k) returns the zero-based k-th smallest element or null if out of range. Return the list of query answers. Values and query parameters are signed integers; repeated values matter.",
        "reference": '''
            import json
            from bisect import bisect_left, bisect_right, insort
            def process(t):
                values = sorted(t["values"])
                replies = []
                for op in t["operations"]:
                    kind = op["op"]
                    if kind == "add":
                        insort(values, op["x"])
                    elif kind == "remove":
                        i = bisect_left(values, op["x"])
                        if i < len(values) and values[i] == op["x"]:
                            values.pop(i)
                    elif kind == "rank":
                        replies.append(bisect_left(values, op["x"]))
                    elif kind == "count":
                        replies.append(max(0, bisect_right(values, op["hi"]) - bisect_left(values, op["lo"])))
                    else:
                        k = op["k"]
                        replies.append(values[k] if 0 <= k < len(values) else None)
                return replies
            def solve(data: str) -> str:
                return json.dumps([process(t) for t in json.loads(data)["tests"]])
        ''',
        "mutations": (
            ('values.pop(i)', 'values.pop(-1)'),
            ('bisect_left(values, op["x"]))', 'bisect_right(values, op["x"]))'),
            ('bisect_right(values, op["hi"])', 'bisect_left(values, op["hi"])'),
        ),
        "public": [
            {"values": [2, 2, 5], "operations": [{"op":"remove","x":2},{"op":"rank","x":2},{"op":"count","lo":2,"hi":5},{"op":"select","k":1}]},
            {"values": [], "operations": [{"op":"select","k":0},{"op":"add","x":-3},{"op":"rank","x":-2}]},
            {"values": [-1, 0, 0, 7], "operations": [{"op":"add","x":7},{"op":"count","lo":7,"hi":7},{"op":"remove","x":100},{"op":"select","k":4}]},
        ],
    },
    "D02": {
        "title": "Nested transactional ledger with savepoints",
        "description": "A test is an operation stream on an integer balance initialized by opening. add(delta) changes balance. begin opens a nested transaction; rollback restores balance to the latest begin and closes it; commit closes the latest begin and keeps its changes. begin/rollback/commit sequences are always balanced and valid. get appends [current_balance, nesting_depth] to the output. An outer rollback must undo inner committed changes. Return all get results.",
        "reference": '''
            import json
            def process(test):
                balance = test["opening"]
                checkpoints = []
                answer = []
                for operation in test["operations"]:
                    kind = operation["op"]
                    if kind == "add":
                        balance += operation["delta"]
                    elif kind == "begin":
                        checkpoints.append(balance)
                    elif kind == "rollback":
                        balance = checkpoints.pop()
                    elif kind == "commit":
                        checkpoints.pop()
                    else:
                        answer.append([balance, len(checkpoints)])
                return answer
            def solve(data: str) -> str:
                return json.dumps([process(t) for t in json.loads(data)["tests"]])
        ''',
        "mutations": (
            ('checkpoints.append(balance)', 'checkpoints.append(balance + 1)'),
            ('balance = checkpoints.pop()', 'checkpoints.pop()'),
            ('elif kind == "commit":', 'elif kind == "commit" and not checkpoints:'),
        ),
        "public": [
            {"opening":5,"operations":[{"op":"begin"},{"op":"add","delta":9},{"op":"begin"},{"op":"add","delta":-3},{"op":"commit"},{"op":"rollback"},{"op":"get"}]},
            {"opening":-2,"operations":[{"op":"begin"},{"op":"add","delta":0},{"op":"get"},{"op":"commit"},{"op":"get"}]},
            {"opening":0,"operations":[{"op":"get"},{"op":"add","delta":-7},{"op":"get"}]},
        ],
    },
    "D03": {
        "title": "Offset-adjusted cross-stream joins with spelling provenance",
        "description": "A test has blocks (lists of signed decimal integer strings), an integer offsets entry for EACH block, min_blocks (1..number of blocks), descending (boolean), and take (nonnegative integer). For each encoded string, add its block offset to its numeric value. Group equal adjusted values ACROSS blocks; keep a group only if it appears in at least min_blocks DISTINCT blocks. For every surviving adjusted value emit [integer_value, first_original_spelling_in_global_input_order, total_number_of_occurrences, sorted_distinct_block_indices]. Sort groups by adjusted integer value ascending or descending, then return the first take groups. Repeated encodings in one block increase occurrence count but do not increase distinct block count.",
        "reference": '''
            import json
            def process(t):
                members = {}
                position = 0
                for block_index, block in enumerate(t["blocks"]):
                    for encoded in block:
                        value = int(encoded, 10) + t["offsets"][block_index]
                        members.setdefault(value, []).append((block_index, position, encoded))
                        position += 1
                groups = []
                for value, entries in members.items():
                    origins = sorted({row[0] for row in entries})
                    if len(origins) < t["min_blocks"]:
                        continue
                    first = min(entries, key=lambda row: row[1])[2]
                    groups.append([value, first, len(entries), origins])
                groups.sort(key=lambda row: row[0], reverse=t["descending"])
                return groups[:t["take"]]
            def solve(data: str) -> str:
                return json.dumps([process(t) for t in json.loads(data)["tests"]])
        ''',
        "mutations": (
            ('int(encoded, 10) + t["offsets"][block_index]',
             'int(encoded, 10) - t["offsets"][block_index]'),
            ('origins = sorted({row[0] for row in entries})',
             'origins = sorted(row[0] for row in entries)'),
            ('first = min(entries, key=lambda row: row[1])[2]',
             'first = max(entries, key=lambda row: row[1])[2]'),
        ),
        "public": [
            {"blocks":[["+02","002","-1"],["1","+1"],["00","0"]],"offsets":[-1,0,1],"min_blocks":2,"descending":False,"take":2},
            {"blocks":[["-01","+1"],["2","-2"],["+0","0"]],"offsets":[2,-1,1],"min_blocks":2,"descending":True,"take":3},
            {"blocks":[[],["0","-0"]],"offsets":[-2,0],"min_blocks":1,"descending":False,"take":0},
        ],
    },
    "D04": {
        "title": "Dynamic grid toggles with connected-component snapshots",
        "description": "A test has at least one nonempty, equal-length rectangular grid row of '#' (blocked) and '.' (open), and operations. flip(r,c) toggles one cell; query returns [number_of_four_neighbor_connected_open_components, size_of_largest_open_component]. Include isolated cells; a fully blocked grid yields [0,0]. Apply flips sequentially and return query answers in order.",
        "reference": '''
            import json
            from collections import deque
            def snapshot(grid):
                h, w = len(grid), len(grid[0])
                seen = set()
                count = largest = 0
                for r in range(h):
                    for c in range(w):
                        if grid[r][c] != "." or (r, c) in seen:
                            continue
                        count += 1
                        todo = deque([(r, c)])
                        seen.add((r, c))
                        size = 0
                        while todo:
                            a, b = todo.popleft()
                            size += 1
                            for x, y in ((a-1,b),(a+1,b),(a,b-1),(a,b+1)):
                                if 0 <= x < h and 0 <= y < w and grid[x][y] == "." and (x,y) not in seen:
                                    seen.add((x,y))
                                    todo.append((x,y))
                        largest = max(largest, size)
                return [count, largest]
            def process(test):
                grid = [list(row) for row in test["grid"]]
                results = []
                for op in test["operations"]:
                    if op["op"] == "flip":
                        r, c = op["r"], op["c"]
                        grid[r][c] = "." if grid[r][c] == "#" else "#"
                    else:
                        results.append(snapshot(grid))
                return results
            def solve(data: str) -> str:
                return json.dumps([process(t) for t in json.loads(data)["tests"]])
        ''',
        "mutations": (
            ('grid[r][c] = "." if grid[r][c] == "#" else "#"', 'grid[r][c] = "."'),
            ('((a-1,b),(a+1,b),(a,b-1),(a,b+1))', '((a-1,b),(a+1,b),(a,b-1))'),
            ('todo.append((x,y))', 'todo.append((a,b))'),
        ),
        "public": [
            {"grid":[".#.","###","..."],"operations":[{"op":"query"},{"op":"flip","r":1,"c":1},{"op":"query"}]},
            {"grid":["#"],"operations":[{"op":"query"},{"op":"flip","r":0,"c":0},{"op":"query"}]},
            {"grid":["..",".."],"operations":[{"op":"flip","r":0,"c":1},{"op":"flip","r":0,"c":1},{"op":"query"}]},
        ],
    },
    "D05": {
        "title": "Decimal multurrency ledger with row-wise exchange rounding",
        "description": "Each test provides opening (base-currency decimal), fx map of currency to base units per one currency unit, and entries with signed amount decimal, currency, and nonnegative fee (base currency decimal). Convert each amount using its currency rate, ROUND_HALF_UP to 0.01 for each entry BEFORE addition; subtract that entry's fee exactly. Return the final base balance as a string with two decimal places using ROUND_HALF_UP. Signed amount may be a reversal; fees still subtract. Currency exchange must not use float.",
        "reference": '''
            import json
            from decimal import Decimal, ROUND_HALF_UP
            CENT = Decimal("0.01")
            def process(test):
                total = Decimal(test["opening"])
                for entry in test["entries"]:
                    converted = Decimal(entry["amount"]) * Decimal(test["fx"][entry["currency"]])
                    total += converted.quantize(CENT, rounding=ROUND_HALF_UP)
                    total -= Decimal(entry["fee"])
                return format(total.quantize(CENT, rounding=ROUND_HALF_UP), ".2f")
            def solve(data: str) -> str:
                return json.dumps([process(t) for t in json.loads(data)["tests"]])
        ''',
        "mutations": (
            ('Decimal(entry["amount"]) * Decimal(test["fx"][entry["currency"]])',
             'Decimal(entry["amount"]) + Decimal(test["fx"][entry["currency"]])'),
            ('total -= Decimal(entry["fee"])', 'total -= Decimal(entry["fee"]) if converted >= 0 else -Decimal(entry["fee"])'),
            ('converted.quantize(CENT, rounding=ROUND_HALF_UP)',
             'converted.quantize(CENT, rounding="ROUND_HALF_EVEN")'),
        ),
        "public": [
            {"opening":"0","fx":{"USD":"1.005"},"entries":[{"amount":"1","currency":"USD","fee":"0.00"},{"amount":"1","currency":"USD","fee":"0.00"}]},
            {"opening":"-2.00","fx":{"EUR":"1"},"entries":[{"amount":"-1.005","currency":"EUR","fee":"0.01"}]},
            {"opening":"10.00","fx":{"GBP":"1.25"},"entries":[{"amount":"2.01","currency":"GBP","fee":"0.01"}]},
        ],
    },
})


def _v3_oracle(id_: str, test: Any) -> Any:
    """Independent direct or exhaustive expected-value logic for v3."""
    if id_ == "D01":
        values = test["values"][:]
        answers = []
        for op in test["operations"]:
            if op["op"] == "add":
                values.append(op["x"])
            elif op["op"] == "remove":
                if op["x"] in values:
                    values.remove(op["x"])
            elif op["op"] == "rank":
                answers.append(sum(x < op["x"] for x in values))
            elif op["op"] == "count":
                answers.append(sum(op["lo"] <= x <= op["hi"] for x in values))
            else:
                ordered = sorted(values)
                answers.append(ordered[op["k"]] if 0 <= op["k"] < len(ordered) else None)
        return answers
    if id_ == "D02":
        balance = test["opening"]
        frames = []
        answers = []
        for op in test["operations"]:
            if op["op"] == "begin":
                frames.append(balance)
            elif op["op"] == "rollback":
                balance = frames[-1]
                del frames[-1]
            elif op["op"] == "commit":
                del frames[-1]
            elif op["op"] == "add":
                balance += op["delta"]
            else:
                answers.append([balance, len(frames)])
        return answers
    if id_ == "D03":
        aggregates: dict[int, dict[str, Any]] = {}
        for block_id, (block, offset) in enumerate(zip(test["blocks"], test["offsets"])):
            for raw in block:
                value = int(raw) + offset
                if value not in aggregates:
                    aggregates[value] = {"first": raw, "count": 0, "origins": set()}
                aggregates[value]["count"] += 1
                aggregates[value]["origins"].add(block_id)
        keys = sorted((key for key, group in aggregates.items()
                       if len(group["origins"]) >= test["min_blocks"]),
                      reverse=test["descending"])
        return [[key, aggregates[key]["first"], aggregates[key]["count"],
                 sorted(aggregates[key]["origins"])] for key in keys[:test["take"]]]
    if id_ == "D04":
        grid = [list(row) for row in test["grid"]]
        answer = []
        for op in test["operations"]:
            if op["op"] == "flip":
                r, c = op["r"], op["c"]
                grid[r][c] = "#" if grid[r][c] == "." else "."
                continue
            open_cells = {(r, c) for r, row in enumerate(grid)
                          for c, value in enumerate(row) if value == "."}
            groups = []
            while open_cells:
                stack = [open_cells.pop()]
                size = 0
                while stack:
                    r, c = stack.pop()
                    size += 1
                    for point in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
                        if point in open_cells:
                            open_cells.remove(point)
                            stack.append(point)
                groups.append(size)
            answer.append([len(groups), max(groups, default=0)])
        return answer
    if id_ == "D05":
        total = Decimal(test["opening"])
        for row in test["entries"]:
            subtotal = (Decimal(row["amount"]) * Decimal(test["fx"][row["currency"]]))
            total = (total + subtotal.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                     - Decimal(row["fee"]))
        return f'{total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP):.2f}'
    if id_ == "D06":
        # Bellman shortest cost over expanded (vertex,hops,coupon-used) states.
        # Unlike the authored reference this computes all budgets in one table.
        n, h = test["n"], test["max_hops"]
        inf = 10**30
        dp = [[[inf, inf] for _ in range(n)] for _ in range(h + 1)]
        dp[0][test["start"]][0] = 0
        for steps in range(h):
            for u, v, cost in test["edges"]:
                dp[steps + 1][v][0] = min(dp[steps + 1][v][0],
                                           dp[steps][u][0] + cost)
                dp[steps + 1][v][1] = min(
                    dp[steps + 1][v][1],
                    dp[steps][u][1] + cost,
                    dp[steps][u][0] + cost // 2,
                )
        options = [(dp[steps][test["end"]][used], steps)
                   for steps in range(h + 1) for used in (0, 1)
                   if dp[steps][test["end"]][used] < inf]
        return list(min(options)) if options else None
    if id_ == "D07":
        result = []
        for query in test["queries"]:
            relevant = [(row["at"], i, row["rate"])
                        for i, row in enumerate(test["updates"])
                        if row["zone"] == query["zone"] and row["at"] <= query["at"]]
            rate = max(relevant)[2] if relevant else test["initial"][query["zone"]]
            result.append([x + (x * rate) // 100 for x in query["prices"]])
        return result
    if id_ == "D08":
        from datetime import timezone
        lower, upper = [datetime.fromisoformat(s.replace("Z", "+00:00"))
                        for s in test["clip"]]
        intervals = []
        for row in test["windows"]:
            a = datetime.fromisoformat(row["start"]).astimezone(timezone.utc)
            b = a + timedelta(seconds=row["seconds"])
            if max(a, lower) < min(b, upper):
                intervals.append((max(a, lower), min(b, upper)))
        output = []
        for a, b in sorted(intervals):
            if output and a <= output[-1][1]:
                output[-1] = (output[-1][0], max(output[-1][1], b))
            else:
                output.append((a, b))
        return [[a.strftime("%Y-%m-%dT%H:%M:%SZ"),
                 b.strftime("%Y-%m-%dT%H:%M:%SZ")] for a, b in output]
    if id_ == "D09":
        saved = []
        result = []
        norm = lambda text: unicodedata.normalize("NFC", text).casefold()
        for op in test["operations"]:
            if op["op"] == "add":
                saved = [item for item in saved if norm(item) != norm(op["word"])]
                saved.append(op["word"])
                saved = saved[-test["capacity"]:]
            elif op["op"] == "remove":
                saved = [item for item in saved if norm(item) != norm(op["word"])]
            else:
                result.append(saved[:])
        return result
    if id_ == "D10":
        answer = []
        for i in range(len(test["values"])):
            window = test["values"][max(0, i + 1 - test["window"]):i + 1]
            sorted_window = sorted(window)
            answer.append([len(window), sum(window),
                           sorted_window[(len(window) - 1) // 2],
                           len(set(window))])
        return answer
    if id_ == "D11":
        lo, hi = test["clip"]
        keep = []
        for integer in range(lo, hi + 1):
            covered = sum(any(start <= integer <= end for start, end in layer)
                          for layer in test["layers"])
            if covered >= test["k"]:
                if keep and keep[-1][-1] + 1 == integer:
                    keep[-1][1] = integer
                else:
                    keep.append([integer, integer])
        return keep
    if id_ == "D12":
        # Independent CSV finite state scanner; treats CRLF between records as
        # one boundary, and preserves embedded newlines and doubled quotes.
        source = "".join(test["chunks"])
        if not source:
            return []
        rows, fields, chars = [], [], []
        quoted = False
        i = 0
        while i < len(source):
            ch = source[i]
            if ch == '"':
                if quoted and i + 1 < len(source) and source[i + 1] == '"':
                    chars.append('"')
                    i += 1
                else:
                    quoted = not quoted
            elif ch == test["delimiter"] and not quoted:
                fields.append("".join(chars))
                chars = []
            elif ch in "\r\n" and not quoted:
                fields.append("".join(chars))
                rows.append(fields)
                fields, chars = [], []
                if ch == "\r" and i + 1 < len(source) and source[i + 1] == "\n":
                    i += 1
            else:
                chars.append(ch)
            i += 1
        if fields or chars or source[-1] not in "\r\n":
            fields.append("".join(chars))
            rows.append(fields)
        groups: dict[str, list[Any]] = {}
        for original, numeric in rows:
            amount = int(numeric)
            if amount < test["min_value"]:
                continue
            key = unicodedata.normalize("NFC", original).casefold()
            if key not in groups:
                groups[key] = [original, 0, 0]
            groups[key][1] += amount
            groups[key][2] += 1
        return [value for _, value in sorted(
            groups.items(), key=lambda item: (-item[1][1], item[0])
        )[:test["take"]]]
    if id_ == "D13":
        n = test["n"]
        edges = [[] for _ in range(n)]
        for u, v in test["edges"]:
            edges[u].append(v)
        state = [0] * n
        memo: dict[int, tuple[int, tuple[int, ...]]] = {}

        def dfs(u: int) -> tuple[int, tuple[int, ...]]:
            if state[u] == 1:
                raise ValueError("cycle")
            if state[u] == 2:
                return memo[u]
            state[u] = 1
            candidates = [(test["duration"][u], (u,))]
            for v in edges[u]:
                val, path = dfs(v)
                candidates.append((test["duration"][u] + val, (u,) + path))
            maximum = max(x[0] for x in candidates)
            memo[u] = (maximum, min(path for value, path in candidates if value == maximum))
            state[u] = 2
            return memo[u]
        try:
            all_paths = [dfs(i) for i in range(n)]
        except ValueError:
            return "CYCLE"
        longest = max(entry[0] for entry in all_paths)
        return [longest, list(min(p for length, p in all_paths if length == longest))]
    if id_ == "D14":
        from itertools import combinations
        items = test["items"]
        best_value = 0
        best_weight = 0
        best_indices = []
        for size in range(len(items) + 1):
            for combination in combinations(range(len(items)), size):
                chosen = set(combination)
                if any(not set(items[i]["requires"]).issubset(chosen) for i in chosen):
                    continue
                groups = [items[i]["group"] for i in chosen if items[i]["group"]]
                if len(groups) != len(set(groups)):
                    continue
                weight = sum(items[i]["weight"] for i in chosen)
                volume = sum(items[i]["volume"] for i in chosen)
                if weight > test["capacity_w"] or volume > test["capacity_v"]:
                    continue
                value = sum(items[i]["value"] for i in chosen)
                if ((-value, weight, list(combination)) <
                        (-best_value, best_weight, best_indices)):
                    best_value, best_weight, best_indices = value, weight, list(combination)
        return [best_value, best_weight, best_indices]
    if id_ == "D15":
        active = {}
        answers = []
        for row in test["operations"]:
            if row["op"] == "add":
                active[row["id"]] = (row["start"], row["end"], row["weight"])
            elif row["op"] == "remove":
                del active[row["id"]]
            else:
                a, b = row["start"], row["end"]
                totals = [sum(weight for left, right, weight in active.values()
                              if left <= time < right) for time in range(a, b)]
                peak = max(totals, default=0)
                answers.append([peak, a + totals.index(peak) if totals else a])
        return answers
    raise AssertionError(f"unexpected v3 oracle id: {id_}")


def _install_v3_specs() -> None:
    """Validate complete trusted source and its individual defect fixtures."""
    ids = [f"D{i:02d}" for i in range(1, 16)]
    if set(_V3_TASKS) != set(ids):
        raise RuntimeError("v3 debugging specs must cover exactly D01-D15")
    generated = []
    for task_id in ids:
        definition = _V3_TASKS[task_id]
        correct = _source(definition["reference"])
        buggy = correct
        mutations = []
        for number, (target, replacement) in enumerate(definition["mutations"], 1):
            if correct.count(target) != 1 or buggy.count(target) != 1:
                raise RuntimeError(f"{task_id} v3 mutation {number} has ambiguous anchor")
            mutations.append(correct.replace(target, replacement, 1))
            buggy = buggy.replace(target, replacement, 1)
        for label, code in [("reference", correct), ("buggy", buggy)] + [
            (f"mutant_{n}", code) for n, code in enumerate(mutations, 1)
        ]:
            compile(code, f"<trusted-v3-{task_id}-{label}>", "exec")
        generated.append({
            "id": task_id, "title": definition["title"],
            "description": definition["description"], "buggy": buggy,
            "fixed": correct, "negative_mutants": tuple(mutations),
            "public": definition["public"], "difficulty": "expert",
        })
    global _SPECS, _random_test, _oracle
    _SPECS = generated
    _random_test = _v3_random_test
    _oracle = _v3_oracle




def _v3_random_test(id_: str, rng: random.Random, index: int) -> Any:
    """Seeded, independently varying adversarial inputs with bounded CPU cost."""
    if id_ == "D01":
        x = rng.randint(-40, 40)
        values = sorted([x, x, x + 1, x + 1] +
                        [rng.randint(-60, 60) for _ in range(rng.randint(0, 12))])
        return {"values": values, "operations": [
            {"op": "remove", "x": x}, {"op": "rank", "x": x},
            {"op": "count", "lo": x, "hi": x + 1},
            {"op": "add", "x": x + 1}, {"op": "count", "lo": x + 1, "hi": x + 1},
            {"op": "select", "k": rng.randint(-2, len(values) + 2)},
            {"op": "remove", "x": x + 1}, {"op": "rank", "x": x + 1},
            {"op": "count", "lo": x + 2, "hi": x},
            {"op": "select", "k": 0},
        ]}
    if id_ == "D02":
        start = rng.randint(-10000, 10000)
        return {"opening": start, "operations": [
            {"op": "get"}, {"op": "begin"}, {"op": "add", "delta": rng.randint(1, 1000)},
            {"op": "begin"}, {"op": "add", "delta": rng.randint(-500, -1)},
            {"op": "get"}, {"op": "commit"}, {"op": "get"},
            {"op": "rollback"}, {"op": "get"},
            {"op": "begin"}, {"op": "add", "delta": rng.randint(1, 1000)},
            {"op": "commit"}, {"op": "get"},
            {"op": "begin"}, {"op": "add", "delta": -rng.randint(1, 100)},
            {"op": "rollback"}, {"op": "get"},
        ]}
    if id_ == "D03":
        target = rng.randint(-300, 300)
        offsets = [rng.randint(-9, 9) for _ in range(3)]
        blocks = []
        for i, offset in enumerate(offsets):
            raw = target - offset
            second = target + 1 - offset
            blocks.append([str(raw), f"{raw:+06d}", str(second),
                           f"{second:07d}", str(target + 100 + i - offset),
                           str(rng.randint(1000, 4000))])
        return {"blocks": blocks, "offsets": offsets, "min_blocks": rng.randint(2, 3),
                "descending": bool(index % 2), "take": rng.randint(1, 3)}
    if id_ == "D04":
        h, w = rng.randint(2, 7), rng.randint(2, 7)
        grid = ["".join(rng.choice(".#") for _ in range(w)) for _ in range(h)]
        r, c = rng.randrange(h), rng.randrange(w)
        return {"grid": grid, "operations": [
            {"op": "query"}, {"op": "flip", "r": r, "c": c}, {"op": "query"},
            {"op": "flip", "r": r, "c": c}, {"op": "query"},
            {"op": "flip", "r": rng.randrange(h), "c": rng.randrange(w)},
            {"op": "query"},
        ]}
    if id_ == "D05":
        n = rng.randint(2, 12)
        rates = {"EUR": "1", "USD": "1.005", "GBP": "1.2475"}
        entries = []
        for i in range(n):
            amount = (f"{rng.randint(1, 500)}.005" if i % 3 == 0 else
                      f"-{rng.randint(1, 500)}.005" if i % 3 == 1 else
                      f"{rng.randint(-999, 999) / 1000:.3f}")
            entries.append({"currency": rng.choice(list(rates)), "amount": amount,
                            "fee": f"{rng.randint(0, 4) / 100:.2f}"})
        return {"opening": f"{rng.randint(-1000, 1000) / 100:.2f}",
                "fx": rates, "entries": entries}
    if id_ == "D06":
        a = rng.randint(13, 21) * 2 + 1
        b = rng.randint(1, 6) * 2 + 1
        edges = [[0, 1, a], [1, 3, b], [0, 2, a + 1], [2, 3, b],
                 [0, 3, a + b + rng.randint(50, 80)]]
        if index % 3 == 0:
            edges += [[1, 0, 0], [2, 2, 0]]
        rng.shuffle(edges)
        return {"n": 4, "edges": edges, "start": 0, "end": 3,
                "max_hops": 1 if index % 6 == 1 else rng.randint(2, 6)}
    if id_ == "D07":
        at = rng.randint(-100, 100)
        rates = [rng.randint(-30, 70) for _ in range(4)]
        updates = [
            {"at": at, "zone": "A", "rate": rates[0]},
            {"at": at - 5, "zone": "A", "rate": rates[1]},
            {"at": at, "zone": "A", "rate": rates[2]},
            {"at": at + 2, "zone": "B", "rate": rates[3]},
        ]
        return {"initial": {"A": 10, "B": -12}, "updates": updates,
                "queries": [{"at": t, "zone": zone, "prices":
                             [-103, 0, 101, rng.randint(-1000, 1000), 101]}
                            for t, zone in ((at, "A"), (at - 1, "A"),
                                            (at + 10, "B"), (at + 4, "A"))]}
    if id_ == "D08":
        day = rng.randint(1, 25)
        year = rng.randint(2022, 2035)
        return {"clip": [f"{year:04d}-01-{day:02d}T00:00:00Z",
                          f"{year:04d}-01-{day:02d}T06:00:00Z"],
                "windows": [
                    {"start": f"{year:04d}-01-{day:02d}T01:00:00+02:00",
                     "seconds": 7200},
                    {"start": f"{year:04d}-01-{day:02d}T00:10:00+00:00",
                     "seconds": 300},
                    {"start": f"{year:04d}-01-{day:02d}T01:00:00+00:00",
                     "seconds": 3600},
                    {"start": f"{year:04d}-01-{day:02d}T02:00:00Z",
                     "seconds": 3600},
                    {"start": f"{year:04d}-01-{day:02d}T03:00:00-01:00",
                     "seconds": rng.randint(30, 7200)},
                    {"start": f"{year:04d}-01-{day:02d}T06:00:00Z",
                     "seconds": 60},
                ]}
    if id_ == "D09":
        variants = [("Straße", "STRASSE", "straße"),
                    ("café", "cafe\u0301", "CAFÉ"),
                    ("Σ", "ς", "σ"),
                    ("ﬃ", "ffi", "FFI")]
        first, duplicate, removal = rng.choice(variants)
        unique = f"n{rng.randint(0, 100000)}"
        return {"capacity": rng.randint(1, 3), "operations": [
            {"op": "add", "word": first}, {"op": "add", "word": unique},
            {"op": "snapshot"}, {"op": "add", "word": duplicate},
            {"op": "snapshot"}, {"op": "remove", "word": removal},
            {"op": "snapshot"}, {"op": "add", "word": first},
            {"op": "add", "word": str(rng.randint(0, 100000))},
            {"op": "snapshot"},
        ]}
    if id_ == "D10":
        center = rng.randint(-100, 100)
        length = rng.randint(9, 35)
        values = [rng.choice([center, center, 0, center + 1, -center,
                              rng.randint(-500, 500)]) for _ in range(length)]
        return {"window": rng.choice([1, 2, 3, 4, 5, 8]), "values": values}
    if id_ == "D11":
        start = rng.randint(-50, 30)
        return {"layers": [
            [[start, start + 8], [start + 2, start + 3],
             [start + 9, start + 11]],
            [[start + 3, start + 9], [start + 7, start + 12]],
            [[start + 1, start + 7], [start + 11, start + 13]],
        ], "k": rng.randint(1, 3),
            "clip": [start + rng.randint(-1, 3), start + rng.randint(10, 14)]}
    if id_ == "D12":
        import io
        output = io.StringIO(newline="")
        delimiter = rng.choice([",", ";"])
        writer = csv.writer(output, delimiter=delimiter, lineterminator="\r\n")
        threshold = rng.randint(-20, 20)
        rows = [
            ["Straße", str(threshold)],
            ["STRASSE", str(threshold + rng.randint(2, 8))],
            ["café", str(threshold + rng.randint(1, 5))],
            ["cafe\u0301", str(threshold + rng.randint(1, 5))],
            ["Σ", str(threshold - 1)],
            ["ς", str(threshold + 2)],
            [f"key\r\n{index}", str(threshold + 1)],
            [f"a{delimiter}b", str(threshold + 3)],
            ['a"b', str(threshold)],
            ["", str(threshold)],
            ["", str(threshold - 1)],
            [f"other{rng.randint(0, 99999)}", str(threshold + 4)],
        ]
        rng.shuffle(rows)
        writer.writerows(rows)
        stream = output.getvalue()
        chunks = []
        while stream:
            count = rng.randint(1, 5)
            chunks.append(stream[:count])
            stream = stream[count:]
        return {"chunks": chunks, "delimiter": delimiter, "min_value": threshold,
                "take": rng.randint(1, 8)}
    if id_ == "D13":
        n = rng.randint(4, 9)
        duration = [rng.randint(0, 5) for _ in range(n)]
        duration[:4] = [2, 2, 1, 1]
        edges = [[0, 2], [1, 2], [2, 3]]
        if index % 4 == 0:
            edges.append([n - 1, n - 1])
        else:
            edges.extend([[rng.randrange(i), i] for i in range(4, n)
                          if rng.randint(0, 1)])
        rng.shuffle(edges)
        return {"n": n, "edges": edges, "duration": duration}
    if id_ == "D14":
        if index == 0:
            # Two mutually exclusive equally valued choices with different
            # weights make the lower-weight tie breaker observable.
            light = rng.randint(1, 8)
            value = rng.randint(3, 13)
            return {"capacity_w": light + 1, "capacity_v": 1, "items": [
                {"weight": light, "volume": 1, "value": value,
                 "requires": [], "group": 1},
                {"weight": light + 1, "volume": 1, "value": value,
                 "requires": [], "group": 1},
            ]}
        n = rng.randint(5, 10)
        items = [{"weight": rng.randint(1, 7), "volume": rng.randint(1, 7),
                  "value": rng.randint(1, 12), "requires": [],
                  "group": rng.randint(0, 3)} for _ in range(n)]
        items[0:3] = [
            {"weight": 1, "volume": 1, "value": 4, "requires": [], "group": 1},
            {"weight": 2, "volume": 1, "value": 4, "requires": [0], "group": 0},
            {"weight": 2, "volume": 1, "value": 4, "requires": [], "group": 1},
        ]
        for i in range(3, n):
            if rng.randrange(3) == 0:
                items[i]["requires"] = [rng.randrange(i)]
        return {"capacity_w": rng.randint(3, 18),
                "capacity_v": rng.randint(3, 18), "items": items}
    if id_ == "D15":
        base = rng.randint(-30, 30)
        first_weight = rng.randint(1, 9)
        return {"operations": [
            {"op": "add", "id": "a", "start": base, "end": base + 4,
             "weight": first_weight},
            {"op": "add", "id": "b", "start": base + 4, "end": base + 9,
             "weight": first_weight},
            {"op": "query", "start": base, "end": base + 10},
            {"op": "add", "id": "c", "start": base + 1, "end": base + 8,
             "weight": rng.randint(1, 9)},
            {"op": "query", "start": base + 4, "end": base + 9},
            {"op": "remove", "id": "c"},
            {"op": "query", "start": base + 8, "end": base + 12},
            {"op": "remove", "id": "b"},
            {"op": "query", "start": base + 4, "end": base + 7},
        ]}
    raise AssertionError(f"unexpected v3 task id: {id_}")


_V3_TASKS.update({
    "D11": {
        "title": "K-coverage of overlapping integer interval layers",
        "description": "A test has layers, each a list of inclusive integer [start,end] intervals; overlaps within ONE layer count only once. Given integer threshold k and inclusive clip [lo,hi], return sorted maximal inclusive integer intervals inside the clip covered by at least k DISTINCT layers. Merge adjacent covered integers; no covered integers gives []. Endpoints and coordinates may be negative. Require 1 <= k <= number of layers.",
        "reference": '''
            import json
            from collections import defaultdict
            def process(test):
                lo, hi = test["clip"]
                difference = defaultdict(int)
                for layer in test["layers"]:
                    current = None
                    intervals = sorted(layer)
                    for a, b in intervals:
                        if current is None:
                            current = [a, b]
                        elif a <= current[1] + 1:
                            current[1] = max(current[1], b)
                        else:
                            left, right = max(lo, current[0]), min(hi, current[1])
                            if left <= right:
                                difference[left] += 1
                                difference[right + 1] -= 1
                            current = [a, b]
                    if current is not None:
                        left, right = max(lo, current[0]), min(hi, current[1])
                        if left <= right:
                            difference[left] += 1
                            difference[right + 1] -= 1
                result = []
                coverage = 0
                previous = lo
                for position in sorted(set(difference) | {hi + 1}):
                    if previous < position and coverage >= test["k"]:
                        if result and result[-1][1] + 1 == previous:
                            result[-1][1] = position - 1
                        else:
                            result.append([previous, position - 1])
                    coverage += difference[position]
                    previous = position
                return result
            def solve(data: str) -> str:
                return json.dumps([process(t) for t in json.loads(data)["tests"]])
        ''',
        "mutations": (
            ('current[1] = max(current[1], b)', 'current[1] = b'),
            ('coverage += difference[position]', 'coverage += max(0, difference[position])'),
            ('coverage >= test["k"]', 'coverage > test["k"]'),
        ),
        "public": [
            {"layers":[[[1,4],[3,7]],[[4,5]]],"k":2,"clip":[0,8]},
            {"layers":[[[-3,-1]],[[0,3]],[[1,4]]],"k":2,"clip":[-4,5]},
            {"layers":[[[0,0],[2,2]],[[0,2]]],"k":2,"clip":[0,2]},
        ],
    },
    "D12": {
        "title": "Chunked CSV relational aggregation with Unicode identity joins",
        "description": "A test contains chunks whose direct concatenation is valid multi-record CSV, delimiter (',' or ';'), min_value (signed integer), and take (nonnegative integer). Every CSV record has exactly TWO fields: Unicode identity key and signed integer amount. Records can have escaped double quotes, quoted newlines/CRLF, empty keys, and arbitrary chunk boundaries. Discard rows with amount < min_value. Group remaining rows by NFC-normalized Unicode casefold identity; preserve the FIRST surviving original key spelling per group, add signed integer amounts and count occurrences. Return the first take groups [first_spelling, sum, count], sorted by descending sum then ascending normalized identity. Empty input yields [].",
        "reference": '''
            import json
            import csv
            import io
            import unicodedata
            def process(t):
                stream = "".join(t["chunks"])
                if not stream:
                    return []
                rows = csv.reader(io.StringIO(stream, newline=""), delimiter=t["delimiter"], strict=True)
                groups = {}
                for row in rows:
                    amount = int(row[1])
                    if amount < t["min_value"]:
                        continue
                    key = unicodedata.normalize("NFC", row[0]).casefold()
                    if key not in groups:
                        groups[key] = [row[0], 0, 0]
                    groups[key][1] += amount
                    groups[key][2] += 1
                ordered = sorted(groups.items(), key=lambda item: (-item[1][1], item[0]))
                return [row for _, row in ordered[:t["take"]]]
            def solve(data: str) -> str:
                return json.dumps([process(t) for t in json.loads(data)["tests"]], ensure_ascii=False)
        ''',
        "mutations": (
            ('"".join(t["chunks"])', '"\\n".join(t["chunks"])'),
            ('unicodedata.normalize("NFC", row[0]).casefold()', 'row[0].lower()'),
            ('amount < t["min_value"]', 'amount <= t["min_value"]'),
        ),
        "public": [
            {"chunks":["Straße,2\nSTR","ASSE,3\n","x,2\n"],"delimiter":",","min_value":2,"take":3},
            {"chunks":["\"a;","b\";4\r\n","a;4\r\n","z;3\r\n"],"delimiter":";","min_value":4,"take":4},
            {"chunks":["café,1\r\n","cafe\u0301,1\r\n","\"line\r\nbreak\",4\r\n"],"delimiter":",","min_value":1,"take":1},
        ],
    },
    "D13": {
        "title": "Weighted dependency DAG with lexicographic critical path",
        "description": "A test describes n vertices with nonnegative duration[i] and directed prerequisite edges [u,v]. If the graph has any directed cycle, return CYCLE. Otherwise, tasks have unlimited parallel workers; each task starts after all predecessors finish. Return [project_makespan, critical_path] where makespan is the maximum total duration of any directed vertex path (including singleton tasks); critical_path is lexicographically smallest vertex sequence achieving that maximum. All n vertices count; n >= 1, parallel/duplicate edges are permitted.",
        "reference": '''
            import json
            import heapq
            def process(t):
                n = t["n"]
                nexts = [[] for _ in range(n)]
                indegree = [0] * n
                for a, b in t["edges"]:
                    nexts[a].append(b)
                    indegree[b] += 1
                pending = list(i for i in range(n) if indegree[i] == 0)
                heapq.heapify(pending)
                best = [t["duration"][i] for i in range(n)]
                path = [(i,) for i in range(n)]
                visited = 0
                while pending:
                    u = heapq.heappop(pending)
                    visited += 1
                    for v in nexts[u]:
                        candidate = best[u] + t["duration"][v]
                        candidate_path = path[u] + (v,)
                        if candidate > best[v] or (candidate == best[v] and candidate_path < path[v]):
                            best[v], path[v] = candidate, candidate_path
                        indegree[v] -= 1
                        if indegree[v] == 0:
                            heapq.heappush(pending, v)
                if visited != n:
                    return "CYCLE"
                length = max(best)
                return [length, list(min(path[i] for i in range(n) if best[i] == length))]
            def solve(data: str) -> str:
                return json.dumps([process(t) for t in json.loads(data)["tests"]])
        ''',
        "mutations": (
            ('candidate > best[v]', 'candidate >= best[v]'),
            ('candidate_path < path[v]', 'candidate_path > path[v]'),
            ('visited != n', 'visited < n - 1'),
        ),
        "public": [
            {"n":4,"edges":[[0,2],[1,2],[2,3]],"duration":[2,2,3,1]},
            {"n":2,"edges":[[0,1],[1,0]],"duration":[0,3]},
            {"n":4,"edges":[],"duration":[3,0,3,1]},
        ],
    },
    "D14": {
        "title": "Constrained portfolio knapsack with dependencies and mutual exclusion",
        "description": "A test has capacity_w, capacity_v and items with positive integer weight, volume and value, requires (indices of items that must ALSO be selected), and group (nonnegative integer; group 0 means no exclusive group, other groups permit at most one item selected). Select a subset within BOTH capacities, satisfying dependencies and group exclusions. Maximize total value, then minimize total weight, then lexicographically minimize the sorted list of selected zero-based indices. Return [value, weight, selected_indices]. Empty subset is allowed.",
        "reference": '''
            import json
            def process(t):
                items = t["items"]
                n = len(items)
                best = (0, 0, [])
                for mask in range(1 << n):
                    weight = volume = value = 0
                    selected = []
                    groups = set()
                    valid = True
                    for i, item in enumerate(items):
                        if not mask & (1 << i):
                            continue
                        weight += item["weight"]
                        volume += item["volume"]
                        value += item["value"]
                        selected.append(i)
                        if any(not mask & (1 << dep) for dep in item["requires"]):
                            valid = False
                            break
                        group = item["group"]
                        if group and group in groups:
                            valid = False
                            break
                        groups.add(group)
                    if not valid or weight > t["capacity_w"] or volume > t["capacity_v"]:
                        continue
                    if (value > best[0] or
                        (value == best[0] and (weight < best[1] or
                          (weight == best[1] and selected < best[2])))):
                        best = (value, weight, selected)
                return list(best)
            def solve(data: str) -> str:
                return json.dumps([process(t) for t in json.loads(data)["tests"]])
        ''',
        "mutations": (
            ('if any(not mask & (1 << dep) for dep in item["requires"]):',
             'if any(mask & (1 << dep) for dep in item["requires"]):'),
            ('if group and group in groups:', 'if group == 0 and group in groups:'),
            ('weight < best[1]', 'weight > best[1]'),
        ),
        "public": [
            {"capacity_w":5,"capacity_v":5,"items":[{"weight":2,"volume":2,"value":6,"requires":[],"group":1},{"weight":2,"volume":2,"value":6,"requires":[],"group":1},{"weight":3,"volume":3,"value":8,"requires":[0],"group":0}]},
            {"capacity_w":3,"capacity_v":4,"items":[{"weight":1,"volume":3,"value":4,"requires":[1],"group":0},{"weight":3,"volume":1,"value":7,"requires":[],"group":0}]},
            {"capacity_w":0,"capacity_v":0,"items":[{"weight":1,"volume":1,"value":5,"requires":[],"group":0}]},
        ],
    },
    "D15": {
        "title": "Event-sourced weighted concurrency with earliest-peak queries",
        "description": "Each test contains operations over uniquely named active half-open intervals with positive integer weight. add(id,start,end,weight) registers a new active id; remove(id) deletes an existing active id; query(start,end) over a nonempty half-open window returns [peak_total_weight, earliest_integer_time_of_peak]. Peak is measured over integer times t satisfying start<=t<end. Valid add/remove history is guaranteed; interval endpoints are integers; ranges may be negative and may touch. Query with no active overlap returns [0, query_start].",
        "reference": '''
            import json
            from collections import defaultdict
            def process(t):
                active = {}
                results = []
                for op in t["operations"]:
                    if op["op"] == "add":
                        active[op["id"]] = (op["start"], op["end"], op["weight"])
                    elif op["op"] == "remove":
                        active.pop(op["id"])
                    else:
                        a, b = op["start"], op["end"]
                        events = defaultdict(int)
                        events[a] = 0
                        events[b] = 0
                        for left, right, weight in active.values():
                            start, end = max(a, left), min(b, right)
                            if start < end:
                                events[start] += weight
                                events[end] -= weight
                        peak = total = 0
                        earliest = a
                        for moment in sorted(events):
                            if moment >= b:
                                break
                            total += events[moment]
                            if total > peak:
                                peak, earliest = total, moment
                        results.append([peak, earliest])
                return results
            def solve(data: str) -> str:
                return json.dumps([process(t) for t in json.loads(data)["tests"]])
        ''',
        "mutations": (
            ('start, end = max(a, left), min(b, right)', 'start, end = max(a, left), min(b, right + 1)'),
            ('events[end] -= weight', 'events[end] += weight'),
            ('if total > peak:', 'if total >= peak:'),
        ),
        "public": [
            {"operations":[{"op":"add","id":"A","start":0,"end":5,"weight":3},{"op":"add","id":"B","start":5,"end":7,"weight":4},{"op":"query","start":0,"end":8},{"op":"remove","id":"B"},{"op":"query","start":5,"end":8}]},
            {"operations":[{"op":"add","id":"a","start":-3,"end":1,"weight":2},{"op":"add","id":"b","start":-1,"end":2,"weight":2},{"op":"query","start":-2,"end":2}]},
            {"operations":[{"op":"query","start":9,"end":13}]},
        ],
    },
})


_V3_TASKS.update({
    "D06": {
        "title": "Budgeted shortest route with a one-use toll discount",
        "description": "A test contains directed weighted edges [u,v,cost] with nonnegative integer costs, start/end vertices and max_hops. Find a route using at most max_hops edges; at most ONCE on one traversed edge you may pay floor(cost/2) rather than cost. Return [minimum_total_cost, minimum_hops_among_minimum_cost_routes], or null when no qualifying route exists. Cycles and parallel edges are allowed, including cost zero.",
        "reference": '''
            import json
            def process(t):
                n, budget = t["n"], t["max_hops"]
                limit = 10**30
                prior = [[limit] * 2 for _ in range(n)]
                prior[t["start"]][0] = 0
                choices = [(0, 0)] if t["start"] == t["end"] else []
                for hops in range(1, budget + 1):
                    current = [[limit] * 2 for _ in range(n)]
                    for u, v, weight in t["edges"]:
                        for coupon in (0, 1):
                            if prior[u][coupon] < limit:
                                current[v][coupon] = min(current[v][coupon], prior[u][coupon] + weight)
                        if prior[u][0] < limit:
                            current[v][1] = min(current[v][1], prior[u][0] + weight // 2)
                    for state in (0, 1):
                        if current[t["end"]][state] < limit:
                            choices.append((current[t["end"]][state], hops))
                    prior = current
                return list(min(choices)) if choices else None
            def solve(data: str) -> str:
                return json.dumps([process(t) for t in json.loads(data)["tests"]])
        ''',
        "mutations": (
            ('weight // 2', '(weight + 1) // 2'),
            ('current[v][coupon] = min(current[v][coupon], prior[u][coupon] + weight)',
             'current[v][coupon] = min(current[v][coupon], prior[u][coupon] + weight + (1 if coupon else 0))'),
            ('choices.append((current[t["end"]][state], hops))',
             'choices.append((current[t["end"]][state], -hops))'),
        ),
        "public": [
            {"n":4,"edges":[[0,1,5],[1,3,7],[0,2,3],[2,3,9]],"start":0,"end":3,"max_hops":2},
            {"n":3,"edges":[[0,1,0],[1,2,3],[0,2,5]],"start":0,"end":2,"max_hops":1},
            {"n":2,"edges":[],"start":1,"end":1,"max_hops":4},
        ],
    },
    "D07": {
        "title": "Effective-date tariff updates and order-preserving invoices",
        "description": "Each test contains initial (map of zones to integer percent rates), updates [{at,zone,rate}] applied in input order, and queries [{at,zone,prices}]. Updates are effective at timestamps <= query time; for the same timestamp the LAST update wins. Query timestamps can be unordered. For each price (signed integer), compute price + floor(price*effective_rate/100). Return one list per query, preserving query and price order. Zones not updated retain their initial rate.",
        "reference": '''
            import json
            def process(test):
                results = []
                for query in test["queries"]:
                    zone = query["zone"]
                    rate = test["initial"][zone]
                    latest = -10**30
                    for update in test["updates"]:
                        if update["zone"] == zone and update["at"] <= query["at"]:
                            if update["at"] >= latest:
                                latest = update["at"]
                                rate = update["rate"]
                    results.append([price + price * rate // 100 for price in query["prices"]])
                return results
            def solve(data: str) -> str:
                return json.dumps([process(t) for t in json.loads(data)["tests"]])
        ''',
        "mutations": (
            ('update["at"] <= query["at"]', 'update["at"] < query["at"]'),
            ('update["at"] >= latest', 'update["at"] > latest'),
            ('price + price * rate // 100', 'price + (price * rate + 99) // 100'),
        ),
        "public": [
            {"initial":{"A":10},"updates":[{"at":2,"zone":"A","rate":30},{"at":2,"zone":"A","rate":15}],"queries":[{"at":2,"zone":"A","prices":[101,-1]},{"at":1,"zone":"A","prices":[100]}]},
            {"initial":{"X":0,"Y":-10},"updates":[{"at":8,"zone":"Y","rate":8}],"queries":[{"at":9,"zone":"Y","prices":[-11,11]},{"at":8,"zone":"X","prices":[25]}]},
            {"initial":{"A":12},"updates":[],"queries":[{"at":0,"zone":"A","prices":[]},{"at":1,"zone":"A","prices":[-8]}]},
        ],
    },
    "D08": {
        "title": "Cross-zone appointment windows with inclusive clipping",
        "description": "Each test contains local windows [{start: ISO8601 timestamp with numeric UTC offset or Z, seconds: positive integer}] and clip [utc_start, utc_end] ISO8601 timestamps ending Z. Convert all windows to UTC half-open intervals, intersect with the nonempty half-open clip, then merge overlapping OR touching intervals. Return sorted merged [startZ,endZ] strings at whole-second precision; discard empty intersections. Intervals may cross date/year boundaries and daylight-saving dates; offsets are explicit, so no zone-name lookup.",
        "reference": '''
            import json
            from datetime import datetime, timedelta, timezone
            def process(test):
                lower = datetime.fromisoformat(test["clip"][0].replace("Z", "+00:00"))
                upper = datetime.fromisoformat(test["clip"][1].replace("Z", "+00:00"))
                spans = []
                for item in test["windows"]:
                    start = datetime.fromisoformat(item["start"]).astimezone(timezone.utc)
                    end = start + timedelta(seconds=item["seconds"])
                    left, right = max(start, lower), min(end, upper)
                    if left < right:
                        spans.append((left, right))
                merged = []
                for left, right in sorted(spans):
                    if merged and left <= merged[-1][1]:
                        merged[-1] = (merged[-1][0], max(merged[-1][1], right))
                    else:
                        merged.append((left, right))
                return [[a.strftime("%Y-%m-%dT%H:%M:%SZ"), b.strftime("%Y-%m-%dT%H:%M:%SZ")] for a, b in merged]
            def solve(data: str) -> str:
                return json.dumps([process(t) for t in json.loads(data)["tests"]])
        ''',
        "mutations": (
            ('left < right:', 'left <= right:'),
            ('left <= merged[-1][1]', 'left < merged[-1][1]'),
            ('max(merged[-1][1], right)', 'right'),
        ),
        "public": [
            {"clip":["2025-01-01T00:00:00Z","2025-01-01T05:00:00Z"],"windows":[{"start":"2024-12-31T23:30:00-01:00","seconds":3600},{"start":"2025-01-01T02:00:00+00:00","seconds":7200}]},
            {"clip":["2024-02-29T00:00:00Z","2024-03-01T00:00:00Z"],"windows":[{"start":"2024-02-29T01:00:00+01:00","seconds":600},{"start":"2024-02-29T01:10:00+01:00","seconds":600}]},
            {"clip":["2025-07-01T10:00:00Z","2025-07-01T11:00:00Z"],"windows":[{"start":"2025-07-01T12:00:00+01:00","seconds":60}]},
        ],
    },
    "D09": {
        "title": "Unicode-normalized LRU identity cache with invalidation",
        "description": "A test provides capacity >= 1 and operations add(word), remove(word), snapshot. Equality uses Unicode NFC normalization followed by casefold. On add, replace an already-present identity with the supplied original spelling AND move it to newest position. If over capacity, evict oldest. remove deletes the normalized identity if present. snapshot returns currently stored ORIGINAL spellings oldest-to-newest; return snapshots in order.",
        "reference": '''
            import json
            import unicodedata
            from collections import OrderedDict
            def identity(value):
                return unicodedata.normalize("NFC", value).casefold()
            def process(t):
                cache = OrderedDict()
                snapshots = []
                for op in t["operations"]:
                    kind = op["op"]
                    if kind == "add":
                        key = identity(op["word"])
                        if key in cache:
                            cache.pop(key)
                        cache[key] = op["word"]
                        if len(cache) > t["capacity"]:
                            cache.popitem(last=False)
                    elif kind == "remove":
                        cache.pop(identity(op["word"]), None)
                    else:
                        snapshots.append(list(cache.values()))
                return snapshots
            def solve(data: str) -> str:
                return json.dumps([process(t) for t in json.loads(data)["tests"]], ensure_ascii=False)
        ''',
        "mutations": (
            ('cache.pop(key)', 'pass'),
            ('cache.popitem(last=False)', 'cache.popitem(last=True)'),
            ('cache.pop(identity(op["word"]), None)', 'cache.pop(op["word"], None)'),
        ),
        "public": [
            {"capacity":2,"operations":[{"op":"add","word":"Straße"},{"op":"add","word":"x"},{"op":"add","word":"STRASSE"},{"op":"snapshot"},{"op":"remove","word":"straße"},{"op":"snapshot"}]},
            {"capacity":1,"operations":[{"op":"add","word":"café"},{"op":"add","word":"café"},{"op":"snapshot"}]},
            {"capacity":3,"operations":[{"op":"remove","word":"missing"},{"op":"snapshot"},{"op":"add","word":"Σ"},{"op":"add","word":"ς"},{"op":"snapshot"}]},
        ],
    },
    "D10": {
        "title": "Sliding-window statistics with duplicate-sensitive medians",
        "description": "A test provides positive window and a stream of signed integer values. After ingesting each value, retain at most the latest window values and emit [count, sum, lower_median, distinct_count]. The lower median is sorted_values[(count-1)//2]. Zero, negatives, duplicates and window size one must work. No output can depend on previous tests.",
        "reference": '''
            import json
            from collections import deque
            def process(test):
                window = deque()
                results = []
                for value in test["values"]:
                    window.append(value)
                    if len(window) > test["window"]:
                        window.popleft()
                    ordered = sorted(window)
                    middle = ordered[(len(ordered) - 1) // 2]
                    results.append([len(window), sum(window), middle, len(set(window))])
                return results
            def solve(data: str) -> str:
                return json.dumps([process(t) for t in json.loads(data)["tests"]])
        ''',
        "mutations": (
            ('window.popleft()', 'window.pop()'),
            ('(len(ordered) - 1) // 2', 'len(ordered) // 2'),
            ('len(set(window))', 'len(window)'),
        ),
        "public": [
            {"window":3,"values":[3,2,2,-1,7]},
            {"window":1,"values":[-4,-4,9]},
            {"window":4,"values":[9,0,0,9,0]},
        ],
    },
})

_install_v3_specs()
