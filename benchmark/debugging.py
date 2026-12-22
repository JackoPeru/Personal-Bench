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
import inspect
import json
import random
import re
import textwrap
import unicodedata
from collections import deque
from typing import Any


_VERSION = "4.0"
_SANDBOX_TIMEOUT = 8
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
        "timeout": 600,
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
    result = _run_candidate(source, cases, _SANDBOX_TIMEOUT)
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


def _v4_d01(t):
    values = sorted(t["values"])
    result = []
    for op in t["operations"]:
        kind = op["op"]
        if kind == "add":
            values.append(op["x"])
            values.sort()
        elif kind == "remove":
            if op["x"] in values:
                values.remove(op["x"])
        elif kind == "shift":
            values = [x + op["delta"] for x in values]
        elif kind == "scale":
            values = sorted(x * op["factor"] for x in values)
        elif kind == "rank":
            result.append(sum(x < op["x"] for x in values))
        elif kind == "sum":
            result.append(sum(x for x in values if op["lo"] <= x <= op["hi"]))
        else:
            k = op["k"]
            result.append(values[k] if 0 <= k < len(values) else None)
    return result


def _v4_d02(t):
    balances = t["opening"].copy()
    rejected, frames, result = 0, [], []
    for op in t["operations"]:
        kind = op["op"]
        if kind == "begin":
            frames.append((balances.copy(), rejected))
        elif kind == "rollback":
            balances, rejected = frames.pop()
        elif kind == "commit":
            frames.pop()
        elif kind == "transfer":
            src, dst, amount = op["src"], op["dst"], op["amount"]
            if balances[src] < amount:
                rejected += 1
            else:
                balances[src] -= amount
                balances[dst] += amount
        else:
            result.append([balances.copy(), rejected, len(frames)])
    return result


def _v4_d03(t):
    groups = {}
    for i, block in enumerate(t["blocks"]):
        for raw in block:
            value = int(raw) + t["offsets"][i]
            key = value % t["modulus"]
            if key not in groups:
                groups[key] = [raw, 0, set()]
            groups[key][1] += value
            groups[key][2].add(i)
    rows = [[key, total, raw, sorted(origins)]
            for key, (raw, total, origins) in groups.items()
            if len(origins) >= t["min_blocks"]]
    return sorted(rows, key=lambda x: (-x[1], x[0]))[:t["take"]]


def _v4_d04(t):
    grid = [list(row) for row in t["grid"]]
    h, w = len(grid), len(grid[0])
    steps = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if t["diagonal"]:
        steps += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    def components():
        labels, sizes = {}, []
        for r in range(h):
            for c in range(w):
                if grid[r][c] != "." or (r, c) in labels:
                    continue
                label, todo, size = len(sizes), [(r, c)], 0
                labels[r, c] = label
                while todo:
                    a, b = todo.pop()
                    size += 1
                    for dr, dc in steps:
                        x, y = a + dr, b + dc
                        if t["wrap"]:
                            x, y = x % h, y % w
                        if (0 <= x < h and 0 <= y < w and grid[x][y] == "."
                                and (x, y) not in labels):
                            labels[x, y] = label
                            todo.append((x, y))
                sizes.append(size)
        return labels, sizes
    result = []
    for op in t["operations"]:
        if op["op"] == "flip":
            r, c = op["r"], op["c"]
            grid[r][c] = "." if grid[r][c] == "#" else "#"
        else:
            labels, sizes = components()
            if op["op"] == "query":
                result.append([len(sizes), max(sizes, default=0)])
            else:
                a, b = tuple(op["a"]), tuple(op["b"])
                same = a in labels and b in labels and labels[a] == labels[b]
                result.append([same, sizes[labels[a]] if same else 0])
    return result


def _v4_d05(t):
    from decimal import Decimal, ROUND_HALF_UP
    cent = Decimal("0.01")
    total = Decimal(t["opening"])
    rates = {k: Decimal(v) for k, v in t["fx"].items()}
    active, result = {}, []
    for op in t["operations"]:
        kind = op["op"]
        if kind == "rate":
            rates[op["currency"]] = Decimal(op["rate"])
        elif kind == "post":
            converted = (Decimal(op["amount"]) * rates[op["currency"]]).quantize(cent, rounding=ROUND_HALF_UP)
            net = converted - Decimal(op["fee"])
            active[op["id"]] = net
            total += net
        elif kind == "void":
            total -= active.pop(op["id"], Decimal(0))
        else:
            rounded = total.quantize(cent, rounding=ROUND_HALF_UP)
            result.append([format(abs(rounded) if rounded == 0 else rounded, ".2f"), len(active)])
    return result


def _v4_d06(t):
    n, limit = t["n"], t["max_hops"]
    edges = [[] for _ in range(n)]
    for a, b, cost in t["edges"]:
        edges[a].append((b, cost))
    recharge, checkpoints = set(t["recharge"]), t["checkpoints"]
    first = int(bool(checkpoints) and checkpoints[0] == t["start"])
    states = {(t["start"], False, first): (0, 1)}
    best = None
    mod = 1000000007
    for hops in range(limit + 1):
        for (v, used, progress), (cost, ways) in states.items():
            if v == t["end"] and progress == len(checkpoints):
                candidate = cost, hops
                if best is None or candidate < best[:2]:
                    best = (*candidate, ways)
                elif candidate == best[:2]:
                    best = (*candidate, (best[2] + ways) % mod)
        following = {}
        for (v, used, progress), (cost, ways) in states.items():
            for w, toll in edges[v]:
                next_progress = progress + int(progress < len(checkpoints) and checkpoints[progress] == w)
                for discount in range(1 if used else 2):
                    key = w, (used or bool(discount)) and w not in recharge, next_progress
                    value = cost + (toll // 2 if discount else toll)
                    old = following.get(key)
                    if old is None or value < old[0]:
                        following[key] = value, ways
                    elif value == old[0]:
                        following[key] = value, (old[1] + ways) % mod
        states = following
    return list(best) if best is not None else None


def _v4_d07(t):
    def invoice(price, tiers):
        remaining, previous, tax = abs(price), 0, 0
        for upper, rate in tiers:
            size = remaining if upper is None else min(remaining, upper - previous)
            tax += size * rate // 100
            remaining -= size
            if not remaining:
                break
            previous = upper
        return price + (tax if price >= 0 else -tax)
    result = []
    for query in t["queries"]:
        rate = t["initial"][query["zone"]]
        latest = None
        for update in t["updates"]:
            if update["zone"] == query["zone"] and update["at"] <= query["at"]:
                if latest is None or update["at"] >= latest:
                    latest, rate = update["at"], update["tiers"]
        result.append([invoice(price, rate) for price in query["prices"]])
    return result


def _v4_d08(t):
    from datetime import datetime, timedelta, timezone
    def parse(s):
        return datetime.fromisoformat(s).astimezone(timezone.utc)
    lo, hi = map(parse, t["clip"])
    events = {lo: [], hi: []}
    for window in t["windows"]:
        a = parse(window["start"])
        b = a + timedelta(seconds=window["seconds"])
        a, b = max(a, lo), min(b, hi)
        if a < b:
            key = (window["kind"], window["source"])
            events.setdefault(a, []).append((key, 1))
            events.setdefault(b, []).append((key, -1))
    active, result, previous = {}, [], None
    for point in sorted(events):
        allowed = sum(count > 0 for (kind, _), count in active.items() if kind == "allow")
        blocked = any(count > 0 for (kind, _), count in active.items() if kind == "block")
        if previous is not None and previous < point and allowed >= t["k"] and not blocked:
            if result and result[-1][1] == previous:
                result[-1][1] = point
            else:
                result.append([previous, point])
        for key, delta in events[point]:
            active[key] = active.get(key, 0) + delta
        previous = point
    return [[a.strftime("%Y-%m-%dT%H:%M:%SZ"), b.strftime("%Y-%m-%dT%H:%M:%SZ")]
            for a, b in result]


def _v4_d09(t):
    import unicodedata
    from collections import OrderedDict
    def key(word):
        return unicodedata.normalize("NFC", word).casefold()
    cache, result = OrderedDict(), []
    for op in t["operations"]:
        now = op["at"]
        for k in list(cache):
            if cache[k][1] <= now:
                del cache[k]
        kind = op["op"]
        if kind == "add":
            k = key(op["word"])
            cache[k] = (op["word"], now + op["ttl"])
            cache.move_to_end(k)
            if len(cache) > t["capacity"]:
                cache.popitem(last=False)
        elif kind == "get":
            k = key(op["word"])
            if k in cache:
                cache.move_to_end(k)
                result.append(cache[k][0])
            else:
                result.append(None)
        elif kind == "remove":
            cache.pop(key(op["word"]), None)
        else:
            result.append([list(value) for value in cache.values()])
    return result


def _v4_d10(t):
    from collections import deque, Counter
    window, result = deque(), []
    for value, weight in t["values"]:
        window.append((value, weight))
        if len(window) > t["window"]:
            window.popleft()
        counts = Counter()
        for x, w in window:
            counts[x] += w
        total = sum(counts.values())
        accumulated = 0
        for x in sorted(counts):
            accumulated += counts[x]
            if accumulated * 2 >= total:
                median = x
                break
        result.append([total, median, len(counts),
                       sum(abs(x - median) * w for x, w in counts.items())])
    return result


def _v4_d11(t):
    result = []
    for k, lo, hi in t["queries"]:
        events = {lo: [], hi + 1: []}
        for layer, intervals in enumerate(t["layers"] + [t["blocked"]]):
            for a, b in intervals:
                a, b = max(a, lo), min(b, hi)
                if a <= b:
                    events.setdefault(a, []).append((layer, 1))
                    events.setdefault(b + 1, []).append((layer, -1))
        counts = [0] * (len(t["layers"]) + 1)
        previous, runs = None, []
        for point in sorted(events):
            if previous is not None and not counts[-1] and sum(x > 0 for x in counts[:-1]) >= k:
                if runs and runs[-1][1] + 1 == previous:
                    runs[-1][1] = point - 1
                else:
                    runs.append([previous, point - 1])
            for layer, delta in events[point]:
                counts[layer] += delta
            previous = point
        result.append(runs)
    return result


def _v4_d12(t):
    import csv
    import io
    import unicodedata
    active = {}
    for order, (kind, id_, word, amount) in enumerate(csv.reader(
            io.StringIO("".join(t["chunks"]), newline=""), delimiter=t["delimiter"])):
        if kind == "put":
            active[id_] = (order, word, int(amount))
        else:
            active.pop(id_, None)
    groups = {}
    for _, word, amount in sorted(active.values()):
        key = unicodedata.normalize("NFC", word).casefold()
        if key not in groups:
            groups[key] = [word, 0, 0]
        groups[key][1] += amount
        groups[key][2] += 1
    eligible = [(key, value) for key, value in groups.items() if value[1] >= t["min_total"]]
    return [v for _, v in sorted(eligible, key=lambda x: (-x[1][1], x[0]))[:t["take"]]]


def _v4_d13(t):
    import heapq
    n = len(t["duration"])
    outgoing, incoming = [dict() for _ in range(n)], [0] * n
    for u, v, lag in t["edges"]:
        if v not in outgoing[u]:
            incoming[v] += 1
        outgoing[u][v] = max(outgoing[u].get(v, -1), lag)
    ready = [i for i in range(n) if not incoming[i]]
    heapq.heapify(ready)
    scores = [t["release"][i] + t["duration"][i] for i in range(n)]
    ways, paths = [1] * n, [(i,) for i in range(n)]
    visited = 0
    while ready:
        u = heapq.heappop(ready)
        visited += 1
        for v, lag in outgoing[u].items():
            score = scores[u] + lag + t["duration"][v]
            path = paths[u] + (v,)
            if score > scores[v]:
                scores[v], ways[v], paths[v] = score, ways[u], path
            elif score == scores[v]:
                ways[v] = (ways[v] + ways[u]) % 1000000007
                paths[v] = min(paths[v], path)
            incoming[v] -= 1
            if not incoming[v]:
                heapq.heappush(ready, v)
    if visited != n:
        return "CYCLE"
    best = max(scores)
    return [best, sum(ways[i] for i in range(n) if scores[i] == best) % 1000000007,
            list(min(paths[i] for i in range(n) if scores[i] == best))]


def _v4_d14(t):
    items = t["items"]
    best = (0, 0, 0, ())
    for mask in range(1 << len(items)):
        chosen = tuple(i for i in range(len(items)) if mask >> i & 1)
        if any(not (mask >> j & 1) for i in chosen for j in items[i]["requires"]):
            continue
        groups = [items[i]["group"] for i in chosen if items[i]["group"]]
        if len(groups) != len(set(groups)):
            continue
        weight = sum(items[i]["weight"] for i in chosen)
        volume = sum(items[i]["volume"] for i in chosen)
        if weight > t["capacity_w"] or volume > t["capacity_v"]:
            continue
        value = sum(items[i]["value"] for i in chosen)
        value += sum(b for i, j, b in t["bonuses"] if mask >> i & 1 and mask >> j & 1)
        candidate = (-value, weight, volume, chosen)
        if candidate < best:
            best = candidate
    return [-best[0], best[1], best[2], list(best[3])]


def _v4_d15(t):
    active, result = {}, []
    for op in t["operations"]:
        if op["op"] == "add":
            active[op["id"]] = (op["start"], op["end"], op["weight"])
        elif op["op"] == "remove":
            del active[op["id"]]
        else:
            lo, hi, threshold = op["start"], op["end"], op["threshold"]
            changes = {lo: 0, hi: 0}
            for a, b, weight in active.values():
                a, b = max(a, lo), min(b, hi)
                if a < b:
                    changes[a] = changes.get(a, 0) + weight
                    changes[b] = changes.get(b, 0) - weight
            total, integral, peak, first, crossing = 0, 0, None, None, None
            points = sorted(changes)
            for i, at in enumerate(points[:-1]):
                total += changes[at]
                integral += total * (points[i+1] - at)
                if peak is None or total > peak:
                    peak, first = total, at
                if crossing is None and total >= threshold:
                    crossing = at
            result.append([peak, first, integral, crossing])
    return result


def _v4_oracle(id_, t):
    """Independent expected values for the bounded generated inputs."""
    if id_ == "D01":
        a, out = list(t["values"]), []
        for op in t["operations"]:
            kind = op["op"]
            if kind == "add":
                a += [op["x"]]
            elif kind == "remove":
                a = a[:a.index(op["x"])] + a[a.index(op["x"])+1:] if op["x"] in a else a
            elif kind in ("shift", "scale"):
                a = [(x + op["delta"] if kind == "shift" else x * op["factor"]) for x in a]
            elif kind == "rank":
                out.append(len([x for x in a if x < op["x"]]))
            elif kind == "sum":
                out.append(sum(x for x in a if op["lo"] <= x <= op["hi"]))
            else:
                ordered, k = sorted(a), op["k"]
                out.append(ordered[k] if 0 <= k < len(a) else None)
        return out
    if id_ == "D02":
        accounts = dict(t["opening"])
        rejected, saves, out = 0, [], []
        for op in t["operations"]:
            kind = op["op"]
            if kind == "transfer":
                src, dst, amount = op["src"], op["dst"], op["amount"]
                if accounts[src] >= amount:
                    accounts = {k: v - amount * (k == src) + amount * (k == dst)
                                for k, v in accounts.items()}
                else:
                    rejected += 1
            elif kind == "begin":
                saves.append((dict(accounts), rejected))
            elif kind == "commit":
                saves = saves[:-1]
            elif kind == "rollback":
                accounts, rejected = saves[-1]
                saves = saves[:-1]
            else:
                out.append([dict(accounts), rejected, len(saves)])
        return out
    if id_ == "D03":
        entries = [(int(raw) + t["offsets"][i], raw, i)
                   for i, block in enumerate(t["blocks"]) for raw in block]
        residues = sorted({value % t["modulus"] for value, _, _ in entries})
        rows = []
        for residue in residues:
            group = [e for e in entries if e[0] % t["modulus"] == residue]
            blocks = sorted({e[2] for e in group})
            if len(blocks) >= t["min_blocks"]:
                rows.append([residue, sum(e[0] for e in group), group[0][1], blocks])
        rows.sort(key=lambda x: (x[1], -x[0]), reverse=True)
        return rows[:t["take"]]
    if id_ == "D04":
        grid = [list(row) for row in t["grid"]]
        h, w, out = len(grid), len(grid[0]), []
        def reachable(start):
            if grid[start[0]][start[1]] != ".":
                return set()
            seen = {start}
            while True:
                added = set()
                for r, c in seen:
                    for x in range(r-1, r+2):
                        for y in range(c-1, c+2):
                            if (x == r and y == c) or (not t["diagonal"] and x != r and y != c):
                                continue
                            if t["wrap"]:
                                a, b = x % h, y % w
                            else:
                                a, b = x, y
                            if 0 <= a < h and 0 <= b < w and grid[a][b] == ".":
                                added.add((a, b))
                if added <= seen:
                    return seen
                seen |= added
        for op in t["operations"]:
            if op["op"] == "flip":
                r, c = op["r"], op["c"]
                grid[r][c] = "#" if grid[r][c] == "." else "."
            elif op["op"] == "connect":
                group = reachable(tuple(op["a"]))
                same = tuple(op["b"]) in group
                out.append([same, len(group) if same else 0])
            else:
                groups = {frozenset(reachable((r, c))) for r in range(h) for c in range(w)
                          if grid[r][c] == "."}
                out.append([len(groups), max(map(len, groups), default=0)])
        return out
    if id_ == "D05":
        from fractions import Fraction
        def rounded_cents(x):
            sign = -1 if x < 0 else 1
            a = abs(x) * 100
            return sign * ((2 * a.numerator + a.denominator) // (2 * a.denominator))
        total = Fraction(t["opening"])
        rates = {k: Fraction(v) for k, v in t["fx"].items()}
        active, out = {}, []
        for op in t["operations"]:
            if op["op"] == "rate":
                rates[op["currency"]] = Fraction(op["rate"])
            elif op["op"] == "post":
                cents = rounded_cents(Fraction(op["amount"]) * rates[op["currency"]])
                active[op["id"]] = Fraction(cents, 100) - Fraction(op["fee"])
                total += active[op["id"]]
            elif op["op"] == "void":
                total -= active.pop(op["id"], 0)
            else:
                cents = rounded_cents(total)
                out.append([("-" if cents < 0 else "") + f"{abs(cents)//100}.{abs(cents)%100:02d}", len(active)])
        return out
    if id_ == "D06":
        from functools import lru_cache
        checkpoints = t["checkpoints"]
        @lru_cache(None)
        def search(v, used, progress, remaining):
            candidates = [(0, 0, 1)] if v == t["end"] and progress == len(checkpoints) else []
            if remaining:
                for a, b, cost in t["edges"]:
                    if a != v:
                        continue
                    p = progress + (progress < len(checkpoints) and checkpoints[progress] == b)
                    for discount in ([False] if used else [False, True]):
                        u = (used or discount) and b not in t["recharge"]
                        tail = search(b, u, p, remaining-1)
                        if tail is not None:
                            candidates.append((tail[0] + (cost//2 if discount else cost), tail[1]+1, tail[2]))
            if not candidates:
                return None
            best = min(x[:2] for x in candidates)
            return (*best, sum(x[2] for x in candidates if x[:2] == best) % 1000000007)
        start = int(bool(checkpoints) and checkpoints[0] == t["start"])
        answer = search(t["start"], False, start, t["max_hops"])
        return list(answer) if answer else None
    if id_ == "D07":
        out = []
        for q in t["queries"]:
            matches = [(u["at"], i, u["tiers"]) for i, u in enumerate(t["updates"])
                       if u["zone"] == q["zone"] and u["at"] <= q["at"]]
            tiers = max(matches)[2] if matches else t["initial"][q["zone"]]
            values = []
            for price in q["prices"]:
                starts = [0] + [upper for upper, _ in tiers[:-1]]
                tax = sum(max(0, min(abs(price), upper if upper is not None else abs(price))-start) * rate // 100
                          for start, (upper, rate) in zip(starts, tiers))
                values.append(price + (tax if price >= 0 else -tax))
            out.append(values)
        return out
    if id_ == "D08":
        from datetime import datetime, timedelta, timezone
        def parse(s):
            return datetime.fromisoformat(s).astimezone(timezone.utc)
        lo, hi = map(parse, t["clip"])
        windows = [(parse(w["start"]), timedelta(seconds=w["seconds"]), w["kind"], w["source"])
                   for w in t["windows"]]
        good = []
        at = lo
        while at < hi:
            active = [(kind, source) for a, duration, kind, source in windows if a <= at < a+duration]
            if len({s for k, s in active if k == "allow"}) >= t["k"] and not any(k == "block" for k, _ in active):
                if good and good[-1][1] == at:
                    good[-1][1] += timedelta(seconds=1)
                else:
                    good.append([at, at + timedelta(seconds=1)])
            at += timedelta(seconds=1)
        return [[a.strftime("%Y-%m-%dT%H:%M:%SZ"), b.strftime("%Y-%m-%dT%H:%M:%SZ")] for a, b in good]
    if id_ == "D09":
        saved, out = [], []
        norm = lambda s: unicodedata.normalize("NFC", s).casefold()
        for op in t["operations"]:
            saved = [x for x in saved if x[1] > op["at"]]
            kind = op["op"]
            if kind in ("add", "remove"):
                saved = [x for x in saved if norm(x[0]) != norm(op["word"])]
            if kind == "add":
                saved = (saved + [[op["word"], op["at"] + op["ttl"]]])[-t["capacity"]:]
            elif kind == "get":
                match = next((x for x in saved if norm(x[0]) == norm(op["word"])), None)
                out.append(match[0] if match else None)
                if match:
                    saved.remove(match)
                    saved.append(match)
            elif kind == "snapshot":
                out.append([x[:] for x in saved])
        return out
    if id_ == "D10":
        out = []
        for i in range(len(t["values"])):
            part = t["values"][max(0, i+1-t["window"]):i+1]
            expanded = sorted(x for x, weight in part for _ in range(weight))
            median = expanded[(len(expanded)-1)//2]
            out.append([len(expanded), median, len({x for x, _ in part}),
                        sum(abs(x-median) for x in expanded)])
        return out
    if id_ == "D11":
        out = []
        for k, lo, hi in t["queries"]:
            points = [x for x in range(lo, hi+1)
                      if sum(any(a <= x <= b for a, b in layer) for layer in t["layers"]) >= k
                      and not any(a <= x <= b for a, b in t["blocked"])]
            runs = []
            for x in points:
                if runs and runs[-1][1] == x-1:
                    runs[-1][1] = x
                else:
                    runs.append([x, x])
            out.append(runs)
        return out
    if id_ == "D12":
        text, delimiter = "".join(t["chunks"]), t["delimiter"]
        rows, fields, field, quoted, i = [], [], [], False, 0
        while i < len(text):
            c = text[i]
            if c == '"':
                if quoted and i+1 < len(text) and text[i+1] == '"':
                    field.append('"')
                    i += 1
                else:
                    quoted = not quoted
            elif not quoted and c == delimiter:
                fields.append("".join(field))
                field = []
            elif not quoted and c in "\r\n":
                fields.append("".join(field))
                rows.append(fields)
                fields, field = [], []
                if c == "\r" and i+1 < len(text) and text[i+1] == "\n":
                    i += 1
            else:
                field.append(c)
            i += 1
        if fields or field:
            rows.append(fields + ["".join(field)])
        active = {}
        for index, (kind, id_, word, amount) in enumerate(rows):
            if kind == "put":
                active[id_] = (index, word, int(amount))
            else:
                active.pop(id_, None)
        keys = {}
        for _, word, amount in sorted(active.values()):
            key = unicodedata.normalize("NFC", word).casefold()
            keys.setdefault(key, [word, 0, 0])
            keys[key][1] += amount
            keys[key][2] += 1
        return [v for k, v in sorted(keys.items(), key=lambda x: (-x[1][1], x[0]))
                if v[1] >= t["min_total"]][:t["take"]]
    if id_ == "D13":
        n = len(t["duration"])
        edge = {}
        for a, b, lag in t["edges"]:
            edge[a, b] = max(edge.get((a, b), -1), lag)
        found = []
        def walk(v, path, score):
            if v in path:
                raise ValueError()
            path = path + (v,)
            found.append((score, path))
            for (a, b), lag in edge.items():
                if a == v:
                    walk(b, path, score + lag + t["duration"][b])
        try:
            for v in range(n):
                walk(v, (), t["release"][v] + t["duration"][v])
        except ValueError:
            return "CYCLE"
        best = max(x[0] for x in found)
        paths = [path for score, path in found if score == best]
        return [best, len(paths) % 1000000007, list(min(paths))]
    if id_ == "D14":
        from itertools import combinations
        items = t["items"]
        candidates = []
        for size in range(len(items)+1):
            for chosen in combinations(range(len(items)), size):
                members = set(chosen)
                if any(not set(items[i]["requires"]) <= members for i in chosen):
                    continue
                groups = [items[i]["group"] for i in chosen if items[i]["group"]]
                if len(groups) != len(set(groups)):
                    continue
                w = sum(items[i]["weight"] for i in chosen)
                v = sum(items[i]["volume"] for i in chosen)
                if w <= t["capacity_w"] and v <= t["capacity_v"]:
                    value = sum(items[i]["value"] for i in chosen)
                    value += sum(b for i, j, b in t["bonuses"] if i in members and j in members)
                    candidates.append((-value, w, v, chosen))
        value, w, v, chosen = min(candidates)
        return [-value, w, v, list(chosen)]
    if id_ == "D15":
        active, out = {}, []
        for op in t["operations"]:
            if op["op"] == "add":
                active[op["id"]] = op
            elif op["op"] == "remove":
                del active[op["id"]]
            else:
                times = list(range(op["start"], op["end"]))
                totals = [sum(x["weight"] for x in active.values() if x["start"] <= v < x["end"])
                          for v in times]
                peak = max(totals)
                crossing = next((v for v, total in zip(times, totals) if total >= op["threshold"]), None)
                out.append([peak, times[totals.index(peak)], sum(totals), crossing])
        return out
    raise KeyError(id_)


_V4_CONTRACTS = {
    "D01": ("Ordered multiset under affine updates",
        "Each test has values and operations. add(x) inserts one occurrence; remove(x) "
        "removes one if present. shift(delta) adds delta to EVERY element; scale(factor) "
        "multiplies every element, including negative or zero factors. rank(x) counts "
        "elements strictly less than x; sum(lo,hi) sums values in the inclusive range "
        "(0 if reversed); select(k) returns the zero-based sorted element or null. "
        "Return query answers in order. Duplicates remain distinct.",
        (('values = [x + op["delta"] for x in values]', 'values = [x - op["delta"] for x in values]'),
         ('sorted(x * op["factor"] for x in values)', 'list(x * op["factor"] for x in values)'),
         ('op["lo"] <= x <= op["hi"]', 'op["lo"] <= x < op["hi"]'))),
    "D02": ("Transactional multi-account transfers",
        "Each test starts with opening, a map of account names to nonnegative integer balances. "
        "Operations are begin, commit, rollback, transfer(src,dst,amount>0), and get. A transfer "
        "moves amount atomically if src has enough, including when src equals dst. Otherwise "
        "it increments a rejected counter and changes no balance. begin saves all balances "
        "and the rejected counter. rollback restores both and closes the latest savepoint; "
        "commit closes it while retaining changes. Nesting is valid. get returns "
        "[balances_map,rejected_counter,savepoint_depth]. Return get answers in order.",
        (('frames.append((balances.copy(), rejected))', 'frames.append((balances, rejected))'),
         ('balances, rejected = frames.pop()', 'balances, _ = frames.pop()'),
         ('if balances[src] < amount:', 'if balances[src] <= amount:'))),
    "D03": ("Residue joins with offset and provenance",
        "Each test has blocks of signed decimal strings, offsets (one integer per block), "
        "positive modulus, min_blocks, and take. For each string compute value=int(string)+"
        "its block offset, then group by value modulo modulus (nonnegative remainder). "
        "Keep groups occurring in at least min_blocks DISTINCT blocks. Each row is "
        "[residue,sum_of_adjusted_values,first_original_spelling_in_input_order,sorted_block_indices]. "
        "Sort by descending sum then ascending residue; return at most take rows.",
        (('key = value % t["modulus"]', 'key = abs(value) % t["modulus"]'),
         ('groups[key][1] += value', 'groups[key][1] += int(raw)'),
         ('(-x[1], x[0])', '(-x[1], -x[0])'))),
    "D04": ("Wrapped and diagonal grid connectivity",
        "Each test contains a nonempty rectangular grid of '.' open and '#' blocked, booleans "
        "diagonal and wrap, and operations. Open cells connect orthogonally, plus diagonals "
        "when diagonal is true. When wrap is true both axes wrap. flip(r,c) toggles a cell. "
        "query returns [number_of_open_components,largest_size_or_0]. connect(a,b), with "
        "coordinates [r,c], returns [whether_connected,component_size_if_connected_else_0]; "
        "blocked endpoints are never connected. Return query and connect answers in order.",
        (('if t["diagonal"]:', 'if False:'),
         ('if t["wrap"]:', 'if False:'),
         ('same = a in labels and b in labels and labels[a] == labels[b]',
          'same = a in labels and b in labels and labels[a] != labels[b]'))),
    "D05": ("Historical-rate ledger with voids",
        "Each test has opening (base decimal), fx (currency to base decimal rate), and "
        "operations. rate(currency,rate) replaces that currency's rate. post(id,currency,"
        "amount,fee) has a globally unique id: multiply signed amount by the CURRENT rate, "
        "round converted amount to cents ROUND_HALF_UP, subtract base-currency fee, and "
        "record that net. void(id) reverses the exact original net including fee; unknown "
        "or already voided IDs do nothing. get returns [balance_as_two_decimal_string,"
        "number_of_active_posts]. Round final balance HALF_UP and render zero as 0.00. "
        "Return get results in order. Use exact decimal arithmetic.",
        (('converted = (Decimal(op["amount"]) * rates[op["currency"]]).quantize(cent, rounding=ROUND_HALF_UP)',
          'converted = (Decimal(op["amount"]) * rates[op["currency"]]).quantize(cent, rounding="ROUND_HALF_EVEN")'),
         ('total -= active.pop(op["id"], Decimal(0))', 'total -= active.get(op["id"], Decimal(0))'),
         ('net = converted - Decimal(op["fee"])', 'net = converted + Decimal(op["fee"])'))),
    "D06": ("Checkpoint route with rechargeable discounts",
        "Each test has n vertices, directed edges [u,v,nonnegative_toll], start, end, "
        "max_hops, recharge vertices, and an ordered checkpoints list. Walks may repeat "
        "vertices. Visiting the next checkpoint advances by one, at most once per arrival; "
        "start counts as one arrival. On an edge pay toll or, if a coupon is available, "
        "floor(toll/2) and consume it. Initially the coupon is available; arriving at a "
        "recharge vertex restores it. Finish at end after all checkpoints within max_hops. "
        "Minimize (cost,hops), count action-distinct walks modulo 1000000007 (parallel "
        "edges and coupon choices distinguish walks). Return [cost,hops,ways] or null.",
        (('toll // 2', '(toll + 1) // 2'),
         ('(used or bool(discount)) and w not in recharge', '(used or bool(discount))'),
         ('checkpoints[progress] == w', 'w in checkpoints'))),
    "D07": ("Effective progressive tariffs",
        "Each test has initial mapping zones to tier schedules, updates [{at,zone,tiers}], "
        "and queries [{at,zone,prices}]. A schedule lists [exclusive_upper,integer_percent] "
        "tiers with strictly increasing positive bounds and a final null upper. At query "
        "time use the update for that zone with greatest at <= query at, last input update "
        "wins ties; otherwise use initial. For each price, apply the schedule to its "
        "absolute value: each tier contributes floor(tier_amount*rate/100), rounded "
        "separately. Return price plus tax for nonnegative price, price minus tax for "
        "negative price. Preserve query and price order.",
        (('tax += size * rate // 100', 'tax += (size * rate + 99) // 100'),
         ('update["at"] >= latest', 'update["at"] > latest'),
         ('tax if price >= 0 else -tax', 'tax'))),
    "D08": ("Time-zone quorum with blackout windows",
        "Each test has clip [UTC_start,UTC_end], positive k, and windows with start (ISO8601 "
        "explicit offset or Z), seconds (positive), kind ('allow' or 'block'), source. "
        "Convert to UTC half-open intervals. Inside the half-open clip, retain time when "
        "at least k DISTINCT sources allow and no block is active. Repeated overlapping "
        "allows by one source count once. Merge touching retained intervals. Return sorted "
        "[startZ,endZ] pairs, whole-second UTC timestamps. Intervals may cross dates.",
        (('sum(count > 0 for (kind, _), count in active.items() if kind == "allow")',
          'sum(count for (kind, _), count in active.items() if kind == "allow")'),
         ('and allowed >= t["k"] and not blocked:', 'and allowed >= t["k"] and blocked:'),
         ('a, b = max(a, lo), min(b, hi)', 'a, b = max(a, lo), b'))),
    "D09": ("Unicode LRU cache with expiration",
        "Each test has positive capacity and operations with nondecreasing integer at times. "
        "Before EACH operation remove entries whose expiration <= at. Identity is NFC "
        "normalization then casefold. add(word,ttl>=0) replaces the identity with this "
        "original spelling and expiration at+ttl, moving it to newest; evict oldest if "
        "over capacity. get(word) returns the stored original spelling or null and moves "
        "hits to newest without refreshing expiration. remove(word) deletes if present. "
        "snapshot returns [spelling,expires_at] pairs oldest to newest. Return get and "
        "snapshot results in order. Operations at the same time run in input order.",
        (('cache[k][1] <= now', 'cache[k][1] < now'),
         ('cache.move_to_end(k)\n                result.append(cache[k][0])',
          'result.append(cache[k][0])'),
         ('cache.popitem(last=False)', 'cache.popitem(last=True)'))),
    "D10": ("Weighted sliding-window deviation",
        "Each test has positive window and values [[signed_value,positive_weight],...]. "
        "After each entry keep at most the latest window ENTRIES. Return "
        "[total_weight,weighted_lower_median,distinct_value_count,weighted_absolute_deviation]. "
        "The median is the smallest value whose cumulative weight times 2 is >= total "
        "weight. Deviation is sum(weight*abs(value-median)). Return one result per entry.",
        (('window.popleft()', 'window.pop()'),
         ('accumulated * 2 >= total', 'accumulated * 2 > total'),
         ('sum(abs(x - median) * w for x, w in counts.items())',
          'sum(abs(x - median) for x, w in counts.items())'))),
    "D11": ("Layer quorum with blocked integer ranges",
        "Each test has layers, each a list of inclusive integer [a,b] intervals, blocked "
        "inclusive intervals, and queries [k,lo,hi] with lo<=hi and 1<=k<=number of layers. "
        "For each query return sorted maximal inclusive integer runs in [lo,hi] covered "
        "by at least k DISTINCT layers and no blocked interval. Multiple intervals in one "
        "layer count once. Merge adjacent integers. Return results in query order.",
        (('counts[layer] += delta', 'counts[layer] = delta'),
         ('sum(x > 0 for x in counts[:-1]) >= k', 'sum(x > 0 for x in counts[:-1]) > k'),
         ('a, b = max(a, lo), min(b, hi)', 'a, b = max(a, lo), min(b, hi - 1)'))),
    "D12": ("Chunked CSV upsert aggregation",
        "Concatenate chunks exactly, then parse valid CSV with delimiter ',' or ';'. Records "
        "have four fields [op,id,word,amount]; put replaces id with word and signed integer "
        "amount, del removes id if present (other fields ignored). An overwritten id takes "
        "its new record's position. Group active IDs by NFC(word).casefold(). For each "
        "group keep the first original spelling among CURRENT records in input order, "
        "sum amounts and count IDs. Filter by sum >= min_total; sort by descending sum "
        "then ascending normalized key; take at most take rows [spelling,sum,count]. "
        "Quoted delimiters, doubled quotes, CRLF and embedded newlines are valid.",
        (('active[id_] = (order, word, int(amount))', 'active.setdefault(id_, (order, word, int(amount)))'),
         ('value[1] >= t["min_total"]', 'value[1] > t["min_total"]'),
         ('unicodedata.normalize("NFC", word).casefold()', 'unicodedata.normalize("NFC", word).lower()'))),
    "D13": ("Critical path with releases and edge lags",
        "Each test has nonempty duration and release arrays of nonnegative integers and "
        "edges [u,v,nonnegative_lag]. For parallel u->v edges retain the maximum lag; "
        "any directed cycle yields CYCLE. A path may start or stop at any vertex. Its score "
        "is release[first] + sum(vertex durations) + sum(edge lags). Return "
        "[maximum_score,number_of_distinct_maximizing_vertex_paths_mod_1000000007,"
        "lexicographically_smallest_maximizing_vertex_path]. Singleton paths count.",
        (('max(outgoing[u].get(v, -1), lag)', 'lag'),
         ('score = scores[u] + lag + t["duration"][v]', 'score = scores[u] + t["duration"][v]'),
         ('paths[v] = min(paths[v], path)', 'paths[v] = max(paths[v], path)'))),
    "D14": ("Portfolio optimization with signed pair bonuses",
        "Each test has capacity_w, capacity_v, items [{weight,volume,value,requires,group}], "
        "and bonuses [[i,j,signed_bonus]]. Select a subset within both capacities. Every "
        "selected item's requires indices must also be selected (cycles allowed). A "
        "positive group permits at most one selected item; group 0 is unrestricted. "
        "Add each bonus if both endpoints are selected. Values and bonuses can be negative. "
        "Maximize total value, then minimize weight, then volume, then lexicographically "
        "minimize the sorted selected indices. Empty subset is allowed. Return "
        "[value,weight,volume,indices].",
        (('if any(not (mask >> j & 1) for i in chosen for j in items[i]["requires"]):',
          'if any(mask >> j & 1 for i in chosen for j in items[i]["requires"]):'),
         ('value += sum(b for i, j, b in t["bonuses"] if mask >> i & 1 and mask >> j & 1)',
          'value -= sum(b for i, j, b in t["bonuses"] if mask >> i & 1 and mask >> j & 1)'),
         ('candidate = (-value, weight, volume, chosen)', 'candidate = (-value, volume, weight, chosen)'))),
    "D15": ("Signed interval load and threshold crossings",
        "Each test has operations over active intervals. add(id,start,end,weight) registers "
        "an inactive ID with signed integer weight on half-open [start,end), start<end. "
        "remove(id) deletes a currently active ID. query(start,end,threshold) uses a "
        "nonempty half-open integer-time window. Total load at t is the sum of active "
        "weights covering t, zero if none. Return [peak_load,earliest_time_of_peak,"
        "sum_of_load_over_integer_times,earliest_time_with_load>=threshold_or_null]. "
        "A fully covered window can have a negative peak. Return query results in order.",
        (('changes[b] = changes.get(b, 0) - weight', 'changes[b] = changes.get(b, 0) + weight'),
         ('peak is None or total > peak', 'peak is None or total >= peak'),
         ('crossing is None and total >= threshold', 'crossing is None and total > threshold'))),
}


def _v4_random_test(id_, rng, index):
    small = index < 0
    r = rng.randint
    if id_ == "D01":
        x = r(-20, 20)
        delta = r(1, 8)
        edge = -2 * (x + delta)
        if edge == 0:
            x += 1
            edge = -2 * (x + delta)
        ops = [{"op": "shift", "delta": delta}, {"op": "scale", "factor": -2},
               {"op": "sum", "lo": edge, "hi": edge},
               {"op": "sum", "lo": -100, "hi": 100}, {"op": "select", "k": 0},
               {"op": "rank", "x": x}, {"op": "remove", "x": x},
               {"op": "add", "x": x}, {"op": "scale", "factor": rng.choice((-1, 0, 2))},
               {"op": "sum", "lo": 0, "hi": 0}, {"op": "select", "k": r(-1, 6)}]
        for _ in range(3 if small else 12):
            kind = rng.choice(("add", "remove", "shift", "scale", "rank", "sum", "select"))
            args = {"add": {"x": r(-30, 30)}, "remove": {"x": x}, "shift": {"delta": r(-5, 5)},
                    "scale": {"factor": rng.choice((-2, -1, 0, 1, 2))}, "rank": {"x": r(-10, 10)},
                    "sum": {"lo": r(-15, 15), "hi": r(-15, 15)}, "select": {"k": r(-2, 8)}}
            ops.append({"op": kind, **args[kind]})
        return {"values": [x, x, x+1, 0] + [r(-20, 20) for _ in range(r(0, 5))], "operations": ops}
    if id_ == "D02":
        a = r(2, 25)
        ops = [{"op": "begin"}, {"op": "transfer", "src": "a", "dst": "b", "amount": a},
               {"op": "begin"}, {"op": "transfer", "src": "a", "dst": "c", "amount": 1},
               {"op": "get"}, {"op": "commit"}, {"op": "get"}, {"op": "rollback"},
               {"op": "get"}, {"op": "transfer", "src": "a", "dst": "a", "amount": a},
               {"op": "get"}]
        depth = 0
        for _ in range(4 if small else 15):
            kind = rng.choice(("begin", "transfer", "transfer", "get", "commit", "rollback"))
            if kind == "begin":
                depth += 1
            elif kind in ("commit", "rollback"):
                if not depth:
                    kind = "get"
                else:
                    depth -= 1
            if kind == "transfer":
                ops.append({"op": kind, "src": rng.choice("abc"), "dst": rng.choice("abc"), "amount": r(1, 30)})
            else:
                ops.append({"op": kind})
        ops.extend({"op": "rollback"} for _ in range(depth))
        ops.append({"op": "get"})
        return {"opening": {"a": a, "b": r(0, 20), "c": r(0, 20)}, "operations": ops}
    if id_ == "D03":
        modulus = 3 if index % 3 == 0 else r(2, 10)
        offsets = [r(-8, 8) for _ in range(3)]
        if index % 3 == 0:
            values = [[1, 2], [1, 2], [1, -1]]
        else:
            values = [[r(-20, 20) for _ in range(r(3, 8))] for _ in offsets]
        blocks = [[f"{v-offsets[i]:+05d}" if rng.random() < .5 else str(v-offsets[i])
                   for v in group] for i, group in enumerate(values)]
        return {"blocks": blocks, "offsets": offsets, "modulus": modulus,
                "min_blocks": 2 if index % 3 == 0 else r(1, 3), "take": r(2, 8)}
    if id_ == "D04":
        h, w = (3, 3) if small else (r(2, 6), r(2, 6))
        grid = ["".join(rng.choice(".#") for _ in range(w)) for _ in range(h)]
        ops = [{"op": "query"}, {"op": "connect", "a": [0, 0], "b": [h-1, w-1]}]
        for _ in range(4 if small else 12):
            kind = rng.choice(("flip", "flip", "query", "connect"))
            if kind == "flip":
                ops.append({"op": kind, "r": r(0, h-1), "c": r(0, w-1)})
            elif kind == "connect":
                ops.append({"op": kind, "a": [r(0, h-1), r(0, w-1)], "b": [r(0, h-1), r(0, w-1)]})
            else:
                ops.append({"op": kind})
        return {"grid": grid, "diagonal": bool(index % 2), "wrap": bool(index % 3), "operations": ops}
    if id_ == "D05":
        ops = [{"op": "post", "id": "p0", "currency": "USD", "amount": "1", "fee": "0.01"},
               {"op": "get"}, {"op": "rate", "currency": "USD", "rate": "1.25"},
               {"op": "void", "id": "p0"}, {"op": "void", "id": "p0"}, {"op": "get"}]
        for i in range(1, 4 if small else 10):
            ops.extend([{"op": "post", "id": f"p{i}", "currency": rng.choice(("USD", "EUR")),
                         "amount": f"{r(-30, 30)}.{r(0, 999):03d}", "fee": f"0.{r(0, 9):02d}"},
                        {"op": "rate", "currency": rng.choice(("USD", "EUR")), "rate": rng.choice(("0.995", "1.105", "2.5"))},
                        {"op": "void", "id": f"p{r(0, i)}"}, {"op": "get"}])
        return {"opening": f"{r(-20, 20)}.00", "fx": {"USD": "1.005", "EUR": "1"}, "operations": ops}
    if id_ == "D06":
        n = 5 if small else r(4, 7)
        edges = [[0, 1, 3], [1, 2, 5], [2, n-1, 7], [0, n-1, 30]]
        edges += [[0, 2, 1], [2, 1, 1], [1, n-1, 1]]
        edges.extend([r(0, n-1), r(0, n-1), r(0, 14)] for _ in range(3 if small else 8))
        return {"n": n, "edges": edges, "start": 0, "end": n-1,
                "max_hops": 4 if small else r(3, 6), "recharge": [1, 2] if index % 2 else [1],
                "checkpoints": [1, 2] if index % 3 else [1]}
    if id_ == "D07":
        def tiers():
            return [[r(2, 8), r(-10, 25)], [r(9, 20), r(-10, 25)], [None, r(-10, 25)]]
        at = r(-10, 10)
        return {"initial": {"A": tiers(), "B": tiers()},
                "updates": [{"at": at, "zone": "A", "tiers": tiers()},
                            {"at": at-2, "zone": "A", "tiers": tiers()},
                            {"at": at, "zone": "A", "tiers": tiers()},
                            {"at": at+2, "zone": "B", "tiers": tiers()}],
                "queries": [{"at": time, "zone": zone, "prices": [-27, -8, 0, 7, 21, r(-100, 100)]}
                            for time, zone in ((at, "A"), (at-1, "A"), (at+3, "B"), (at-3, "B"))]}
    if id_ == "D08":
        from datetime import datetime, timedelta, timezone
        base = datetime(2024, 12, 31, 23, 59, 40, tzinfo=timezone.utc) + timedelta(days=r(0, 800))
        def stamp(seconds, offset=0):
            return (base + timedelta(seconds=seconds)).astimezone(
                timezone(timedelta(minutes=offset))).isoformat(timespec="seconds")
        windows = [{"start": stamp(-10, 120), "seconds": 50, "kind": "allow", "source": "a"},
                   {"start": stamp(5, -180), "seconds": 40, "kind": "allow", "source": "a"},
                   {"start": stamp(10, 330), "seconds": 50, "kind": "allow", "source": "b"},
                   {"start": stamp(25), "seconds": 5, "kind": "block", "source": "z"}]
        for _ in range(2 if small else 6):
            windows.append({"start": stamp(r(-20, 70), rng.choice((-300, 0, 60, 330))),
                            "seconds": r(1, 30), "kind": rng.choice(("allow", "allow", "block")),
                            "source": rng.choice("abc")})
        return {"clip": [stamp(0), stamp(65)], "k": 2 if index % 3 else 1, "windows": windows}
    if id_ == "D09":
        at = r(-20, 20)
        ops = [{"op": "add", "at": at, "word": "Straße", "ttl": 3},
               {"op": "add", "at": at, "word": "b", "ttl": 8},
               {"op": "get", "at": at+1, "word": "STRASSE"},
               {"op": "add", "at": at+1, "word": "c", "ttl": 4},
               {"op": "snapshot", "at": at+2}, {"op": "get", "at": at+3, "word": "straße"},
               {"op": "add", "at": at+3, "word": "café", "ttl": 0},
               {"op": "add", "at": at+3, "word": "cafe\u0301", "ttl": 4},
               {"op": "snapshot", "at": at+3}]
        at += 3
        for _ in range(3 if small else 12):
            at += r(0, 3)
            kind = rng.choice(("add", "get", "remove", "snapshot"))
            op = {"op": kind, "at": at}
            if kind != "snapshot":
                op["word"] = rng.choice(("Σ", "ς", "Straße", "STRASSE", "café", "b", "c"))
            if kind == "add":
                op["ttl"] = r(0, 8)
            ops.append(op)
        return {"capacity": 2 if index % 2 else 3, "operations": ops}
    if id_ == "D10":
        values = [[0, 1], [9, 1], [9, 3], [-3, 2]]
        values.extend([rng.choice((0, 9, -3, r(-10, 10))), r(1, 6)] for _ in range(4 if small else 20))
        return {"window": r(2, 8), "values": values}
    if id_ == "D11":
        x = r(-12, 0)
        layers = [[[x, x+8], [x+2, x+5]], [[x+3, x+10]], [[x+5, x+12]]]
        return {"layers": layers, "blocked": [[x+6, x+6], [x+10, x+11]],
                "queries": [[1, x, x+12], [2, x+2, x+10], [3, x+4, x+8],
                            [r(1, 3), x+r(0, 5), x+r(7, 15)]]}
    if id_ == "D12":
        import csv
        import io
        delimiter = rng.choice((",", ";"))
        rows = [["put", "a", "old", "7"], ["put", "a", "x", "4"],
                ["put", "c", "Straße", "3"], ["put", "d", "STRASSE", "4"],
                ["put", "b", "café", "0"], ["put", "e", "cafe\u0301", "-1"],
                ["put", "f", 'quoted"key\r\n' + delimiter, "2"], ["del", "b", "", ""]]
        for i in range(2 if small else 8):
            rows.append([rng.choice(("put", "put", "del")), rng.choice(("x", "y", "z")),
                         rng.choice(("Σ", "ς", "", "a" + delimiter + "b")), str(r(-5, 8))])
        buf = io.StringIO(newline="")
        csv.writer(buf, delimiter=delimiter, lineterminator="\r\n").writerows(rows)
        text, chunks = buf.getvalue(), []
        while text:
            size = r(1, 6)
            chunks.append(text[:size])
            text = text[size:]
        return {"chunks": chunks, "delimiter": delimiter, "min_total": 7 if index % 2 else r(-3, 5),
                "take": r(2, 8)}
    if id_ == "D13":
        n = 5 if small else r(5, 8)
        d, mid, end, lag, release0 = r(1, 8), r(0, 5), r(0, 4), r(2, 9), r(0, 7)
        duration = [d, d, mid, end, end] + [r(0, 3) for _ in range(n-5)]
        release = [release0, release0, 0, 0, 0] + [r(0, 3) for _ in range(n-5)]
        edges = [[0, 2, lag], [0, 2, 1], [1, 2, lag], [2, 3, 1], [2, 4, 1]]
        edges.extend([a, b, r(0, 3)] for a in range(5, n) for b in range(a+1, n)
                     if rng.random() < .4)
        if index % 7 == 6:
            edges.append([n-1, n-1, 0])
        return {"duration": duration, "release": release, "edges": edges}
    if id_ == "D14":
        n = 7 if small else r(8, 11)
        items = [{"weight": r(1, 5), "volume": r(1, 5), "value": r(-5, 12),
                  "requires": [], "group": r(0, 3)} for _ in range(n)]
        for i in range(1, n):
            if rng.random() < .4:
                items[i]["requires"] = [rng.randrange(i)]
        bonuses = [[a, b, r(-10, 12)] for a in range(n) for b in range(a+1, n)
                   if rng.random() < .18]
        return {"capacity_w": r(5, 14), "capacity_v": r(5, 14), "items": items, "bonuses": bonuses}
    if id_ == "D15":
        x = r(-10, 10)
        ops = [{"op": "add", "id": "a", "start": x, "end": x+5, "weight": -3},
               {"op": "query", "start": x, "end": x+5, "threshold": -3},
               {"op": "add", "id": "b", "start": x+2, "end": x+7, "weight": 4},
               {"op": "query", "start": x-1, "end": x+8, "threshold": 1},
               {"op": "remove", "id": "a"},
               {"op": "add", "id": "a", "start": x-2, "end": x+2, "weight": 4},
               {"op": "query", "start": x-3, "end": x+8, "threshold": 4}]
        active = {"a", "b"}
        for i in range(3 if small else 12):
            if active and rng.random() < .35:
                name = rng.choice(sorted(active))
                active.remove(name)
                ops.append({"op": "remove", "id": name})
            elif rng.random() < .5:
                name = f"n{i}"
                active.add(name)
                start = x + r(-5, 10)
                ops.append({"op": "add", "id": name, "start": start, "end": start+r(1, 9), "weight": r(-5, 5)})
            else:
                start = x + r(-7, 10)
                ops.append({"op": "query", "start": start, "end": start+r(1, 15), "threshold": r(-5, 7)})
        return {"operations": ops}
    raise KeyError(id_)


def _install_v4_specs():
    ids = [f"D{i:02d}" for i in range(1, 16)]
    if set(_V4_CONTRACTS) != set(ids):
        raise RuntimeError("v4 debugging specs must cover D01-D15")
    specs = []
    for id_ in ids:
        title, description, changes = _V4_CONTRACTS[id_]
        function = globals()[f"_v4_d{id_[1:]}"]
        correct = ("import json\n\n" + inspect.getsource(function) + "\n\n"
                   "def solve(data: str) -> str:\n"
                   f"    return json.dumps([{function.__name__}(t) for t in json.loads(data)['tests']], ensure_ascii=False)\n")
        buggy, mutants = correct, []
        for number, (target, replacement) in enumerate(changes, 1):
            if correct.count(target) != 1 or buggy.count(target) != 1:
                raise RuntimeError(f"{id_} v4 mutation {number} has ambiguous anchor")
            mutants.append(correct.replace(target, replacement, 1))
            buggy = buggy.replace(target, replacement, 1)
        for code in (correct, buggy, *mutants):
            compile(code, f"<trusted-v4-{id_}>", "exec")
        public = [_v4_random_test(id_, random.Random(f"NOEMA/v4/public/{id_}/{i}"), i)
                  for i in (-3, -2, -1)]
        specs.append({"id": id_, "title": title, "description": description,
                      "buggy": buggy, "fixed": correct, "negative_mutants": tuple(mutants),
                      "public": public, "difficulty": "expert"})
    global _SPECS, _random_test, _oracle
    _SPECS, _random_test, _oracle = specs, _v4_random_test, _v4_oracle


_install_v4_specs()
