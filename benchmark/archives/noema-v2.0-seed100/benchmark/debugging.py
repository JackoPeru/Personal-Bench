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


_VERSION = "2.0"
_CATEGORY = "debugging"
_PUBLIC_TESTS = 3
_HIDDEN_TESTS = 23
_MAX_SOURCE_BYTES = 64 * 1024


def _source(code: str) -> str:
    return textwrap.dedent(code).strip() + "\n"


def _spec(
    id_: str,
    title: str,
    description: str,
    buggy: str,
    before: str,
    after: str,
    public: list[Any],
    difficulty: str,
) -> dict[str, Any]:
    buggy_source = _source(buggy)
    if buggy_source.count(before) != 1:
        raise RuntimeError(f"{id_}: expected exactly one buggy anchor")
    reference_source = buggy_source.replace(before, after, 1)
    return {
        "id": id_,
        "title": title,
        "description": description,
        "buggy": buggy_source,
        "fixed": reference_source,
        "public": public,
        "difficulty": difficulty,
    }


_SPECS = [
    _spec(
        "D01", "Binary search: missing final element",
        "For each test, return the index of the FIRST occurrence of target "
        "in the sorted integer array values, or -1 if absent.",
        '''
        import json
        def find_first(values, target):
            lo, hi = 0, len(values) - 2
            while lo < hi:
                mid = (lo + hi) // 2
                if values[mid] < target:
                    lo = mid + 1
                else:
                    hi = mid
            return lo if lo < len(values) and values[lo] == target else -1
        def solve(data: str) -> str:
            return json.dumps([find_first(t["values"], t["target"])
                               for t in json.loads(data)["tests"]])
        ''',
        "lo, hi = 0, len(values) - 2",
        "lo, hi = 0, len(values)",
        [{"values": [1, 1, 4, 5], "target": 1},
         {"values": [2, 4, 6], "target": 6},
         {"values": [], "target": 4}],
        "easy",
    ),
    _spec(
        "D02", "Mutable default leaking across batches",
        "Each test is an independent batch of integers. Return the sum of "
        "that batch; no state may carry between batches.",
        '''
        import json
        def batch_sum(items, history=[]):
            history.extend(items)
            return sum(history)
        def solve(data: str) -> str:
            return json.dumps([batch_sum(t) for t in json.loads(data)["tests"]])
        ''',
        "def batch_sum(items, history=[]):",
        "def batch_sum(items, history=None):\n    history = []",
        [[1, 2], [4], []],
        "easy",
    ),
    _spec(
        "D03", "Lexicographic sorting of numbers",
        "Each test is a list of signed integer STRINGS. Sort by numeric "
        "value ascending, preserving the original strings and stable order for ties.",
        '''
        import json
        def solve(data: str) -> str:
            return json.dumps([sorted(t) for t in json.loads(data)["tests"]])
        ''',
        "sorted(t)",
        "sorted(t, key=int)",
        [["8", "12", "-1"], ["09", "9", "-3"], []],
        "easy",
    ),
    _spec(
        "D04", "Shallow copy mutates the original grid",
        "For each test with grid (list of equal-length character arrays) "
        "and mark (a list of [row,col]), return an object with 'original' "
        "(unmodified input grid) and 'modified' (a copy with X at marked cells).",
        '''
        import json
        def change(test):
            grid = test["grid"]
            result = grid[:]
            for row, col in test["mark"]:
                result[row][col] = "X"
            return {"original": grid, "modified": result}
        def solve(data: str) -> str:
            return json.dumps([change(t) for t in json.loads(data)["tests"]])
        ''',
        "result = grid[:]",
        "result = [row[:] for row in grid]",
        [{"grid": [["a", "b"], ["c", "d"]], "mark": [[0, 1]]},
         {"grid": [["q"]], "mark": []},
         {"grid": [["0", "0", "0"]], "mark": [[0, 0], [0, 2]]}],
        "easy",
    ),
    _spec(
        "D05", "Financial arithmetic and rounding",
        "Each test is a list of base-10 money amounts as strings. Sum them "
        "exactly and round to TWO decimal places using ROUND_HALF_UP. "
        "Return a string with exactly two fractional digits, including trailing zeros.",
        '''
        import json
        from decimal import Decimal, ROUND_HALF_UP, ROUND_HALF_EVEN
        def solve(data: str) -> str:
            output = []
            for values in json.loads(data)["tests"]:
                output.append(str(round(sum(float(x) for x in values), 2)))
            return json.dumps(output)
        ''',
        "str(round(sum(float(x) for x in values), 2))",
        'format(sum((Decimal(x) for x in values), Decimal("0")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP), ".2f")',
        [["0.10", "0.20"], ["1.005"], ["-1.005"]],
        "medium",
    ),
    _spec(
        "D06", "DFS mistaken for shortest-path BFS",
        "Each test describes an undirected graph with vertices 0..n-1 and "
        "edges [[u,v],...]. Return the minimum number of edges from start "
        "to end, or -1 if unreachable.",
        '''
        import json
        from collections import deque
        def distance(t):
            adj = [[] for _ in range(t["n"])]
            for u, v in t["edges"]:
                adj[u].append(v)
                adj[v].append(u)
            start, end = t["start"], t["end"]
            seen = {start}
            todo = deque([(start, 0)])
            while todo:
                u, hops = todo.pop()
                if u == end:
                    return hops
                for v in adj[u]:
                    if v not in seen:
                        seen.add(v)
                        todo.append((v, hops + 1))
            return -1
        def solve(data: str) -> str:
            return json.dumps([distance(t) for t in json.loads(data)["tests"]])
        ''',
        "u, hops = todo.pop()",
        "u, hops = todo.popleft()",
        [{"n": 5, "edges": [[0, 1], [0, 2], [2, 3], [3, 4], [1, 4]], "start": 0, "end": 4},
         {"n": 3, "edges": [[0, 1]], "start": 0, "end": 2},
         {"n": 1, "edges": [], "start": 0, "end": 0}],
        "medium",
    ),
    _spec(
        "D07", "Stale memoization under changed configuration",
        "Each test provides rate (integer percentage) and prices (integer "
        "amounts). Return a list of price + floor(price*rate/100). "
        "A new rate must take effect even when a price appeared previously.",
        '''
        import json
        from functools import lru_cache
        RATE = 0
        @lru_cache(None)
        def adjusted(price):
            return price + price * RATE // 100
        def solve(data: str) -> str:
            global RATE
            output = []
            for t in json.loads(data)["tests"]:
                RATE = t["rate"]
                output.append([adjusted(p) for p in t["prices"]])
            return json.dumps(output)
        ''',
        'RATE = t["rate"]',
        'RATE = t["rate"]\n        adjusted.cache_clear()',
        [{"rate": 10, "prices": [100, 250]},
         {"rate": 20, "prices": [100, 250]},
         {"rate": 0, "prices": [100]}],
        "medium",
    ),
    _spec(
        "D08", "Timezone offset applied in reverse",
        "Each test is an ISO-like local timestamp YYYY-MM-DDTHH:MM:SS+HH:MM "
        "or -HH:MM. Return its UTC instant as YYYY-MM-DDTHH:MM:SSZ. "
        "Offsets can cross day and year boundaries.",
        '''
        import json
        from datetime import datetime, timedelta
        def utc(ts):
            local = datetime.strptime(ts[:-6], "%Y-%m-%dT%H:%M:%S")
            sign = 1 if ts[-6] == "+" else -1
            shift = timedelta(hours=int(ts[-5:-3]), minutes=int(ts[-2:]))
            instant = local + sign * shift
            return instant.strftime("%Y-%m-%dT%H:%M:%SZ")
        def solve(data: str) -> str:
            return json.dumps([utc(t) for t in json.loads(data)["tests"]])
        ''',
        "instant = local + sign * shift",
        "instant = local - sign * shift",
        ["2024-01-01T01:00:00+02:00",
         "2023-12-31T23:30:00-01:30",
         "2025-03-15T09:12:03+00:00"],
        "medium",
    ),
    _spec(
        "D09", "Unicode normalization and case folding",
        "Each test is a list of Unicode strings. Keep the first spelling "
        "of each distinct word after NFC normalization and Unicode casefold. "
        "Preserve the original spelling of retained entries.",
        '''
        import json
        import unicodedata
        def unique(values):
            seen, result = set(), []
            for value in values:
                key = value.lower()
                if key not in seen:
                    seen.add(key)
                    result.append(value)
            return result
        def solve(data: str) -> str:
            return json.dumps([unique(t) for t in json.loads(data)["tests"]],
                              ensure_ascii=False)
        ''',
        "key = value.lower()",
        'key = unicodedata.normalize("NFC", value).casefold()',
        [["Straße", "STRASSE", "x"],
         ["café", "cafe\u0301", "CAFE\u0301"],
         ["Σ", "ς", "σ"]],
        "medium",
    ),
    _spec(
        "D10", "Iterator consumed on first traversal",
        "Each test is an integer list. For nonnegative elements only, "
        "return {'count': number_of_elements, 'sum': sum_of_elements}. "
        "Both fields must describe the same elements.",
        '''
        import json
        def summary(values):
            nonnegative = (x for x in values if x >= 0)
            count = sum(1 for _ in nonnegative)
            total = sum(nonnegative)
            return {"count": count, "sum": total}
        def solve(data: str) -> str:
            return json.dumps([summary(t) for t in json.loads(data)["tests"]])
        ''',
        "nonnegative = (x for x in values if x >= 0)",
        "nonnegative = [x for x in values if x >= 0]",
        [[1, -5, 3], [-2, -1], [0, 0, 2]],
        "easy",
    ),
    _spec(
        "D11", "Closed integer intervals merged incorrectly",
        "Each test is a list of inclusive integer intervals [start,end]. "
        "Return disjoint sorted inclusive intervals covering exactly the "
        "same integers, merging overlapping OR adjacent integer intervals.",
        '''
        import json
        def merge(intervals):
            merged = []
            for start, end in sorted(intervals):
                if merged and start < merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], end)
                else:
                    merged.append([start, end])
            return merged
        def solve(data: str) -> str:
            return json.dumps([merge(t) for t in json.loads(data)["tests"]])
        ''',
        "start < merged[-1][1]",
        "start <= merged[-1][1] + 1",
        [[[1, 3], [4, 7]], [[1, 2], [2, 5]], [[-3, -2], [0, 1]]],
        "medium",
    ),
    _spec(
        "D12", "CSV parser breaks on quoted commas",
        "Each test is one valid RFC-style CSV record (one line), allowing "
        "quoted commas and doubled quote escaping. Return a list of its fields. "
        "An empty field must be kept; no header is present.",
        '''
        import csv
        import json
        def solve(data: str) -> str:
            return json.dumps([line.split(",") for line in json.loads(data)["tests"]],
                              ensure_ascii=False)
        ''',
        'line.split(",")',
        'next(csv.reader([line]))',
        ['"a,b",c', '"a""b",z', ',,'],
        "medium",
    ),
    _spec(
        "D13", "Topological sort counts indegrees on wrong nodes",
        "Each test has directed edges [u,v] meaning u MUST appear before v. "
        "Return the lexicographically smallest valid topological ordering "
        "of vertices 0..n-1, or the string CYCLE if a cycle exists.",
        '''
        import heapq
        import json
        def topo(t):
            adj = [[] for _ in range(t["n"])]
            indegree = [0] * t["n"]
            for u, v in t["edges"]:
                adj[u].append(v)
                indegree[u] += 1
            ready = [i for i, degree in enumerate(indegree) if degree == 0]
            heapq.heapify(ready)
            order = []
            while ready:
                u = heapq.heappop(ready)
                order.append(u)
                for v in adj[u]:
                    indegree[v] -= 1
                    if indegree[v] == 0:
                        heapq.heappush(ready, v)
            return order if len(order) == t["n"] else "CYCLE"
        def solve(data: str) -> str:
            return json.dumps([topo(t) for t in json.loads(data)["tests"]])
        ''',
        "indegree[u] += 1",
        "indegree[v] += 1",
        [{"n": 4, "edges": [[0, 2], [1, 2], [2, 3]]},
         {"n": 3, "edges": [[0, 1], [1, 0]]},
         {"n": 3, "edges": []}],
        "hard",
    ),
    _spec(
        "D14", "0/1 knapsack mistakenly allows item reuse",
        "Each test has capacity (nonnegative integer), weights and values "
        "(positive integers). Choose each item AT MOST ONCE and return the "
        "maximum total value whose total weight fits capacity.",
        '''
        import json
        def pack(t):
            limit = t["capacity"]
            dp = [0] * (limit + 1)
            for weight, value in zip(t["weights"], t["values"]):
                for capacity in range(weight, limit + 1):
                    dp[capacity] = max(dp[capacity], dp[capacity - weight] + value)
            return dp[limit]
        def solve(data: str) -> str:
            return json.dumps([pack(t) for t in json.loads(data)["tests"]])
        ''',
        "for capacity in range(weight, limit + 1):",
        "for capacity in range(limit, weight - 1, -1):",
        [{"capacity": 6, "weights": [3], "values": [5]},
         {"capacity": 5, "weights": [2, 3], "values": [3, 4]},
         {"capacity": 0, "weights": [1], "values": [9]}],
        "hard",
    ),
    _spec(
        "D15", "Sweep-line tie ordering overcounts concurrency",
        "Each test is a list of half-open time ranges [start,end), with "
        "start < end. Return the maximum number of concurrently active "
        "ranges. A range ending at time t does not overlap one starting at t.",
        '''
        import json
        def max_live(ranges):
            events = []
            for start, end in ranges:
                events.append((start, 0, 1))
                events.append((end, 1, -1))
            live = peak = 0
            for _, _, delta in sorted(events):
                live += delta
                peak = max(peak, live)
            return peak
        def solve(data: str) -> str:
            return json.dumps([max_live(t) for t in json.loads(data)["tests"]])
        ''',
        "events.append((start, 0, 1))\n        events.append((end, 1, -1))",
        "events.append((start, 1, 1))\n        events.append((end, 0, -1))",
        [[[1, 3], [3, 5]], [[1, 4], [2, 4], [4, 6]], []],
        "medium",
    ),
]


# Version 2 changes the *program* being debugged, not merely a difficulty
# label or the hidden random seed. Each authored reference below is a complete
# implementation of the public contract. Several independent faults are
# planted into distinct control/data-flow stages to produce the public broken
# program. A candidate must correct the combined behavior on unseen batches;
# there is no single substring replacement that repairs the challenge.
#
# The single-fault mutations are private, trusted regression fixtures. They
# are never exposed in the model prompt and are never executed by the server.
_HARD_REFERENCE: dict[str, str] = {
    "D01": '''
        import json

        def first_position(values, target):
            lo = 0
            hi = len(values)
            while lo < hi:
                mid = lo + (hi - lo) // 2
                if values[mid] < target:
                    lo = mid + 1
                else:
                    hi = mid
            if lo >= len(values) or values[lo] != target:
                return -1
            return lo

        def solve(data: str) -> str:
            payload = json.loads(data)
            results = []
            for test in payload["tests"]:
                results.append(first_position(test["values"], test["target"]))
            return json.dumps(results)
    ''',
    "D02": '''
        import json

        class BatchAccumulator:
            def __init__(self):
                self.total = 0

            def reset(self):
                self.total = 0

            def feed(self, values):
                for offset in range(0, len(values), 4):
                    block = values[offset:offset + 4]
                    self.total += sum(block)

        def solve(data: str) -> str:
            engine = BatchAccumulator()
            answers = []
            for batch in json.loads(data)["tests"]:
                engine.reset()
                engine.feed(batch)
                answers.append(engine.total)
            return json.dumps(answers)
    ''',
    "D03": '''
        import json

        def sort_encoded(values):
            decorated = []
            for position, text in enumerate(values):
                decorated.append((int(text, 10), position, text))
            decorated.sort(key=lambda item: (item[0], item[1]))
            return [entry[2] for entry in decorated]

        def solve(data: str) -> str:
            batches = json.loads(data)["tests"]
            return json.dumps([sort_encoded(batch) for batch in batches],
                              ensure_ascii=False)
    ''',
    "D04": '''
        import json

        def transform(test):
            grid = test["grid"]
            original = [row[:] for row in grid]
            changed = [row[:] for row in original]
            cells = {(r, c) for r, c in test["mark"]}
            for r, c in cells:
                changed[r][c] = "X"
            return {"original": original, "modified": changed}

        def solve(data: str) -> str:
            output = []
            for test in json.loads(data)["tests"]:
                output.append(transform(test))
            return json.dumps(output, ensure_ascii=False)
    ''',
    "D05": '''
        import json
        from decimal import Decimal, ROUND_HALF_UP, ROUND_HALF_EVEN

        def ledger_total(amounts):
            total = Decimal("0")
            for offset in range(0, len(amounts), 3):
                group = amounts[offset:offset + 3]
                subtotal = sum((Decimal(text) for text in group), Decimal("0"))
                total += subtotal
            return format(total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP), ".2f")

        def solve(data: str) -> str:
            return json.dumps([ledger_total(batch) for batch in json.loads(data)["tests"]])
    ''',
    "D06": '''
        import json
        from collections import deque

        def shortest(test):
            adj = [[] for _ in range(test["n"])]
            for u, v in test["edges"]:
                adj[u].append(v)
                adj[v].append(u)
            source, destination = test["start"], test["end"]
            queue = deque([(source, 0)])
            visited = {source}
            while queue:
                vertex, hops = queue.popleft()
                if vertex == destination:
                    return hops
                for neighbor in adj[vertex]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append((neighbor, hops + 1))
            return -1

        def solve(data: str) -> str:
            return json.dumps([shortest(test) for test in json.loads(data)["tests"]])
    ''',
    "D07": '''
        import json

        def solve(data: str) -> str:
            cache = {}

            def adjusted(price, rate):
                key = (price, rate)
                if key not in cache:
                    surcharge = (price * rate) // 100
                    cache[key] = price + surcharge
                return cache[key]

            output = []
            for test in json.loads(data)["tests"]:
                rate = test["rate"]
                output.append([adjusted(price, rate) for price in test["prices"]])
            return json.dumps(output)
    ''',
    "D08": '''
        import json
        from datetime import datetime, timedelta

        def to_utc(timestamp):
            local = datetime.strptime(timestamp[:-6], "%Y-%m-%dT%H:%M:%S")
            sign = timestamp[-6]
            hours = int(timestamp[-5:-3])
            minutes = int(timestamp[-2:])
            shift = timedelta(hours=hours, minutes=minutes)
            if sign == "+":
                moment = local - shift
            else:
                moment = local + shift
            return moment.strftime("%Y-%m-%dT%H:%M:%SZ")

        def solve(data: str) -> str:
            return json.dumps([to_utc(value) for value in json.loads(data)["tests"]])
    ''',
    "D09": '''
        import json
        import unicodedata

        def retain_originals(words):
            used = set()
            kept = []
            for original in words:
                key = unicodedata.normalize("NFC", original).casefold()
                if key not in used:
                    used.add(key)
                    kept.append(original)
            return kept

        def solve(data: str) -> str:
            values = [retain_originals(words) for words in json.loads(data)["tests"]]
            return json.dumps(values, ensure_ascii=False)
    ''',
    "D10": '''
        import json

        def summarize(values):
            positives = tuple(x for x in values if x >= 0)
            count, total = 0, 0
            for value in positives:
                count += 1
                total += value
            return {"count": count, "sum": total}

        def solve(data: str) -> str:
            return json.dumps([summarize(values) for values in json.loads(data)["tests"]])
    ''',
    "D11": '''
        import json

        def canonical(intervals):
            ordered = sorted((start, end) for start, end in intervals)
            if not ordered:
                return []
            output = [[ordered[0][0], ordered[0][1]]]
            for start, end in ordered[1:]:
                current = output[-1]
                if start <= current[1] + 1:
                    current[1] = max(current[1], end)
                else:
                    output.append([start, end])
            return output

        def solve(data: str) -> str:
            return json.dumps([canonical(v) for v in json.loads(data)["tests"]])
    ''',
    "D12": '''
        import json

        def parse_record(line):
            fields, current = [], []
            inside_quotes = False
            pos = 0
            while pos < len(line):
                char = line[pos]
                if char == '"':
                    if inside_quotes and pos + 1 < len(line) and line[pos + 1] == '"':
                        current.append('"')
                        pos += 2
                        continue
                    inside_quotes = not inside_quotes
                elif char == "," and not inside_quotes:
                    fields.append("".join(current))
                    current = []
                else:
                    current.append(char)
                pos += 1
            fields.append("".join(current))
            return fields

        def solve(data: str) -> str:
            records = json.loads(data)["tests"]
            return json.dumps([parse_record(line) for line in records],
                              ensure_ascii=False)
    ''',
    "D13": '''
        import heapq
        import json

        def schedule(test):
            n = test["n"]
            links = [[] for _ in range(n)]
            indegrees = [0] * n
            for u, v in test["edges"]:
                links[u].append(v)
                indegrees[v] += 1
            ready = [v for v in range(n) if indegrees[v] == 0]
            heapq.heapify(ready)
            order = []
            while ready:
                vertex = heapq.heappop(ready)
                order.append(vertex)
                for next_vertex in links[vertex]:
                    indegrees[next_vertex] -= 1
                    if indegrees[next_vertex] == 0:
                        heapq.heappush(ready, next_vertex)
            return order if len(order) == n else "CYCLE"

        def solve(data: str) -> str:
            return json.dumps([schedule(test) for test in json.loads(data)["tests"]])
    ''',
    "D14": '''
        import json

        def best_value(test):
            capacity = test["capacity"]
            dp = [0] * (capacity + 1)
            for weight, value in zip(test["weights"], test["values"]):
                for remaining in range(capacity, weight - 1, -1):
                    dp[remaining] = max(dp[remaining],
                                        dp[remaining - weight] + value)
            return dp[capacity]

        def solve(data: str) -> str:
            results = []
            for test in json.loads(data)["tests"]:
                results.append(best_value(test))
            return json.dumps(results)
    ''',
    "D15": '''
        import json

        def occupancy(intervals):
            events = []
            for start, end in intervals:
                events.append((start, 1))
                events.append((end, -1))
            events.sort(key=lambda event: (event[0], event[1]))
            active, maximum = 0, 0
            for timestamp, change in events:
                active += change
                maximum = max(maximum, active)
            return maximum

        def solve(data: str) -> str:
            return json.dumps([occupancy(ranges) for ranges in json.loads(data)["tests"]])
    ''',
}

_HARD_MUTATIONS: dict[str, tuple[tuple[str, str], ...]] = {
    "D01": (
        ("if lo >= len(values) or values[lo] != target:",
         "if lo >= len(values) - 1 or values[lo] != target:"),
        ("if values[mid] < target:", "if values[mid] <= target:"),
        ("lo = mid + 1", "lo = mid + 2"),
    ),
    "D02": (
        ("engine.reset()", "if not batch:\n            engine.reset()"),
        ("range(0, len(values), 4)", "range(0, max(0, len(values) - 1), 4)"),
        ("self.total += sum(block)",
         "self.total += sum(value for value in block if value >= 0)"),
    ),
    "D03": (
        ("int(text, 10), position, text", "abs(int(text, 10)), position, text"),
        ("position, text))", "-position, text))"),
        ("return [entry[2] for entry in decorated]",
         "return [str(entry[0]) for entry in decorated]"),
    ),
    "D04": (
        ("original = [row[:] for row in grid]",
         "original = [row[:] for row in grid[::-1]]"),
        ("changed = [row[:] for row in original]", "changed = original[:]"),
        ("cells = {(r, c) for r, c in test[\"mark\"]}",
         "cells = {(r, (c + 1) % len(grid[0])) for r, c in test[\"mark\"]}"),
    ),
    "D05": (
        ("Decimal(text) for text in group",
         'Decimal(text).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) for text in group'),
        ("rounding=ROUND_HALF_UP), \".2f\")",
         "rounding=ROUND_HALF_EVEN), \".2f\")"),
        ("return format(total.quantize(", "return format(abs(total).quantize("),
    ),
    "D06": (
        ("vertex, hops = queue.popleft()", "vertex, hops = queue.pop()"),
        ("adj[v].append(u)", "adj[v].append(v)"),
        ("queue.append((neighbor, hops + 1))",
         "queue.append((neighbor, hops + 2))"),
    ),
    "D07": (
        ("key = (price, rate)", "key = price"),
        ("surcharge = (price * rate) // 100",
         "surcharge = (price * rate + 99) // 100"),
        ("for price in test[\"prices\"]",
         "for price in dict.fromkeys(test[\"prices\"])"),
    ),
    "D08": (
        ('sign = timestamp[-6]', 'sign = "+" if timestamp[-6] == "-" else "-"'),
        ("shift = timedelta(hours=hours, minutes=minutes)",
         "shift = timedelta(hours=hours)"),
        ('return moment.strftime("%Y-%m-%dT%H:%M:%SZ")',
         'return local.strftime("%Y-") + moment.strftime("%m-%dT%H:%M:%SZ")'),
    ),
    "D09": (
        ('unicodedata.normalize("NFC", original).casefold()',
         'unicodedata.normalize("NFC", original).lower()'),
        ("if key not in used:", "if original not in used:"),
        ("kept.append(original)", "kept.append(key)"),
    ),
    "D10": (
        ("x >= 0", "x > 0"),
        ("positives = tuple(", "positives = set("),
        ("total += value", "total += value if value < 10 else 0"),
    ),
    "D11": (
        ("ordered = sorted((start, end) for start, end in intervals)",
         "ordered = [(start, end) for start, end in intervals]"),
        ("if start <= current[1] + 1:", "if start < current[1]:"),
        ("current[1] = max(current[1], end)", "current[1] = end"),
    ),
    "D12": (
        ("if inside_quotes and pos + 1 < len(line)",
         "if not inside_quotes and pos + 1 < len(line)"),
        ('elif char == "," and not inside_quotes:', 'elif char == ",":'),
        ("return fields", "return fields[:-1] if fields and not fields[-1] else fields"),
    ),
    "D13": (
        ("indegrees[v] += 1", "indegrees[u] += 1"),
        ("vertex = heapq.heappop(ready)", "vertex = ready.pop()"),
        ('return order if len(order) == n else "CYCLE"', "return order"),
    ),
    "D14": (
        ("range(capacity, weight - 1, -1)", "range(weight, capacity + 1)"),
        ('zip(test["weights"], test["values"])',
         'zip(test["weights"][:-1], test["values"][:-1])'),
        ("dp[remaining - weight] + value",
         "dp[remaining - weight] + value - 1"),
    ),
    "D15": (
        ("for start, end in intervals:", "for start, end in set(map(tuple, intervals)):"),
        ("(event[0], event[1])", "(event[0], -event[1])"),
        ("return maximum", "return min(maximum, len(intervals) - 1)"),
    ),
}

_HARD_TITLES = {
    "D01": "Lower-bound lookup with duplicate keys",
    "D02": "Independent transactional batch accumulator",
    "D03": "Stable ordering of signed numeric encodings",
    "D04": "Alias-safe multi-cell grid transformation",
    "D05": "Exact financial ledger aggregation",
    "D06": "Undirected minimum-hop network routing",
    "D07": "Rate-sensitive memoized price engine",
    "D08": "Offset-aware timestamp reconciliation",
    "D09": "Unicode canonical identity compaction",
    "D10": "Single-pass nonnegative stream statistics",
    "D11": "Canonical closed-interval union",
    "D12": "Stateful quoted CSV record parser",
    "D13": "Deterministic dependency scheduler",
    "D14": "Capacity-limited single-use item optimizer",
    "D15": "Half-open sweep-line occupancy measurement",
}


def _harden_specs() -> None:
    """Build trusted v2 multi-fault source and independent single-fault mutants.

    The old one-anchor examples are deliberately superseded. Their contracts,
    independent oracles, source interface and sandbox isolation are retained.
    Unlike generated LLM submissions, these repository-authored sources are
    compiled for validation and only executed in CPU test fixtures.
    """
    if set(_HARD_REFERENCE) != set(_HARD_MUTATIONS) or (
        set(_HARD_REFERENCE) != {spec["id"] for spec in _SPECS}
    ):
        raise RuntimeError("Incomplete D hard-source/mutant coverage")
    for spec in _SPECS:
        task_id = spec["id"]
        reference = _source(_HARD_REFERENCE[task_id])
        broken = reference
        mutants = []
        for index, (correct, faulty) in enumerate(_HARD_MUTATIONS[task_id], 1):
            if reference.count(correct) != 1 or broken.count(correct) != 1:
                raise RuntimeError(f"{task_id} mutant {index} ambiguous or overlapping")
            mutant = reference.replace(correct, faulty, 1)
            mutants.append(mutant)
            broken = broken.replace(correct, faulty, 1)
        for label, code in (("reference", reference), ("combined bug", broken),
                            *((f"single bug {i}", code)
                              for i, code in enumerate(mutants, 1))):
            try:
                compile(code, f"<trusted-{task_id}-{label}>", "exec")
            except (SyntaxError, ValueError, TypeError) as exc:
                raise RuntimeError(f"{task_id} malformed {label}: {exc}") from exc
        spec.update({
            "title": _HARD_TITLES[task_id],
            "difficulty": "expert",
            "buggy": broken,
            "fixed": reference,
            "negative_mutants": tuple(mutants),
        })


_harden_specs()


def _random_test(id_: str, rng: random.Random, index: int) -> Any:
    """Return a valid private input independent of Python's global RNG."""
    if id_ == "D01":
        # Directed hidden regression: the buggy search drops the rightmost
        # element. A random sorted list need not expose that defect.
        if index == 0:
            low = rng.randint(-12, 4)
            high = low + rng.randint(1, 12)
            return {"values": [low, high], "target": high}
        if index == 1:
            number = rng.randrange(-100, 100)
            return {"values": [number] * 12 + [number + 1] * 8,
                    "target": number}
        values = sorted(rng.randint(-90, 90) for _ in range(rng.randint(0, 100)))
        target = rng.choice(values) if values and index % 3 != 0 else rng.randint(-95, 95)
        return {"values": values, "target": target}
    if id_ == "D02":
        return [rng.randint(-10000, 10000) for _ in range(rng.randint(0, 35))]
    if id_ == "D03":
        if index == 0:
            value = rng.randint(3, 100)
            return [f"{value:04d}", str(value), f"+{value:03d}",
                    f"-{value:03d}", str(-value), "0", "+0", "-0"]
        entries = []
        for _ in range(rng.randint(0, 30)):
            value = rng.randint(-2000, 2000)
            entries.append(rng.choice([
                str(value), f"{value:0{rng.randint(1, 8)}d}",
                f"{value:+d}", str(value).zfill(rng.randint(2, 8)),
            ]))
        return entries
    if id_ == "D04":
        height = rng.randint(1, 8)
        width = rng.randint(1, 9)
        grid = [[rng.choice("abcde") for _ in range(width)] for _ in range(height)]
        marks = [[i, j] for i in range(height) for j in range(width)
                 if rng.randrange(3) == 0]
        if marks and index % 3 == 0:
            marks += [rng.choice(marks) for _ in range(3)]
        return {"grid": grid, "mark": marks}
    if id_ == "D05":
        if index == 0:
            return [f"{rng.randint(2, 900)}.005"]
        if index == 1:
            return [f"-{rng.randint(2, 900)}.005",
                    f"-{rng.randint(2, 900)}.015"]
        amounts = []
        for _ in range(rng.randint(0, 15)):
            cents = rng.randint(-1000000, 1000000)
            amounts.append(f"{Decimal(cents) / 1000:.3f}")
        return amounts
    if id_ == "D06":
        # Seeded DFS-vs-BFS counterexample: the stack visits a longer chain
        # before the two-edge path. The public fixture uses a smaller graph.
        if index == 0:
            n = rng.randint(6, 10)
            edges = [[0, 1], [0, 2]]
            edges.extend([u, u + 1] for u in range(2, n - 1))
            edges.append([1, n - 1])
            return {"n": n, "edges": edges, "start": 0, "end": n - 1}
        if index == 1:
            n = rng.randint(4, 10)
            return {"n": n,
                    "edges": [[n - 1, n - 2], [n - 2, 0], [0, 1]],
                    "start": n - 1, "end": 0}
        n = rng.randint(1, 22)
        edges = [[u, v] for u in range(n) for v in range(u + 1, n)
                 if rng.randrange(6) == 0]
        if edges and index % 4 == 0:
            edges.append(rng.choice(edges))
        rng.shuffle(edges)
        return {"n": n, "edges": edges, "start": rng.randrange(n), "end": rng.randrange(n)}
    if id_ == "D07":
        return {"rate": rng.randint(0, 70),
                "prices": [rng.choice([0, 1, 25, 100, 250, rng.randint(0, 1000)])
                           for _ in range(rng.randint(1, 24))]}
    if id_ == "D08":
        year = rng.randint(2020, 2035)
        if index == 0:
            return f"{year:04}-01-01T00:15:00+14:00"
        if index == 1:
            return f"{year:04}-12-31T23:45:00-12:30"
        month = rng.randint(1, 12)
        day = rng.randint(1, 28)
        hour = rng.randrange(24)
        minute = rng.randrange(60)
        second = rng.randrange(60)
        sign = rng.choice("+-")
        offset_h = rng.randrange(0, 15)
        offset_m = rng.choice([0, 15, 30, 45])
        return f"{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}{sign}{offset_h:02}:{offset_m:02}"
    if id_ == "D09":
        variants = ["Straße", "STRASSE", "straße", "CAFÉ", "cafe\u0301",
                    "café", "Σ", "σ", "ς", "ﬃ", "ffi", "Hello", "HELLO",
                    "İ", "i\u0307", "A", "a", "Å", "A\u030a"]
        return [rng.choice(variants) for _ in range(rng.randint(0, 35))]
    if id_ == "D10":
        if index == 0:
            return [0, 0, 1, 1, 15, 15, -3, -3, 0]
        return [rng.randint(-70, 70) for _ in range(rng.randint(0, 60))]
    if id_ == "D11":
        intervals = []
        for _ in range(rng.randint(0, 28)):
            start = rng.randint(-100, 100)
            intervals.append([start, start + rng.randint(0, 40)])
        if intervals and index % 4 == 0:
            first = rng.choice(intervals)
            intervals.append([first[0], max(first[0], first[1] - 1)])
            rng.shuffle(intervals)
        return intervals
    if id_ == "D12":
        if index == 0:
            return f'"head,{rng.randint(1, 999)}","escaped""quote",'
        fields = []
        alphabet = "abcXY 0,\"é"
        for _ in range(rng.randint(1, 14)):
            fields.append("".join(rng.choice(alphabet) for _ in range(rng.randint(0, 14))))
        # csv.writer supplies the independent encoding and escaping.
        import io
        output = io.StringIO(newline="")
        csv.writer(output, lineterminator="\n").writerow(fields)
        return output.getvalue().rstrip("\n")
    if id_ == "D13":
        # A cyclic graph can make the independent exhaustive DFS oracle
        # exponential; keep this below ten vertices while varying edge order.
        n = rng.randint(1, 9)
        if index % 5 == 0 and n > 1:
            edges = [[0, 1], [1, 0]]
        else:
            perm = list(range(n))
            rng.shuffle(perm)
            edges = [[perm[i], perm[j]] for i in range(n)
                     for j in range(i + 1, n) if rng.randrange(4) == 0]
            rng.shuffle(edges)
        return {"n": n, "edges": edges}
    if id_ == "D14":
        count = rng.randint(0, 12)
        return {"capacity": rng.randint(0, 80),
                "weights": [rng.randint(1, 30) for _ in range(count)],
                "values": [rng.randint(1, 60) for _ in range(count)]}
    if id_ == "D15":
        if index == 0:
            start = rng.randint(-20, 20)
            return [[start, start + 7]] * 4
        if index == 1:
            start = rng.randint(-20, 20)
            return [[start, start + 5]]
        ranges = []
        for _ in range(rng.randint(0, 35)):
            start = rng.randint(-40, 40)
            ranges.append([start, start + rng.randint(1, 30)])
        if index % 2 == 0:
            t = rng.randint(-15, 15)
            ranges.extend([[t - 2, t], [t, t + 2]])
        return ranges
    raise AssertionError(f"unknown problem {id_}")


def _oracle(id_: str, test: Any) -> Any:
    """Independent expected-value implementations; no candidate code is executed."""
    if id_ == "D01":
        try:
            return test["values"].index(test["target"])
        except ValueError:
            return -1
    if id_ == "D02":
        return sum(test)
    if id_ == "D03":
        return sorted(test, key=int)
    if id_ == "D04":
        original = [row[:] for row in test["grid"]]
        modified = [row[:] for row in original]
        for i, j in test["mark"]:
            modified[i][j] = "X"
        return {"original": original, "modified": modified}
    if id_ == "D05":
        amount = sum(map(Decimal, test), Decimal(0))
        return f'{amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP):.2f}'
    if id_ == "D06":
        n = test["n"]
        adj = [[] for _ in range(n)]
        for u, v in test["edges"]:
            adj[u].append(v)
            adj[v].append(u)
        shortest = [-1] * n
        shortest[test["start"]] = 0
        queue = deque([test["start"]])
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                if shortest[v] == -1:
                    shortest[v] = shortest[u] + 1
                    queue.append(v)
        return shortest[test["end"]]
    if id_ == "D07":
        rate = test["rate"]
        return [p + p * rate // 100 for p in test["prices"]]
    if id_ == "D08":
        return datetime.fromisoformat(test).astimezone(
            __import__("datetime").timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
    if id_ == "D09":
        seen = set()
        output = []
        for s in test:
            key = unicodedata.normalize("NFC", s).casefold()
            if key not in seen:
                seen.add(key)
                output.append(s)
        return output
    if id_ == "D10":
        nums = [x for x in test if x >= 0]
        return {"count": len(nums), "sum": sum(nums)}
    if id_ == "D11":
        ints = set()
        for a, b in test:
            ints.update(range(a, b + 1))
        if not ints:
            return []
        output = []
        for value in sorted(ints):
            if output and value == output[-1][1] + 1:
                output[-1][1] = value
            else:
                output.append([value, value])
        return output
    if id_ == "D12":
        return next(csv.reader([test]))
    if id_ == "D13":
        n = test["n"]
        adj = [[] for _ in range(n)]
        incoming = [0] * n
        for u, v in test["edges"]:
            incoming[v] += 1
            adj[u].append(v)
        available = [i for i in range(n) if incoming[i] == 0]
        heapq.heapify(available)
        result = []
        while available:
            u = heapq.heappop(available)
            result.append(u)
            for v in adj[u]:
                incoming[v] -= 1
                if incoming[v] == 0:
                    heapq.heappush(available, v)
        return result if len(result) == n else "CYCLE"
    if id_ == "D14":
        capacity = test["capacity"]
        weight = test["weights"]
        value = test["values"]
        best = 0
        for mask in range(1 << len(weight)):
            w = sum(x for i, x in enumerate(weight) if mask & (1 << i))
            if w <= capacity:
                best = max(best, sum(x for i, x in enumerate(value) if mask & (1 << i)))
        return best
    if id_ == "D15":
        # An interval can only become active at one of its start times.
        return max((sum(a <= t < b for a, b in test)
                    for t, _ in test), default=0)
    raise AssertionError(f"unknown problem {id_}")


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
        "max_tokens": 3600,
        "timeout": 5,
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
