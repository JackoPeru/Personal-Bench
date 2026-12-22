"""NOEMA-100: twenty deterministic Python coding challenges.

Public prompts have example inputs and outputs. Private _tests stay inside
the evaluator. Each reference is self-contained Python 3.12 source.
"""

from __future__ import annotations

import inspect
import json
import random

from sandbox.runner import _check_code, _unwrap_code, run_python

_SANDBOX_TIMEOUT = 6


def _p01(data: str) -> str:
    import json

    numbers = json.loads(data)["numbers"]
    return str(sum((1 if i % 2 == 0 else -1) * abs(x)
                   for i, x in enumerate(numbers)) % 97)


def _p02(data: str) -> str:
    import json

    segments = [sorted(pair) for pair in json.loads(data)["segments"]]
    segments.sort()
    if not segments:
        return "0"
    a, b = segments[0]
    total = 0
    for left, right in segments[1:]:
        if left <= b + 1:
            b = max(b, right)
        else:
            total += b - a + 1
            a, b = left, right
    return str(total + b - a + 1)


def _p03(data: str) -> str:
    import json

    payload = json.loads(data)
    counts, first = {}, {}
    for pos, word in enumerate(payload["tokens"]):
        counts[word] = counts.get(word, 0) + 1
        first.setdefault(word, pos)
    words = sorted(counts, key=lambda word: (-counts[word], first[word]))
    return json.dumps(words[:max(0, payload["k"])], ensure_ascii=False,
                      separators=(",", ":"))


def _p04(data: str) -> str:
    import json
    from collections import deque

    obj = json.loads(data)
    grid = obj["grid"]
    start, target = tuple(obj["start"]), tuple(obj["target"])
    rows = len(grid)
    cols = len(grid[0]) if rows else 0

    def free(cell):
        x, y = cell
        return 0 <= x < rows and 0 <= y < cols and grid[x][y] == "."

    if not free(start) or not free(target):
        return "-1"
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        (x, y), steps = queue.popleft()
        if (x, y) == target:
            return str(steps)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (x + dx, y + dy)
            if nxt not in seen and free(nxt):
                seen.add(nxt)
                queue.append((nxt, steps + 1))
    return "-1"


def _p05(data: str) -> str:
    import json

    obj = json.loads(data)
    a, b = obj["a"], obj["b"]
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            curr.append(min(curr[-1] + 1, prev[j] + 1,
                            prev[j - 1] + (ca != cb)))
        prev = curr
    return str(prev[-1])


def _p06(data: str) -> str:
    import json

    s = json.loads(data)["text"]
    stack = [-1]
    longest = 0
    for i, ch in enumerate(s):
        if ch == "(":
            stack.append(i)
        else:
            stack.pop()
            if not stack:
                stack.append(i)
            else:
                longest = max(longest, i - stack[-1])
    return str(longest)


def _p07(data: str) -> str:
    import heapq
    import json

    obj = json.loads(data)
    vertices = obj["vertices"]
    incoming = {v: 0 for v in vertices}
    outgoing = {v: set() for v in vertices}
    for a, b in obj["edges"]:
        if b not in outgoing[a]:
            outgoing[a].add(b)
            incoming[b] += 1
    heap = [v for v in vertices if incoming[v] == 0]
    heapq.heapify(heap)
    ordered = []
    while heap:
        u = heapq.heappop(heap)
        ordered.append(u)
        for v in outgoing[u]:
            incoming[v] -= 1
            if incoming[v] == 0:
                heapq.heappush(heap, v)
    if len(ordered) != len(vertices):
        return "CYCLE"
    return json.dumps(ordered, ensure_ascii=False, separators=(",", ":"))


def _p08(data: str) -> str:
    import json

    text = json.loads(data)["text"]
    runs = []
    for ch in text:
        if runs and runs[-1][0] == ch:
            runs[-1][1] += 1
        else:
            runs.append([ch, 1])
    return json.dumps(runs, ensure_ascii=False, separators=(",", ":"))


def _p09(data: str) -> str:
    import json

    number = json.loads(data)["number"]
    if number == 0:
        return "0"
    digits = []
    while number != 0:
        number, rem = divmod(number, -2)
        if rem < 0:
            number += 1
            rem += 2
        digits.append(str(rem))
    return "".join(reversed(digits))


def _p10(data: str) -> str:
    import json

    obj = json.loads(data)
    amount = obj["amount"]
    coins = sorted({c for c in obj["coins"] if c > 0})
    dp = [amount + 1] * (amount + 1)
    dp[0] = 0
    for value in range(1, amount + 1):
        for coin in coins:
            if coin > value:
                break
            dp[value] = min(dp[value], dp[value - coin] + 1)
    return str(dp[amount] if dp[amount] <= amount else -1)


def _p11(data: str) -> str:
    import json

    matrix = json.loads(data)["matrix"]
    rotated = [list(reversed(column)) for column in zip(*matrix)] if matrix else []
    return json.dumps(rotated, ensure_ascii=False, separators=(",", ":"))


def _p12(data: str) -> str:
    import json
    from collections import deque

    obj = json.loads(data)
    numbers, window = obj["numbers"], obj["window"]
    if window < 1 or window > len(numbers):
        return "[]"
    indices = deque()
    result = []
    for i, value in enumerate(numbers):
        while indices and indices[0] <= i - window:
            indices.popleft()
        while indices and numbers[indices[-1]] <= value:
            indices.pop()
        indices.append(i)
        if i >= window - 1:
            result.append(numbers[indices[0]])
    return json.dumps(result, separators=(",", ":"))


def _p13(data: str) -> str:
    import json

    raw = json.loads(data)["path"]
    stack = []
    for segment in raw.split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            if stack:
                stack.pop()
        else:
            stack.append(segment)
    return "/" + "/".join(stack)


def _p14(data: str) -> str:
    import json

    obj = json.loads(data)
    selected = {}
    for fragment in obj["fragments"]:
        selected.setdefault(fragment["seq"], fragment["payload"])
    ordered = list(range(obj["start"], obj["start"] + obj["count"]))
    missing = [number for number in ordered if number not in selected]
    result = {
        "message": None if missing else "".join(selected[number] for number in ordered),
        "missing": missing,
    }
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


def _p15(data: str) -> str:
    import bisect
    import json

    jobs = json.loads(data)["jobs"]
    jobs = sorted(jobs, key=lambda job: (job["end"], job["start"]))
    ends = [job["end"] for job in jobs]
    best = [0]
    for i, job in enumerate(jobs):
        previous = bisect.bisect_right(ends, job["start"], 0, i)
        best.append(max(best[-1], best[previous] + job["value"]))
    return str(best[-1])


def _p16(data: str) -> str:
    import json

    raw = bytes.fromhex(json.loads(data)["hex"])
    checksum = 0
    for value in raw:
        checksum = ((checksum << 1) | (checksum >> 7)) & 255
        checksum ^= value
    return f"{checksum:02X}"


def _p17(data: str) -> str:
    import json

    obj = json.loads(data)
    parent = obj["parent"]

    def lca(u, v):
        ancestors = set()
        while u != -1:
            ancestors.add(u)
            u = parent[u]
        while v not in ancestors:
            v = parent[v]
        return v

    answers = [lca(u, v) for u, v in obj["queries"]]
    return json.dumps(answers, separators=(",", ":"))


def _p18(data: str) -> str:
    import json

    s = json.loads(data)["text"]
    n = len(s)
    if n == 0:
        return "0"
    dp = list(range(-1, n))
    for end in range(1, n + 1):
        for start in range(end):
            section = s[start:end]
            if section == section[::-1]:
                dp[end] = min(dp[end], dp[start] + 1)
    return str(dp[n])


def _p19(data: str) -> str:
    import json

    line = json.loads(data)["line"]
    result = []
    current = []
    quoted = False
    active = False
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "\\":
            i += 1
            if i == len(line):
                return "ERROR"
            current.append(line[i])
            active = True
        elif ch == '"':
            quoted = not quoted
            active = True
        elif ch in " \t" and not quoted:
            if active:
                result.append("".join(current))
                current = []
                active = False
        else:
            current.append(ch)
            active = True
        i += 1
    if quoted:
        return "ERROR"
    if active:
        result.append("".join(current))
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


def _p20(data: str) -> str:
    import json
    from fractions import Fraction

    text = json.loads(data)["expression"]
    pos = 0

    def spaces():
        nonlocal pos
        while pos < len(text) and text[pos].isspace():
            pos += 1

    def atom():
        nonlocal pos
        spaces()
        if pos < len(text) and text[pos] in "+-":
            sign = text[pos]
            pos += 1
            value = atom()
            return -value if sign == "-" else value
        if pos < len(text) and text[pos] == "(":
            pos += 1
            value = expression()
            spaces()
            if pos >= len(text) or text[pos] != ")":
                raise ValueError("missing closing parenthesis")
            pos += 1
            return value
        start = pos
        while pos < len(text) and text[pos] in "0123456789":
            pos += 1
        if start == pos:
            raise ValueError("expected integer")
        return Fraction(int(text[start:pos]))

    def product():
        nonlocal pos
        value = atom()
        while True:
            spaces()
            if pos >= len(text) or text[pos] not in "*/":
                return value
            operator = text[pos]
            pos += 1
            other = atom()
            value = value * other if operator == "*" else value / other

    def expression():
        nonlocal pos
        value = product()
        while True:
            spaces()
            if pos >= len(text) or text[pos] not in "+-":
                return value
            operator = text[pos]
            pos += 1
            other = product()
            value = value + other if operator == "+" else value - other

    try:
        answer = expression()
        spaces()
        if pos != len(text):
            return "ERROR"
    except ZeroDivisionError:
        return "DIV0"
    except (ValueError, RecursionError):
        return "ERROR"
    return str(answer)


_SOLVERS = {
    f"P{i:02d}": function for i, function in enumerate(
        (_p01, _p02, _p03, _p04, _p05, _p06, _p07, _p08, _p09, _p10,
         _p11, _p12, _p13, _p14, _p15, _p16, _p17, _p18, _p19, _p20), 1
    )
}

# Every task has two public examples and four additional fixed hidden edge
# cases. Four further inputs vary deterministically with the selected seed.
# Each description is part of the public, precise challenge specification.
_SPECS = {
    "P01": (
        "Alternating absolute checksum",
        "Input: {numbers: [integers]}. Add abs(numbers[i]) at even zero-based "
        "indices, subtract it at odd indices, and output the total modulo 97 "
        "as an integer string in the range 0..96. Empty input gives 0.",
        "easy",
        [{"numbers": [8, -3, 5]}, {"numbers": []}],
        [{"numbers": [-98]}, {"numbers": [0, 0, 0, 0]},
         {"numbers": [97, -98, 194, 250]}, {"numbers": [1, 2, 3, 4, 5, 6]}],
    ),
    "P02": (
        "Discrete interval coverage",
        "Input: {segments: [[a,b],...]}. Each pair is an inclusive interval "
        "of integer coordinates and endpoints may be reversed. Return how "
        "many distinct integers belong to at least one interval.",
        "medium",
        [{"segments": [[1, 3], [3, 7], [9, 9]]}, {"segments": []}],
        [{"segments": [[4, 2], [-1, -3]]},
         {"segments": [[-10, 10], [0, 2], [8, 15]]},
         {"segments": [[1, 1], [2, 2], [4, 4]]},
         {"segments": [[0, 0], [0, 0], [0, 0]]}],
    ),
    "P03": (
        "Stable frequency podium",
        "Input: {tokens: [strings], k: integer}. Return a compact JSON array "
        "of at most k distinct strings sorted by decreasing frequency, then "
        "by their first index in tokens. If k <= 0, return [].",
        "medium",
        [{"tokens": ["red", "blue", "red", "green", "blue"], "k": 2},
         {"tokens": [], "k": 3}],
        [{"tokens": ["a", "b", "c"], "k": 2},
         {"tokens": ["é", "🙂", "é", "🙂", "x"], "k": 9},
         {"tokens": ["", "", "x"], "k": 0},
         {"tokens": ["b", "a", "a", "b", "a"], "k": -2}],
    ),
    "P04": (
        "Robot in a blocked grid",
        "Input: {grid: [equal-length strings], start: [row,col], "
        "target: [row,col]}. A period is traversable and # is blocked. "
        "The robot may move one cell up/down/left/right. Return minimum "
        "number of moves, or -1 for inaccessible or invalid endpoints.",
        "medium",
        [{"grid": ["...", ".#.", "..."], "start": [0, 0], "target": [2, 2]},
         {"grid": ["#"], "start": [0, 0], "target": [0, 0]}],
        [{"grid": ["."], "start": [0, 0], "target": [0, 0]},
         {"grid": ["...", "##.", "..."], "start": [0, 0], "target": [2, 0]},
         {"grid": [], "start": [0, 0], "target": [1, 1]},
         {"grid": ["..", ".."], "start": [1, 0], "target": [0, 1]}],
    ),
    "P05": (
        "Unicode edit distance",
        "Input: {a: string, b: string}. Return the Levenshtein edit "
        "distance in Unicode code points; insert, delete or substitute "
        "one code point costs exactly 1.",
        "medium",
        [{"a": "kitten", "b": "sitting"}, {"a": "", "b": "abc"}],
        [{"a": "", "b": ""}, {"a": "🙂x", "b": "🙂y"},
         {"a": "aaaa", "b": "bbbb"}, {"a": "mañana", "b": "manana"}],
    ),
    "P06": (
        "Longest valid parentheses island",
        "Input: {text: string of '(' and ')' only}. Return the maximum "
        "length of any contiguous, correctly balanced parentheses substring. "
        "The empty string has answer 0.",
        "medium",
        [{"text": "())(())"}, {"text": "((("}],
        [{"text": ""}, {"text": "))))(((("},
         {"text": "()(()"}, {"text": "(()())()()"}],
    ),
    "P07": (
        "Lexicographic dependency order",
        "Input: {vertices: [distinct strings], edges: [[before,after],...]}. "
        "Return the lexicographically smallest topological ordering as a "
        "compact JSON array. Duplicate edges count only once. If a directed "
        "cycle exists, return the literal string CYCLE.",
        "hard",
        [{"vertices": ["c", "a", "b"], "edges": [["a", "c"], ["b", "c"]]},
         {"vertices": ["a", "b"], "edges": [["a", "b"], ["b", "a"]]}],
        [{"vertices": [], "edges": []},
         {"vertices": ["x", "y"], "edges": [["x", "y"], ["x", "y"]]},
         {"vertices": ["z", "a", "q"], "edges": []},
         {"vertices": ["a"], "edges": [["a", "a"]]}],
    ),
    "P08": (
        "Code point run-length ledger",
        "Input: {text: string}. Return compact JSON [[character,count],...] "
        "for maximal consecutive runs of the same Unicode code point. "
        "Do not treat a multibyte UTF-8 encoding as multiple characters.",
        "easy",
        [{"text": "aaabb"}, {"text": ""}],
        [{"text": "🍋🍋a🍋"}, {"text": "abababa"},
         {"text": "       "}, {"text": "\n\n\t\t\n"}],
    ),
    "P09": (
        "Canonical negative-base conversion",
        "Input: {number: integer}. Output its canonical base -2 "
        "representation using only digits 0 and 1, with no leading zeros. "
        "Digits satisfy positional arithmetic with powers of -2. Zero is 0.",
        "hard",
        [{"number": 2}, {"number": -1}],
        [{"number": 0}, {"number": -13},
         {"number": 1024}, {"number": -1024}],
    ),
    "P10": (
        "Unbounded change with gaps",
        "Input: {coins: [positive integer denominations], amount: "
        "nonnegative integer}. Return the fewest total coins summing exactly "
        "to amount, with unlimited usage. Return -1 if impossible. "
        "Duplicates in coins do not change the result.",
        "medium",
        [{"coins": [1, 3, 4], "amount": 6},
         {"coins": [4, 6], "amount": 7}],
        [{"coins": [], "amount": 0},
         {"coins": [], "amount": 5},
         {"coins": [7], "amount": 14},
         {"coins": [5, 5, 11], "amount": 21}],
    ),
    "P11": (
        "Rectangular clock rotation",
        "Input: {matrix: [[integers],...]}, a rectangular matrix. "
        "Rotate it 90 degrees clockwise and return a compact JSON matrix. "
        "A matrix with zero rows or zero columns yields [].",
        "easy",
        [{"matrix": [[1, 2, 3], [4, 5, 6]]},
         {"matrix": []}],
        [{"matrix": [[42]]}, {"matrix": [[1], [2], [3]]},
         {"matrix": [[], []]}, {"matrix": [[0, -1], [5, 7], [-9, 10]]}],
    ),
    "P12": (
        "Sliding maximum timeline",
        "Input: {numbers: [integers], window: integer}. Return compact "
        "JSON maxima over consecutive subarrays of size window in left-to-"
        "right order. If window < 1 or > len(numbers), return [].",
        "medium",
        [{"numbers": [4, 2, 12, 3, 8], "window": 3},
         {"numbers": [1, 2], "window": 5}],
        [{"numbers": [], "window": 1},
         {"numbers": [9, 9, 9], "window": 2},
         {"numbers": [-4, -1, -8], "window": 1},
         {"numbers": [5, 4, 3, 2], "window": 4}],
    ),
    "P13": (
        "Canonical confined path",
        "Input: {path: string} containing slash-separated path segments. "
        "Treat paths as rooted at /. Ignore empty and . segments; .. removes "
        "one ordinary segment but cannot ascend above root. Return the "
        "canonical absolute path, with no trailing slash except for /.",
        "easy",
        [{"path": "/a//b/.././c"}, {"path": "../../"}],
        [{"path": "/"}, {"path": "a/b/../../c"},
         {"path": "/x/.../../y"}, {"path": "////a////"}],
    ),
    "P14": (
        "Out-of-order packet reconstruction",
        "Input: {fragments: [{seq: integer,payload: string},...], "
        "start: integer, count: nonnegative integer}. For each required seq "
        "in [start,start+count), keep the FIRST matching fragment. Return "
        'compact JSON {"message":joined-string-or-null,"missing":[missing seqs]}. '
        "If any required seq is missing, message is null; missing is ascending. "
        "A count of zero produces an empty message and empty missing array.",
        "hard",
        [{"fragments": [{"seq": 3, "payload": "A"}, {"seq": 2, "payload": "B"},
                         {"seq": 3, "payload": "C"}], "start": 2, "count": 2},
         {"fragments": [], "start": 7, "count": 2}],
        [{"fragments": [], "start": -1, "count": 0},
         {"fragments": [{"seq": 0, "payload": ""}], "start": 0, "count": 1},
         {"fragments": [{"seq": 9, "payload": "x"}, {"seq": 7, "payload": "a"}],
          "start": 7, "count": 3},
         {"fragments": [{"seq": -1, "payload": "a"}, {"seq": 0, "payload": "b"}],
          "start": -1, "count": 2}],
    ),
    "P15": (
        "Maximum compatible job value",
        "Input: {jobs: [{start: integer,end: integer,value: integer},...]}; "
        "each job occupies half-open time [start,end), start < end. Select "
        "nonoverlapping jobs to maximize total value. Zero jobs is allowed. "
        "The empty selection has value 0.",
        "hard",
        [{"jobs": [{"start": 1, "end": 3, "value": 5},
                    {"start": 2, "end": 5, "value": 11},
                    {"start": 5, "end": 6, "value": 6}]},
         {"jobs": []}],
        [{"jobs": [{"start": 0, "end": 1, "value": -9}]},
         {"jobs": [{"start": 0, "end": 1, "value": 4},
                    {"start": 1, "end": 2, "value": 5}]},
         {"jobs": [{"start": 1, "end": 9, "value": 50},
                    {"start": 2, "end": 4, "value": 10},
                    {"start": 4, "end": 6, "value": 20},
                    {"start": 6, "end": 8, "value": 30}]},
         {"jobs": [{"start": -3, "end": -1, "value": 6},
                    {"start": -1, "end": 2, "value": 8}]}],
    ),
    "P16": (
        "Rotating byte checksum",
        "Input: {hex: string} with even-length hexadecimal byte pairs; "
        "ASCII spaces between pairs are allowed. Start checksum at zero. "
        "For each byte rotate checksum left by one bit in 8 bits, then "
        "XOR that byte. Return exactly two uppercase hex digits.",
        "medium",
        [{"hex": "01 02 03"}, {"hex": ""}],
        [{"hex": "ff"}, {"hex": "00 00 00"},
         {"hex": "80 01 02"}, {"hex": "deadbeef"}],
    ),
    "P17": (
        "Lowest common ancestor questions",
        "Input: {parent: [-1,p1,...], queries: [[u,v],...]}. parent[0]=-1, "
        "every other parent[i] is an existing node with index < i, hence "
        "the array defines a rooted tree at node 0. For each pair return "
        "its lowest common ancestor index in a compact JSON array.",
        "hard",
        [{"parent": [-1, 0, 0, 1, 1, 2], "queries": [[3, 4], [3, 5]]},
         {"parent": [-1], "queries": [[0, 0]]}],
        [{"parent": [-1, 0, 1, 2], "queries": [[0, 3], [2, 3]]},
         {"parent": [-1, 0, 0], "queries": []},
         {"parent": [-1, 0, 1, 1, 3, 3], "queries": [[4, 5], [2, 5]]},
         {"parent": [-1, 0, 0, 0], "queries": [[1, 2], [3, 3]]}],
    ),
    "P18": (
        "Fewest palindromic partition cuts",
        "Input: {text: string}. Partition text into nonempty contiguous "
        "palindromes. Return the minimum number of cuts between parts. "
        "A string of length zero or one requires zero cuts.",
        "hard",
        [{"text": "aab"}, {"text": "abba"}],
        [{"text": ""}, {"text": "abc"},
         {"text": "abccbc"}, {"text": "🙂x🙂y"}],
    ),
    "P19": (
        "Minimal command-line lexer",
        "Input: {line: string}. Outside double quotes, space and tab separate "
        "tokens. Double quotes toggle quotation and are removed. A backslash "
        "escapes the immediately following character inside or outside quotes. "
        "Empty quoted tokens must be kept. Return compact JSON array of tokens, "
        "or the literal ERROR for a trailing backslash or unclosed quote.",
        "hard",
        [{"line": 'run "two words" x\\ y'}, {"line": '"" a'}],
        [{"line": ""}, {"line": '"unterminated'},
         {"line": "x\\"}, {"line": 'ab" cd"ef \\"q\\"'}],
    ),
    "P20": (
        "Exact rational arithmetic",
        "Input: {expression: string}. Parse decimal nonnegative integer "
        "literals, unary +/-, binary + - * /, parentheses, and whitespace "
        "with standard precedence and left associativity. Calculate exactly "
        "using rational arithmetic. Return an integer if denominator=1, "
        "otherwise a reduced numerator/positive-denominator string. "
        "Return DIV0 on division by zero, ERROR on any other syntax error.",
        "hard",
        [{"expression": "1/2+3*(4-5)"}, {"expression": "2/(3-3)"}],
        [{"expression": ""}, {"expression": "-(-2)*3/4"},
         {"expression": "1+2*3-4/8"}, {"expression": "1/(2+3"}],
    ),
}


def _random_p04_input(rng: random.Random, *, mode: str) -> dict:
    """Sample seeded, varied grids with an explicit reachability stratum.

    The shortest-path oracle remains _p04, while separate tests reconstruct
    every result with an independent BFS. Do not publish strata or hidden data.
    """
    if mode not in {"reachable", "detour", "unreachable"}:
        raise ValueError("Invalid P04 grid stratum")

    if mode == "unreachable":
        rows, cols = rng.randint(4, 9), rng.randint(3, 9)
        variant = rng.choice(("horizontal_wall", "vertical_wall",
                              "blocked_endpoint", "invalid_endpoint"))
        grid = [
            ["#" if rng.random() < rng.uniform(0.16, 0.35) else "."
             for _ in range(cols)]
            for _ in range(rows)
        ]
        if variant == "horizontal_wall":
            barrier = rng.randint(1, rows - 2)
            grid[barrier] = ["#"] * cols
            start = [rng.randrange(barrier), rng.randrange(cols)]
            target = [rng.randrange(barrier + 1, rows), rng.randrange(cols)]
        elif variant == "vertical_wall":
            barrier = rng.randint(1, cols - 2)
            for row in grid:
                row[barrier] = "#"
            start = [rng.randrange(rows), rng.randrange(barrier)]
            target = [rng.randrange(rows), rng.randrange(barrier + 1, cols)]
        elif variant == "blocked_endpoint":
            start = [rng.randrange(rows), rng.randrange(cols)]
            target = [rng.randrange(rows), rng.randrange(cols)]
            while target == start:
                target = [rng.randrange(rows), rng.randrange(cols)]
            grid[start[0]][start[1]] = "#"
        else:
            start = [rng.choice((-1, rows)), rng.randrange(cols)]
            target = [rng.randrange(rows), rng.randrange(cols)]
        if variant != "invalid_endpoint":
            if variant != "blocked_endpoint":
                grid[start[0]][start[1]] = "."
            grid[target[0]][target[1]] = "."
        return {"grid": ["".join(row) for row in grid],
                "start": start, "target": target}

    # With independent obstacle draws, checking reachability before accepting
    # a sample prevents the former 65%-unreachable distribution. A detour
    # stratum also rules out the shortcut "return Manhattan distance".
    for _ in range(2500):
        rows, cols = rng.randint(3, 9), rng.randint(3, 9)
        block_probability = rng.uniform(0.16, 0.43)
        grid = [
            ["#" if rng.random() < block_probability else "."
             for _ in range(cols)]
            for _ in range(rows)
        ]
        start = [rng.randrange(rows), rng.randrange(cols)]
        target = [rng.randrange(rows), rng.randrange(cols)]
        manhattan = sum(abs(a - b) for a, b in zip(start, target))
        if manhattan < 3:
            continue
        grid[start[0]][start[1]] = "."
        grid[target[0]][target[1]] = "."
        payload = {"grid": ["".join(row) for row in grid],
                   "start": start, "target": target}
        answer = int(_p04(_compact(payload)))
        if answer >= 0 and (mode != "detour" or answer > manhattan):
            return payload
    raise RuntimeError(f"Could not generate a P04 {mode} grid")


def _random_input(task_id: str, rng: random.Random) -> dict:
    """One bounded deterministic hidden input, varied independently per task."""
    def ints(n: int, lo: int = -30, hi: int = 30) -> list[int]:
        return [rng.randint(lo, hi) for _ in range(n)]

    def word(length: int, alphabet: str = "abc") -> str:
        return "".join(rng.choice(alphabet) for _ in range(length))

    if task_id == "P01":
        return {"numbers": ints(rng.randrange(1, 35), -1000, 1000)}
    if task_id == "P02":
        return {"segments": [[rng.randint(-40, 40), rng.randint(-40, 40)]
                             for _ in range(rng.randrange(1, 20))]}
    if task_id == "P03":
        tokens = ["alpha", "beta", "gamma", "delta", "🙂", ""]
        return {"tokens": [rng.choice(tokens) for _ in range(rng.randrange(2, 30))],
                "k": rng.randint(-1, 8)}
    if task_id == "P04":
        return _random_p04_input(
            rng, mode=rng.choice(("reachable", "reachable",
                                  "detour", "unreachable"))
        )
    if task_id == "P05":
        return {"a": word(rng.randrange(0, 17), "abcé🙂"),
                "b": word(rng.randrange(0, 17), "abcé🙂")}
    if task_id == "P06":
        return {"text": word(rng.randint(4, 50), "()")}
    if task_id == "P07":
        count = rng.randint(3, 9)
        names = [f"v{i}" for i in range(count)]
        rng.shuffle(names)
        edges = [[a, b] for a in names for b in names
                 if a != b and rng.random() < 0.17]
        return {"vertices": names, "edges": edges}
    if task_id == "P08":
        return {"text": word(rng.randint(1, 45), "AAbb🙂é")}
    if task_id == "P09":
        return {"number": rng.randint(-1_000_000, 1_000_000)}
    if task_id == "P10":
        return {"coins": ints(rng.randint(1, 8), 1, 25),
                "amount": rng.randint(1, 125)}
    if task_id == "P11":
        rows, cols = rng.randint(1, 9), rng.randint(1, 8)
        return {"matrix": [ints(cols) for _ in range(rows)]}
    if task_id == "P12":
        numbers = ints(rng.randint(1, 45))
        return {"numbers": numbers, "window": rng.randint(1, len(numbers) + 3)}
    if task_id == "P13":
        parts = [rng.choice(["", ".", "..", "a", "b", "🙂"])
                 for _ in range(rng.randint(1, 25))]
        return {"path": "/" + "/".join(parts)}
    if task_id == "P14":
        start, count = rng.randint(-4, 4), rng.randint(0, 10)
        fragments = [{"seq": rng.randint(start - 3, start + count + 3),
                      "payload": word(rng.randint(0, 3), "ab🙂")}
                     for _ in range(rng.randint(0, 20))]
        rng.shuffle(fragments)
        return {"fragments": fragments, "start": start, "count": count}
    if task_id == "P15":
        jobs = []
        for _ in range(rng.randint(1, 20)):
            start = rng.randint(-20, 25)
            jobs.append({"start": start, "end": start + rng.randint(1, 15),
                         "value": rng.randint(-10, 40)})
        return {"jobs": jobs}
    if task_id == "P16":
        return {"hex": " ".join(f"{value:02x}" for value in
                                ints(rng.randint(1, 64), 0, 255))}
    if task_id == "P17":
        parents = [-1] + [rng.randrange(i) for i in range(1, rng.randint(2, 30))]
        return {"parent": parents, "queries": [
            [rng.randrange(len(parents)), rng.randrange(len(parents))]
            for _ in range(rng.randint(1, 22))]}
    if task_id == "P18":
        return {"text": word(rng.randint(1, 22), "abc🙂")}
    if task_id == "P19":
        atoms = ["ab", '"a b"', '""', "a\\ b", 'x\\"y', " ", "\t", "z\\"]
        return {"line": " ".join(rng.choice(atoms)
                                 for _ in range(rng.randint(1, 15)))}
    if task_id == "P20":
        expressions = ["({a}+{b})*({c}-{d})/{e}",
                       "-{a}/({b}+1)+({c}*{d})",
                       "{a} / {b} / {c} + {d}",
                       "({a} + ({b} - {c})) / ({d} - {e})"]
        template = rng.choice(expressions)
        vals = {name: rng.randint(0, 17) for name in "abcde"}
        return {"expression": template.format(**vals)}
    raise KeyError(task_id)


# NOEMA programming v2 reference programs. These are trusted, standalone
# implementations with only stdlib imports inside each solve(data) body.
# Historical v1 solvers above remain useful for archival comparisons, but
# v2 generation below exposes only the following reference implementations.
def _v2_p01(data: str) -> str:
    import json
    obj = json.loads(data)
    values = obj["numbers"][:]
    n = len(values)
    bit = [0] * (n + 1)

    def add(i, delta):
        i += 1
        while i <= n:
            bit[i] += delta
            i += i & -i

    def prefix(i):
        total = 0
        while i:
            total += bit[i]
            i -= i & -i
        return total

    for i, number in enumerate(values):
        add(i, (1 if i % 2 == 0 else -1) * abs(number))
    answer = []
    for operation in obj["operations"]:
        if operation[0] == "set":
            _, i, value = operation
            sign = 1 if i % 2 == 0 else -1
            add(i, sign * (abs(value) - abs(values[i])))
            values[i] = value
        else:
            _, left, right = operation
            total = prefix(right + 1) - prefix(left)
            answer.append(total * (1 if left % 2 == 0 else -1) % 97)
    return json.dumps(answer, separators=(",", ":"))


def _v2_p02(data: str) -> str:
    import json
    obj = json.loads(data)
    active = {}
    for a, b in obj["segments"]:
        key = (min(a, b), max(a, b))
        active[key] = active.get(key, 0) + 1

    def coverage():
        events = {}
        for (a, b), count in active.items():
            if count:
                events[a] = events.get(a, 0) + count
                events[b + 1] = events.get(b + 1, 0) - count
        total = 0
        depth = 0
        previous = None
        for point, change in sorted(events.items()):
            if depth > 0 and previous is not None:
                total += point - previous
            depth += change
            previous = point
        return total

    outputs = [coverage()]
    for action, a, b in obj["events"]:
        key = (min(a, b), max(a, b))
        if action == "add":
            active[key] = active.get(key, 0) + 1
        else:
            active[key] -= 1
        outputs.append(coverage())
    return json.dumps(outputs, separators=(",", ":"))


def _v2_p03(data: str) -> str:
    import json
    obj = json.loads(data)
    tokens = obj["tokens"]
    output = []
    for left, right, k in obj["queries"]:
        counts = {}
        first = {}
        for i in range(left, right):
            token = tokens[i]
            counts[token] = counts.get(token, 0) + 1
            first.setdefault(token, i)
        ranked = sorted(counts, key=lambda token: (-counts[token], first[token]))
        output.append(ranked[:max(k, 0)])
    return json.dumps(output, ensure_ascii=False, separators=(",", ":"))


def _v2_p04(data: str) -> str:
    import heapq
    import json
    obj = json.loads(data)
    grid = obj["grid"]
    start = tuple(obj["start"])
    target = tuple(obj["target"])
    rows = len(grid)
    cols = len(grid[0]) if rows else 0

    def allowed(position):
        r, c = position
        return 0 <= r < rows and 0 <= c < cols and grid[r][c] != "#"

    if not allowed(start) or not allowed(target):
        return "-1"
    sr, sc = start
    initial = 1 << (ord(grid[sr][sc]) - ord("a")) if grid[sr][sc] in "ab" else 0
    if grid[sr][sc] in "AB":
        return "-1"
    queue = [(0, sr, sc, initial)]
    best = {(sr, sc, initial): 0}
    while queue:
        cost, r, c, keys = heapq.heappop(queue)
        if best[(r, c, keys)] != cost:
            continue
        if (r, c) == target:
            return str(cost)
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if not allowed((nr, nc)):
                continue
            tile = grid[nr][nc]
            if tile in "AB" and not keys & (1 << (ord(tile) - ord("A"))):
                continue
            next_keys = keys
            if tile in "ab":
                next_keys |= 1 << (ord(tile) - ord("a"))
            step = int(tile) if tile in "234" else 1
            state = (nr, nc, next_keys)
            updated = cost + step
            if updated < best.get(state, 10**30):
                best[state] = updated
                heapq.heappush(queue, (updated, nr, nc, next_keys))
    return "-1"


def _v2_p05(data: str) -> str:
    import json
    obj = json.loads(data)
    a, b = obj["a"], obj["b"]
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1,
                           dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
            if (i > 1 and j > 1 and a[i - 1] == b[j - 2]
                    and a[i - 2] == b[j - 1]):
                dp[i][j] = min(dp[i][j], dp[i - 2][j - 2] + 1)
    return str(dp[n][m])


def _v2_p06(data: str) -> str:
    import json
    text = json.loads(data)["text"]
    stack = []
    base = -1
    longest = 0
    starts = []
    close = {")": "(", "]": "[", "}": "{"}
    for i, ch in enumerate(text):
        if ch in "([{":
            stack.append((ch, i))
        elif ch in close:
            if stack and stack[-1][0] == close[ch]:
                stack.pop()
                left = stack[-1][1] if stack else base
                length = i - left
                if length > longest:
                    longest, starts = length, [left + 1]
                elif length == longest and length:
                    starts.append(left + 1)
            else:
                base = i
                stack.clear()
        else:
            base = i
            stack.clear()
    return json.dumps({"length": longest, "starts": starts},
                      separators=(",", ":"))


def _v2_p07(data: str) -> str:
    import heapq
    import json
    obj = json.loads(data)
    vertices = obj["vertices"]
    incoming = {vertex: 0 for vertex in vertices}
    outgoing = {vertex: set() for vertex in vertices}
    layer = {vertex: 0 for vertex in vertices}
    for first, second in obj["edges"]:
        if second not in outgoing[first]:
            outgoing[first].add(second)
            incoming[second] += 1
    ready = [vertex for vertex in vertices if incoming[vertex] == 0]
    heapq.heapify(ready)
    order = []
    unique = True
    while ready:
        if len(ready) != 1:
            unique = False
        vertex = heapq.heappop(ready)
        order.append(vertex)
        for other in outgoing[vertex]:
            layer[other] = max(layer[other], layer[vertex] + 1)
            incoming[other] -= 1
            if incoming[other] == 0:
                heapq.heappush(ready, other)
    if len(order) < len(vertices):
        return "CYCLE"
    layers = [[] for _ in range(max(layer.values(), default=-1) + 1)]
    for vertex in order:
        layers[layer[vertex]].append(vertex)
    return json.dumps({"order": order, "unique": unique,
                       "layers": [sorted(group) for group in layers]},
                      ensure_ascii=False, separators=(",", ":"))


def _v2_p08(data: str) -> str:
    import json
    from functools import lru_cache
    text = json.loads(data)["text"]
    n = len(text)

    @lru_cache(None)
    def minimum(left, right):
        size = right - left
        best = size
        for middle in range(left + 1, right):
            best = min(best, minimum(left, middle) + minimum(middle, right))
        for length in range(1, size // 2 + 1):
            if size % length:
                continue
            period = text[left:left + length]
            if period * (size // length) == text[left:right]:
                count = size // length
                best = min(best, len(str(count)) + 2 + minimum(left, left + length))
        return best

    return str(minimum(0, n))


def _v2_p09(data: str) -> str:
    import json
    obj = json.loads(data)
    symbols = "0123456789ABCDEF"
    output = []
    for base in obj["bases"]:
        number = obj["number"]
        if number == 0:
            output.append("0")
            continue
        digits = []
        while number:
            number, remainder = divmod(number, base)
            if remainder < 0:
                remainder -= base
                number += 1
            digits.append(symbols[remainder])
        output.append("".join(reversed(digits)))
    return json.dumps(output, separators=(",", ":"))


def _v2_p10(data: str) -> str:
    import json
    obj = json.loads(data)
    amount = obj["amount"]
    infinity = amount + 1
    best = [infinity] * (amount + 1)
    ways = [0] * (amount + 1)
    best[0], ways[0] = 0, 1
    mod = 1000000007
    for denomination, limit in obj["coins"]:
        next_best = [infinity] * (amount + 1)
        next_ways = [0] * (amount + 1)
        for value in range(amount + 1):
            for count in range(min(limit, value // denomination) + 1):
                previous = value - count * denomination
                if best[previous] == infinity:
                    continue
                candidate = best[previous] + count
                if candidate < next_best[value]:
                    next_best[value] = candidate
                    next_ways[value] = ways[previous]
                elif candidate == next_best[value]:
                    next_ways[value] = (next_ways[value] + ways[previous]) % mod
        best, ways = next_best, next_ways
    answer = {"min": best[amount] if best[amount] != infinity else -1,
              "ways": ways[amount] if best[amount] != infinity else 0}
    return json.dumps(answer, separators=(",", ":"))


def _v2_p11(data: str) -> str:
    import json
    obj = json.loads(data)
    matrix = [row[:] for row in obj["matrix"]]
    for action in obj["ops"]:
        if action == "cw":
            matrix = [list(row) for row in zip(*matrix[::-1])] if matrix else []
        elif action == "ccw":
            matrix = [list(row) for row in zip(*matrix)][::-1] if matrix else []
        elif action == "half":
            matrix = [row[::-1] for row in matrix[::-1]]
        elif action == "h":
            matrix = [row[::-1] for row in matrix]
        elif action == "v":
            matrix = matrix[::-1]
    sums = [sum(matrix[r][c] for r in range(r0, r1 + 1)
                for c in range(c0, c1 + 1))
            for r0, c0, r1, c1 in obj["queries"]]
    return json.dumps({"matrix": matrix, "sums": sums}, separators=(",", ":"))


def _v2_p12(data: str) -> str:
    import bisect
    import json
    from collections import deque
    from fractions import Fraction
    obj = json.loads(data)
    numbers = obj["numbers"]
    width = obj["window"]
    maxima = []
    medians = []
    if 1 <= width <= len(numbers):
        indices = deque()
        ordered = []
        for i, number in enumerate(numbers):
            while indices and indices[0] <= i - width:
                indices.popleft()
            while indices and numbers[indices[-1]] <= number:
                indices.pop()
            indices.append(i)
            if i >= width:
                position = bisect.bisect_left(ordered, numbers[i - width])
                ordered.pop(position)
            bisect.insort(ordered, number)
            if i >= width - 1:
                maxima.append(numbers[indices[0]])
                if width % 2:
                    median = Fraction(ordered[width // 2])
                else:
                    median = Fraction(ordered[width // 2 - 1] +
                                      ordered[width // 2], 2)
                medians.append(str(median))
    return json.dumps({"maxima": maxima, "medians": medians},
                      separators=(",", ":"))


def _v2_p13(data: str) -> str:
    import json
    from collections import deque
    obj = json.loads(data)
    links = obj["links"]
    pending = deque(obj["path"].split("/"))
    resolved = []
    expansions = 0
    while pending:
        part = pending.popleft()
        if part in ("", "."):
            continue
        if part == "..":
            if resolved:
                resolved.pop()
            continue
        resolved.append(part)
        current = "/" + "/".join(resolved)
        if current in links:
            expansions += 1
            if expansions > 40:
                return "LOOP"
            pending.extendleft(reversed(links[current].split("/")))
            resolved = []
    return "/" + "/".join(resolved)


def _v2_p14(data: str) -> str:
    import json
    obj = json.loads(data)
    selected = {}
    corrupt = set()
    required = set(range(obj["start"], obj["start"] + obj["count"]))
    for fragment in obj["fragments"]:
        seq = fragment["seq"]
        if seq not in required:
            continue
        if sum(fragment["payload"].encode("utf-8")) % 256 != fragment["crc"]:
            corrupt.add(seq)
        else:
            selected.setdefault(seq, fragment["payload"])
    indexes = range(obj["start"], obj["start"] + obj["count"])
    missing = [seq for seq in indexes if seq not in selected]
    message = None if missing else "".join(selected[seq] for seq in indexes)
    return json.dumps({"message": message, "missing": missing,
                       "corrupt": sorted(corrupt)},
                      ensure_ascii=False, separators=(",", ":"))


def _v2_p15(data: str) -> str:
    import bisect
    import json
    obj = json.loads(data)
    jobs = sorted(obj["jobs"], key=lambda item: (item["end"], item["start"]))
    groups = {group: i for i, group in
              enumerate(sorted({job["group"] for job in jobs}))}
    size = 1 << len(groups)
    bad = -10**30
    best = [[bad] * size for _ in range(len(jobs) + 1)]
    best[0][0] = 0
    ends = [job["end"] for job in jobs]
    for i, job in enumerate(jobs):
        best[i + 1] = best[i][:]
        previous = bisect.bisect_right(
            ends, job["start"] - obj["cooldown"], 0, i
        )
        bit = 1 << groups[job["group"]]
        for used in range(size):
            if used & bit or best[previous][used] == bad:
                continue
            chosen = used | bit
            best[i + 1][chosen] = max(
                best[i + 1][chosen], best[previous][used] + job["value"]
            )
    return str(max(best[-1]))


def _v2_p16(data: str) -> str:
    import json
    obj = json.loads(data)
    crc = obj["init"]
    for byte in bytes.fromhex(obj["hex"]):
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ (0x1021 if crc & 0x8000 else 0)) & 0xFFFF
    return f"{crc:04X}"


def _v2_p17(data: str) -> str:
    import json
    obj = json.loads(data)
    parent = obj["parent"]
    n = len(parent)
    size = max(1, n.bit_length())
    up = [[0] * n for _ in range(size)]
    depth = [0] * n
    for node in range(n):
        up[0][node] = max(parent[node], 0)
        if node:
            depth[node] = depth[parent[node]] + 1
    for k in range(1, size):
        for node in range(n):
            up[k][node] = up[k - 1][up[k - 1][node]]

    def lca(a, b):
        if depth[a] < depth[b]:
            a, b = b, a
        difference = depth[a] - depth[b]
        for k in range(size):
            if difference & (1 << k):
                a = up[k][a]
        if a == b:
            return a
        for k in range(size - 1, -1, -1):
            if up[k][a] != up[k][b]:
                a = up[k][a]
                b = up[k][b]
        return up[0][a]

    answers = []
    for root, a, b in obj["queries"]:
        candidates = (lca(a, b), lca(a, root), lca(b, root))
        answers.append(max(candidates, key=lambda node: depth[node]))
    return json.dumps(answers, separators=(",", ":"))


def _v2_p18(data: str) -> str:
    import json
    text = json.loads(data)["text"]
    n = len(text)
    pal = [[False] * n for _ in range(n)]
    for end in range(n):
        for start in range(end, -1, -1):
            pal[start][end] = text[start] == text[end] and (
                end - start < 2 or pal[start + 1][end - 1]
            )
    best = [n + 1] * (n + 1)
    ways = [0] * (n + 1)
    best[0], ways[0] = 0, 1
    for end in range(1, n + 1):
        for start in range(end):
            if pal[start][end - 1]:
                candidate = best[start] + 1
                if candidate < best[end]:
                    best[end], ways[end] = candidate, ways[start]
                elif candidate == best[end]:
                    ways[end] = (ways[end] + ways[start]) % 1000000007
    return json.dumps({"cuts": max(0, best[n] - 1), "ways": ways[n]},
                      separators=(",", ":"))


def _v2_p19(data: str) -> str:
    import json
    obj = json.loads(data)
    line, variables = obj["line"], obj["vars"]
    state = "plain"
    i = 0
    current = []
    active = False
    tokens = []
    while i < len(line):
        char = line[i]
        if char == "'" and state != "double":
            state = "plain" if state == "single" else "single"
            active = True
            i += 1
        elif char == '"' and state != "single":
            state = "plain" if state == "double" else "double"
            active = True
            i += 1
        elif char == "\\" and state != "single":
            i += 1
            if i == len(line):
                return "ERROR"
            current.append(line[i])
            active = True
            i += 1
        elif char == "$" and state != "single" and line[i:i + 2] == "$" + "{":
            close = line.find("}", i + 2)
            if close < 0:
                return "ERROR"
            name = line[i + 2:close]
            if (not name or not (name[0].isascii() and
                                  (name[0].isalpha() or name[0] == "_")) or
                    any(not (ch.isascii() and (ch.isalnum() or ch == "_"))
                        for ch in name)):
                return "ERROR"
            current.append(variables.get(name, ""))
            active = True
            i = close + 1
        elif char in " \t" and state == "plain":
            if active:
                tokens.append("".join(current))
                current = []
                active = False
            i += 1
        else:
            current.append(char)
            active = True
            i += 1
    if state != "plain":
        return "ERROR"
    if active:
        tokens.append("".join(current))
    return json.dumps(tokens, ensure_ascii=False, separators=(",", ":"))


def _v2_p20(data: str) -> str:
    import json
    from fractions import Fraction
    text = json.loads(data)["expression"]
    position = 0

    def spaces():
        nonlocal position
        while position < len(text) and text[position] in " \t\n":
            position += 1

    def atom():
        nonlocal position
        spaces()
        if position < len(text) and text[position] == "(":
            position += 1
            result = expression()
            spaces()
            if position >= len(text) or text[position] != ")":
                raise ValueError("missing )")
            position += 1
            return result
        begin = position
        while position < len(text) and text[position] in "0123456789":
            position += 1
        if position == begin:
            raise ValueError("expected number")
        return Fraction(int(text[begin:position]))

    def power():
        nonlocal position
        base = atom()
        spaces()
        if position < len(text) and text[position] == "^":
            position += 1
            exponent = unary()
            if exponent.denominator != 1 or abs(exponent.numerator) > 12:
                raise ValueError("exponent must be a bounded integer")
            return base ** exponent.numerator
        return base

    def unary():
        nonlocal position
        spaces()
        if position < len(text) and text[position] in "+-":
            sign = text[position]
            position += 1
            result = unary()
            return -result if sign == "-" else result
        return power()

    def product():
        nonlocal position
        result = unary()
        while True:
            spaces()
            if position >= len(text) or text[position] not in "*/":
                return result
            op = text[position]
            position += 1
            other = unary()
            result = result * other if op == "*" else result / other

    def expression():
        nonlocal position
        result = product()
        while True:
            spaces()
            if position >= len(text) or text[position] not in "+-":
                return result
            op = text[position]
            position += 1
            other = product()
            result = result + other if op == "+" else result - other

    try:
        result = expression()
        spaces()
        if position != len(text):
            return "ERROR"
        return str(result)
    except ZeroDivisionError:
        return "DIV0"
    except (ValueError, RecursionError, OverflowError):
        return "ERROR"


_V2_SPECS = {
    "P01": (
        "Mutable alternating range checksum",
        "Input: {numbers:[integers],operations:[['set',i,x]|['query',l,r],...]}. "
        "Zero-based indices are valid; l<=r inclusive. Apply operations in order. "
        "For a query, compute (abs(a[l])-abs(a[l+1])+abs(a[l+2])-...) modulo 97 "
        "as an integer 0..96. Return compact JSON array of query answers. "
        "Sets affect later queries; numbers and operations may be empty.",
        "hard",
        [{"numbers":[8,-3,5],"operations":[["query",0,2],["set",1,9],["query",1,2]]},
         {"numbers":[],"operations":[]}],
        [{"numbers":[-98],"operations":[["query",0,0],["set",0,97],["query",0,0]]},
         {"numbers":[0,0,0,0],"operations":[["set",3,-2],["query",2,3]]},
         {"numbers":[97,-98,194,250],"operations":[["query",1,3],["set",0,-8],["query",0,3]]},
         {"numbers":[1,2,3,4,5,6],"operations":[["query",0,5],["query",2,5]]}],
    ),
    "P02": (
        "Dynamic multiset interval union",
        "Input: {segments:[[a,b],...],events:[['add'|'remove',a,b],...]}. "
        "Intervals are inclusive integers, possibly reversed, with unbounded "
        "coordinates. Normalize endpoints. Initial segments and subsequent add "
        "operations form a multiset: remove deletes ONE copy of the normalized "
        "pair and is guaranteed to refer to a present copy. Return compact JSON "
        "array with the union's count of distinct integers initially and after "
        "each event (length is number of events + 1). Never enumerate huge spans.",
        "hard",
        [{"segments":[[1,3],[3,7]],"events":[["remove",1,3],["add",9,11]]},
         {"segments":[],"events":[["add",-2,1],["add",1,3],["remove",1,-2]]}],
        [{"segments":[],"events":[]},
         {"segments":[[4,2],[2,4]],"events":[["remove",2,4],["remove",4,2]]},
         {"segments":[[-10**9,10**9]],"events":[["add",0,2],["remove",0,2]]},
         {"segments":[[0,0]],"events":[["add",2,2],["add",1,1],["remove",0,0]]}],
    ),
    "P03": (
        "Stable frequency ranking over subarrays",
        "Input: {tokens:[strings],queries:[[l,r,k],...]}. Each query uses "
        "zero-based half-open slice tokens[l:r] with 0<=l<=r<=len(tokens). "
        "List at most max(0,k) DISTINCT strings ranked by descending count "
        "inside that slice, breaking ties by FIRST position inside the slice. "
        "Return compact JSON array of query result arrays; Unicode/case are "
        "compared exactly, with no normalization.",
        "hard",
        [{"tokens":["red","blue","red","blue","a"],"queries":[[0,5,2],[1,4,3]]},
         {"tokens":[],"queries":[[0,0,5]]}],
        [{"tokens":["a","b","c"],"queries":[[0,3,2],[1,1,3]]},
         {"tokens":["é","🙂","é","🙂","x"],"queries":[[1,5,9]]},
         {"tokens":["","","x"],"queries":[[0,3,0]]},
         {"tokens":["b","a","a","b","a"],"queries":[[0,5,-2],[2,5,2]]}],
    ),
    "P04": (
        "Weighted labyrinth with doors and keys",
        "Input: {grid:[equal-length strings],start:[row,col],target:[row,col]}. "
        "The robot moves in four directions (up/down/left/right). # is a wall; "
        ". costs 1 on entry; digits 2/3/4 cost their integer value on entry. "
        "Lowercase a,b are keys (entry cost 1, retained permanently); uppercase "
        "A,B are doors (entry cost 1, requiring the corresponding key). A start "
        "tile contributes no entry cost; keys at start are collected, starting "
        "on a locked door is invalid. Return minimum TOTAL ENTRY COST, not moves, "
        "or -1 for inaccessible or invalid endpoints. Start=target costs 0.",
        "hard",
        [{"grid":[".aA.",".#2.","...."],"start":[0,0],"target":[0,3]},
         {"grid":[".A"],"start":[0,0],"target":[0,1]}],
        [{"grid":["."],"start":[0,0],"target":[0,0]},
         {"grid":[".4.","..."],"start":[0,0],"target":[0,2]},
         {"grid":["#"],"start":[0,0],"target":[0,0]},
         {"grid":[".bB4","###.","...."],"start":[0,0],"target":[2,3]}],
    ),
    "P05": (
        "Unicode optimal-string-alignment distance",
        "Input: {a:string,b:string}. Minimum edit cost with insertion, deletion, "
        "substitution of ONE Unicode code point and transposition of TWO "
        "ADJACENT, different code points, all costing 1. Use optimal string "
        "alignment distance (restricted Damerau-Levenshtein): a substring "
        "cannot participate in more than one transposition; use the recurrence "
        "d[i-2,j-2]+1 only when adjacent source/target characters cross. "
        "Return the nonnegative integer cost as a string.",
        "hard",
        [{"a":"ca","b":"ac"},{"a":"kitten","b":"sitting"}],
        [{"a":"","b":""},{"a":"🙂é","b":"é🙂"},{"a":"abcd","b":"badc"},
         {"a":"ca","b":"abc"}],
    ),
    "P06": (
        "All longest mixed-bracket substrings",
        "Input: {text:string}. A valid substring is a contiguous nonempty "
        "properly nested sequence using matching (),[],{} pairs. Any other "
        "character is a hard separator. Return compact JSON object "
        "{'length':L,'starts':[zero-based start indices of EVERY valid "
        "substring of maximum length L, in increasing order]}. "
        "For no valid nonempty substring use {'length':0,'starts':[]}.",
        "hard",
        [{"text":"([])x{}"},{"text":"([)]"}],
        [{"text":""},{"text":"()[]()"},{"text":"{}x()x[]"},{"text":"{[()]}}(["}],
    ),
    "P07": (
        "Dependency DAG order, uniqueness and critical layers",
        "Input: {vertices:[distinct strings],edges:[[before,after],...]}; edges "
        "refer only to given vertices. Duplicate edges count once, self loops "
        "are cycles. For any directed cycle return literal CYCLE. Otherwise "
        "return compact JSON {'order':lexicographically smallest topological "
        "ordering,'unique':boolean (whether EXACTLY ONE topological ordering "
        "exists),'layers':[[vertices at depth 0],...]}. Depth is 0 for sources "
        "and 1+MAX depth of predecessors otherwise; sort each layer lexically.",
        "hard",
        [{"vertices":["c","a","b"],"edges":[["a","c"],["b","c"]]},
         {"vertices":["a","b"],"edges":[["a","b"],["b","a"]]}],
        [{"vertices":[],"edges":[]},
         {"vertices":["a","b"],"edges":[["a","b"],["a","b"]]},
         {"vertices":["z","a","q"],"edges":[]},
         {"vertices":["a"],"edges":[["a","a"]]}],
    ),
    "P08": (
        "Optimal repetition-grammar compression length",
        "Input: {text:string} of Unicode code points. Compute the MINIMUM "
        "length of an encoding using only: literal code points (cost 1 each), "
        "concatenation of two encodings (sum of costs), or k(E), representing "
        "exactly k>=2 consecutive copies of the decoded substring E (cost "
        "digits(k)+2+cost(E), decimal digits and both parentheses count). "
        "Nesting is allowed. Return ONLY the minimum length as an integer "
        "string. The empty string has cost 0. No escaping cost for literals.",
        "hard",
        [{"text":"aaaaaa"},{"text":"abababab"}],
        [{"text":""},{"text":"abcabcabc"},{"text":"🙂🙂🙂🙂🙂"},{"text":"aabbaabbaabb"}],
    ),
    "P09": (
        "Multi-base canonical negative radix",
        "Input: {number:integer,bases:[integers]}. Each base is in -16..-2. "
        "For each base, return the UNIQUE positional representation of number "
        "using digit values 0..abs(base)-1 and alphabet 0123456789ABCDEF, "
        "without leading zeroes (0 maps to '0'). Return a compact JSON array "
        "of strings in bases order. number may be negative or arbitrarily "
        "large; never use floating point.",
        "hard",
        [{"number":12,"bases":[-2,-3,-10]},{"number":-1,"bases":[-2,-16]}],
        [{"number":0,"bases":[-2,-16]},{"number":-13,"bases":[-2,-3,-7]},
         {"number":10**35,"bases":[-2,-5,-16]},
         {"number":-(10**34+123),"bases":[-16,-3]}],
    ),
    "P10": (
        "Bounded coins: minimum count and optimal combinations",
        "Input: {coins:[[denomination,maximum_count],...],amount:nonnegative "
        "integer}. Denominations are DISTINCT positive integers; counts are "
        "nonnegative integers. Find the MINIMUM number of coins to obtain "
        "exactly amount within counts and the number of distinct denomination-"
        "count vectors achieving that minimum, modulo 1000000007. Return "
        "compact JSON {'min':min-count-or--1,'ways':number}; impossible "
        "gives {'min':-1,'ways':0}, amount=0 gives {'min':0,'ways':1}.",
        "hard",
        [{"coins":[[1,4],[3,2],[4,2]],"amount":6},
         {"coins":[[4,1],[6,1]],"amount":7}],
        [{"coins":[],"amount":0},{"coins":[],"amount":5},
         {"coins":[[7,2]],"amount":14},
         {"coins":[[1,8],[2,4],[3,3]],"amount":6}],
    ),
    "P11": (
        "Matrix transformations and rectangle sums",
        "Input: {matrix:[rectangular rows of integers],ops:[string],"
        "queries:[[r0,c0,r1,c1],...]}. Apply operations in order: cw=90 degrees "
        "clockwise, ccw=90 anticlockwise, half=180 degrees, h=mirror left/right, "
        "v=mirror top/bottom. Queries are VALID inclusive rectangles in the "
        "FINAL matrix (r0<=r1,c0<=c1). Return compact JSON "
        "{'matrix':transformed matrix,'sums':[sum of each query rectangle]}. "
        "Empty matrix or zero columns produces [] and requires no queries.",
        "hard",
        [{"matrix":[[1,2,3],[4,5,6]],"ops":["cw","h"],
          "queries":[[0,0,1,1]]},
         {"matrix":[],"ops":["cw"],"queries":[]}],
        [{"matrix":[[42]],"ops":["v","half"],"queries":[[0,0,0,0]]},
         {"matrix":[[1],[2],[3]],"ops":["ccw"],"queries":[[0,0,0,2]]},
         {"matrix":[[],[]],"ops":["cw"],"queries":[]},
         {"matrix":[[0,-1],[5,7],[-9,10]],"ops":["half","cw","v"],
          "queries":[[0,0,1,2]]}],
    ),
    "P12": (
        "Sliding maximum plus exact rational median",
        "Input: {numbers:[integers],window:integer}. For every length-window "
        "consecutive slice (left to right), return its maximum and median. "
        "Odd windows use the middle value after sorting. Even windows use "
        "the exact average of the two middle values, returned as an integer "
        "or reduced signed numerator/positive-denominator string. Return "
        "compact JSON {'maxima':[integers],'medians':[strings]}. "
        "If window<1 or window>length, both arrays are empty.",
        "hard",
        [{"numbers":[4,2,12,3,8],"window":2},
         {"numbers":[1,2],"window":5}],
        [{"numbers":[],"window":1},{"numbers":[9,9,9],"window":2},
         {"numbers":[-4,-1,-8],"window":1},
         {"numbers":[5,4,3,2],"window":4}],
    ),
    "P13": (
        "Rooted symlink-aware path resolution",
        "Input: {path:string,links:{absolute-link-path:absolute-target-path}}. "
        "All link keys and targets are canonical absolute strings (no '.'/'..', "
        "no repeated slash), and never point to real files. Split path by '/', "
        "ignore empty and '.' segments, process '..' without leaving root. "
        "After appending EACH ordinary segment, if its full resolved path is "
        "a link key, immediately restart resolution from that link's ABSOLUTE "
        "target, then process the remaining original path. Link targets can "
        "contain other links. Return 'LOOP' if more than 40 links are expanded "
        "(including repeated cycles); otherwise the canonical rooted path.",
        "hard",
        [{"path":"/a/x/../z","links":{"/a":"/real"}},
         {"path":"/x","links":{"/x":"/y","/y":"/x"}}],
        [{"path":"../../","links":{}},{"path":"/a/b","links":{"/a":"/z"}},
         {"path":"/a/b/../c","links":{"/a":"/q"}},
         {"path":"/x/a","links":{"/x":"/y","/y":"/z"}}],
    ),
    "P14": (
        "Out-of-order packet assembly with integrity checks",
        "Input: {fragments:[{'seq':integer,'payload':string,'crc':integer},...],"
        "start:integer,count:nonnegative integer}. crc must equal "
        "sum(UTF-8 bytes of payload) modulo 256. Ignore out-of-range sequences. "
        "For each required seq choose the FIRST VALID fragment (bad ones do "
        "not block later valid duplicates). Return compact JSON with keys in "
        "this order: {'message':concatenated payloads or null if missing, "
        "'missing':[required seq with no valid fragment in ascending order], "
        "'corrupt':[required seq with ANY invalid fragment, sorted distinct]}. "
        "For count=0 message='' and both lists empty.",
        "hard",
        [{"fragments":[{"seq":2,"payload":"B","crc":66},
                        {"seq":1,"payload":"A","crc":0},
                        {"seq":1,"payload":"A","crc":65}],
          "start":1,"count":2},
         {"fragments":[],"start":5,"count":1}],
        [{"fragments":[],"start":-1,"count":0},
         {"fragments":[{"seq":0,"payload":"","crc":0}],"start":0,"count":1},
         {"fragments":[{"seq":9,"payload":"x","crc":120}],"start":7,"count":3},
         {"fragments":[{"seq":-1,"payload":"🙂","crc":0},
                       {"seq":-1,"payload":"🙂","crc":sum("🙂".encode())%256}],
          "start":-1,"count":1}],
    ),
    "P15": (
        "Grouped cooldown weighted interval scheduling",
        "Input: {jobs:[{'start':int,'end':int,'value':int,'group':string},...],"
        "cooldown:nonnegative integer}. Each job occupies [start,end), "
        "start<end. Select nonoverlapping jobs in chronological order, "
        "requiring next.start>=previous.end+cooldown. No TWO selected jobs "
        "may have the same group (even if their times do not overlap). "
        "Maximize sum of signed job values. Empty schedule is permitted "
        "with value zero. Return that maximum as an integer string. "
        "At most 7 distinct group names.",
        "hard",
        [{"jobs":[{"start":0,"end":2,"value":8,"group":"a"},
                  {"start":2,"end":4,"value":8,"group":"b"},
                  {"start":5,"end":6,"value":5,"group":"a"}],"cooldown":1},
         {"jobs":[],"cooldown":3}],
        [{"jobs":[{"start":0,"end":1,"value":-9,"group":"x"}],"cooldown":0},
         {"jobs":[{"start":0,"end":1,"value":4,"group":"a"},
                  {"start":1,"end":2,"value":5,"group":"a"}],"cooldown":0},
         {"jobs":[{"start":1,"end":5,"value":20,"group":"a"},
                  {"start":5,"end":8,"value":15,"group":"b"},
                  {"start":6,"end":9,"value":10,"group":"c"}],"cooldown":1},
         {"jobs":[{"start":-3,"end":-1,"value":6,"group":"a"},
                  {"start":-1,"end":2,"value":8,"group":"b"}],"cooldown":2}],
    ),
    "P16": (
        "Streaming CRC-16 CCITT-FALSE",
        "Input: {hex:string,init:integer 0..65535}. Decode consecutive "
        "hexadecimal byte pairs (optional ASCII spaces between pairs). "
        "Starting at init, for each byte XOR it into the HIGH byte of "
        "the 16-bit register and perform 8 MSB-first polynomial steps "
        "using 0x1021, keeping 16 bits; do not reflect or post-XOR. "
        "Return exactly four UPPERCASE hexadecimal digits.",
        "hard",
        [{"hex":"31 32 33 34 35 36 37 38 39","init":65535},
         {"hex":"","init":48879}],
        [{"hex":"ff","init":0},{"hex":"000000","init":65535},
         {"hex":"800102","init":4660},{"hex":"deadbeef","init":65535}],
    ),
    "P17": (
        "Lowest common ancestors under changing roots",
        "Input: {parent:[-1,p1,...],queries:[[root,u,v],...]}. parent[0]=-1, "
        "and every parent[i] with i>0 is an index below i: a fixed tree. "
        "Each query IMAGINES re-rooting that undirected tree at 'root', "
        "and asks for the LCA of u and v under the new root. Queries are "
        "independent, no permanent mutation. Return compact JSON array of "
        "node indices. Node count and query count may be in the thousands.",
        "hard",
        [{"parent":[-1,0,0,1,1,2],"queries":[[0,3,4],[3,4,5]]},
         {"parent":[-1],"queries":[[0,0,0]]}],
        [{"parent":[-1,0,1,2],"queries":[[3,0,2],[1,2,3]]},
         {"parent":[-1,0,0],"queries":[]},
         {"parent":[-1,0,1,1,3,3],"queries":[[5,4,2],[2,4,5]]},
         {"parent":[-1,0,0,0],"queries":[[2,1,2],[3,3,3]]}],
    ),
    "P18": (
        "Palindrome cuts and number of optimal partitions",
        "Input: {text:string}. Partition into nonempty contiguous substrings "
        "which each read identically forward/backward by Unicode code point. "
        "Return compact JSON {'cuts':minimum number of boundaries between "
        "parts,'ways':number of DIFFERENT optimal partitions modulo "
        "1000000007}. For empty text use {'cuts':0,'ways':1}. "
        "Different boundary locations count as distinct partitions.",
        "hard",
        [{"text":"aab"},{"text":"abab"}],
        [{"text":""},{"text":"abc"},{"text":"abccbc"},{"text":"🙂x🙂y"}],
    ),
    "P19": (
        "Quoted lexer with variable expansion",
        "Input: {line:string,vars:{name:string,...}}. Space/tab separate tokens "
        "only OUTSIDE quotes. Single quotes preserve contents literally "
        "(including backslash, dollar, double quote). Double quotes remove "
        "the quotes and allow backslash escapes and variable expansion. "
        "Outside quotes backslash escapes the next character. In non-single "
        "contexts a variable reference uses dollar-sign followed by "
        "'{' then NAME then '}', with NAME matching ASCII "
        "[A-Za-z_][A-Za-z0-9_]*. Replace with vars.get(NAME,''); inserted "
        "text is NEVER re-tokenized. Empty quoted/expanded tokens are kept. "
        "Return compact JSON token array, or ERROR for unclosed quotes, "
        "trailing escapes or malformed variable references.",
        "hard",
        [{"line":"run 'two words' \"x y\"","vars":{}},
         {"line":"one " + "$" + "{X} two","vars":{"X":"a b"}}],
        [{"line":"","vars":{}},{"line":"'unterminated","vars":{}},
         {"line":"x\\","vars":{}},
         {"line":"'" + "$" + "{X}' \"" + "$" + "{X}\"",
          "vars":{"X":"🙂 hi"}}],
    ),
    "P20": (
        "Exact rational parser with right-associative exponentiation",
        "Input: {expression:string}. Parse decimal nonnegative integer literals, "
        "whitespace, (), unary +/-, binary +,-,*,/, and ^. Standard "
        "precedence: ^ binds tighter than unary +/- (so -2^2=-4); unary "
        "binds tighter than * and /; ^ is RIGHT-associative, including "
        "signed exponents (2^-2=1/4). Division and power use exact reduced "
        "rational arithmetic; exponent must evaluate to an INTEGER with "
        "absolute value <=12, else ERROR. Return integer or reduced n/d with "
        "positive d. 0^0=1, dividing by zero (also 0 raised to negative "
        "power) gives DIV0; all other syntax errors give ERROR.",
        "hard",
        [{"expression":"-2^2+3*(4-5)"},{"expression":"2^-2+1/4"}],
        [{"expression":""},{"expression":"2^3^2"},
         {"expression":"1/(2-2)"},{"expression":"2^(1/2)"}],
    ),
}


def _v2_random_input(task_id: str, rng: random.Random, slot: int) -> dict:
    """Bounded adversarial hidden cases, seeded independently for each task."""
    def numbers(size, lo=-10000, hi=10000):
        return [rng.randint(lo, hi) for _ in range(size)]

    def word(size, alphabet="abc🙂é"):
        return "".join(rng.choice(alphabet) for _ in range(size))

    if task_id == "P01":
        length = rng.randint(180, 800) if slot != 7 else 2200
        initial = numbers(length, -10**12, 10**12)
        operations = []
        for _ in range(rng.randint(30, 160)):
            if rng.random() < 0.45:
                operations.append(["set", rng.randrange(length), rng.randint(-10**12, 10**12)])
            else:
                a, b = sorted((rng.randrange(length), rng.randrange(length)))
                operations.append(["query", a, b])
        return {"numbers": initial, "operations": operations}
    if task_id == "P02":
        initial = [[rng.randint(-10**9, 10**9), rng.randint(-10**9, 10**9)]
                   for _ in range(rng.randint(0, 18))]
        active = [(min(a, b), max(a, b)) for a, b in initial]
        events = []
        for _ in range(rng.randint(14, 75)):
            if active and rng.random() < 0.45:
                index = rng.randrange(len(active))
                a, b = active.pop(index)
                events.append(["remove", a, b])
            else:
                a, b = rng.randint(-10**9, 10**9), rng.randint(-10**9, 10**9)
                active.append((min(a, b), max(a, b)))
                events.append(["add", a, b])
        return {"segments": initial, "events": events}
    if task_id == "P03":
        alphabet = ["a", "A", "", "🙂", "é", "e", "x", "y", "z",
                    "ab", "ba", "beta", "alpha", "ß", "0"]
        tokens = [rng.choice(alphabet) for _ in range(rng.randint(170, 750))]
        queries = []
        for _ in range(rng.randint(10, 38)):
            a, b = sorted((rng.randint(0, len(tokens)), rng.randint(0, len(tokens))))
            queries.append([a, b, rng.randint(-2, 20)])
        return {"tokens": tokens, "queries": queries}
    if task_id == "P04":
        height, width = rng.randint(6, 15), rng.randint(6, 15)
        grid = [["#" if rng.random() < .29 else rng.choice(".234")
                 for _ in range(width)] for _ in range(height)]
        start, target = [0, 0], [height - 1, width - 1]
        if slot >= 6:
            kind = rng.randrange(3)
            if kind == 0:
                start = [-1, 0]
            elif kind == 1:
                grid[0][0] = "#"
            else:
                grid[height // 2] = ["#"] * width
                grid[0][0] = "."
                grid[-1][-1] = "."
            return {"grid": ["".join(row) for row in grid],
                    "start": start, "target": target}
        # A known traversable route ensures that constant -1 never wins and
        # weights/key-door state cannot be replaced with ordinary BFS.
        for c in range(width):
            grid[0][c] = rng.choice(".234")
        for r in range(height):
            grid[r][-1] = rng.choice(".234")
        grid[0][0] = "."
        grid[0][1] = "a"
        grid[0][3] = "A"
        grid[-1][-1] = "."
        if slot % 2:
            grid[height - 2][-1] = "b"
        return {"grid": ["".join(row) for row in grid],
                "start": start, "target": target}
    if task_id == "P05":
        first = list(word(rng.randint(35, 95), "abcde🙂é"))
        second = first[:]
        for _ in range(rng.randint(4, 18)):
            if len(second) > 1 and rng.random() < .5:
                i = rng.randrange(len(second) - 1)
                second[i], second[i + 1] = second[i + 1], second[i]
            else:
                second[rng.randrange(len(second))] = rng.choice("abc🙂é")
        return {"a": "".join(first), "b": "".join(second)}
    if task_id == "P06":
        return {"text": word(rng.randint(100, 320), "([{}])x")}
    if task_id == "P07":
        count = rng.randint(8, 38)
        vertices = [f"v{i:02d}" for i in range(count)]
        rng.shuffle(vertices)
        edges = [[a, b] for i, a in enumerate(vertices)
                 for b in vertices[i + 1:] if rng.random() < .15]
        if slot % 4 == 0:
            edges.extend([[vertices[0], vertices[-1]],
                          [vertices[-1], vertices[0]]])
        if edges and slot % 3 == 1:
            edges.append(edges[0][:])
        return {"vertices": vertices, "edges": edges}
    if task_id == "P08":
        pattern = word(rng.randint(1, 6), "ab🙂c")
        text = pattern * rng.randint(3, 9) if slot % 2 else word(rng.randint(20, 37), "abc🙂")
        return {"text": text[:45]}
    if task_id == "P09":
        magnitude = rng.randint(10**18, 10**34)
        bases = rng.sample(range(-16, -1), rng.randint(2, 9))
        return {"number": magnitude * rng.choice((-1, 1)), "bases": bases}
    if task_id == "P10":
        denominations = rng.sample(range(1, 45), rng.randint(4, 11))
        return {"coins": [[d, rng.randint(0, 12)] for d in denominations],
                "amount": rng.randint(0, 190)}
    if task_id == "P11":
        height, width = rng.randint(1, 18), rng.randint(1, 17)
        matrix = [numbers(width, -50, 50) for _ in range(height)]
        ops = [rng.choice(("cw", "ccw", "half", "h", "v"))
               for _ in range(rng.randint(1, 9))]
        final_height, final_width = height, width
        for action in ops:
            if action in ("cw", "ccw"):
                final_height, final_width = final_width, final_height
        queries = []
        for _ in range(rng.randint(5, 25)):
            a, b = sorted((rng.randrange(final_height), rng.randrange(final_height)))
            c, d = sorted((rng.randrange(final_width), rng.randrange(final_width)))
            queries.append([a, c, b, d])
        return {"matrix": matrix, "ops": ops, "queries": queries}
    if task_id == "P12":
        series = numbers(rng.randint(80, 780), -600, 600)
        return {"numbers": series,
                "window": rng.choice((1, 2, len(series),
                                     rng.randint(2, len(series)), len(series) + 1))}
    if task_id == "P13":
        tag = f"d{rng.randint(100, 999)}"
        links = {f"/{tag}": "/root/sub",
                 "/root/sub/next": "/final",
                 f"/{tag}/deep": "/cycle"}
        if slot % 4 == 0:
            links["/final"] = f"/{tag}"
        elif slot % 3 == 0:
            links["/final"] = "/done"
        path = rng.choice((f"/{tag}/next/../file", f"/{tag}/next/x",
                           f"/{tag}/deep/a", f"/{tag}/next"))
        return {"path": path, "links": links}
    if task_id == "P14":
        start, count = rng.randint(-100, 100), rng.randint(3, 22)
        fragments = []
        for _ in range(rng.randint(12, 65)):
            seq = rng.randint(start - 3, start + count + 3)
            payload = word(rng.randint(0, 4), "abc🙂")
            checksum = sum(payload.encode("utf-8")) % 256
            if rng.random() < .28:
                checksum = (checksum + 1) % 256
            fragments.append({"seq": seq, "payload": payload, "crc": checksum})
        return {"fragments": fragments, "start": start, "count": count}
    if task_id == "P15":
        groups = [f"g{n}" for n in range(rng.randint(3, 7))]
        jobs = []
        for _ in range(rng.randint(18, 60)):
            start = rng.randint(-40, 100)
            jobs.append({"start": start, "end": start + rng.randint(1, 21),
                         "value": rng.randint(-50, 100),
                         "group": rng.choice(groups)})
        return {"jobs": jobs, "cooldown": rng.randint(0, 5)}
    if task_id == "P16":
        raw = numbers(rng.randint(0, 300), 0, 255)
        return {"hex": " ".join(f"{byte:02x}" for byte in raw),
                "init": rng.randint(0, 65535)}
    if task_id == "P17":
        n = rng.randint(100, 1600)
        parents = [-1] + [rng.randrange(i) for i in range(1, n)]
        queries = [[rng.randrange(n), rng.randrange(n), rng.randrange(n)]
                   for _ in range(rng.randint(40, 420))]
        return {"parent": parents, "queries": queries}
    if task_id == "P18":
        return {"text": word(rng.randint(30, 130), "abc🙂")}
    if task_id == "P19":
        # Keep malformed cases deliberately bounded. A high incidence of
        # ERROR would otherwise reward a constant-output shortcut.
        fragments = ["plain", "'single text'", "\"a b\"",
                     "x\\ y", "''", "🙂", "'a\\b'", "\"x\\\"y\"",
                     "$" + "{X}", "$" + "{MISSING}", "$" + "{_bad}", "z"]
        line = " ".join(rng.choice(fragments)
                        for _ in range(rng.randint(3, 14)))
        if slot == 7:
            line += rng.choice((" 'unterminated", " x\\",
                                " " + "$" + "{BAD-NAME}"))
        return {"line": line, "vars": {"X": "a b🙂", "_bad": ""}}
    if task_id == "P20":
        a, b, c, d = numbers(4, 0, 12)
        templates = (
            f"-({a}+{b})^2 + {c} / ({d}+1)",
            f"{a}^({b}-{c}) + {d}",
            f"({a}+{b})/({c}-{d})",
            f"2^3^2 - ({a}*{b})",
            f"({a}/{b+1})^(-2)",
            f"({a}+{b})^({c}/({d}+1))",
            f"({a}+({b}*{c})) / ({d}+1)",
        )
        return {"expression": rng.choice(templates)}
    raise KeyError(task_id)


_SOLVERS.update({
    f"P{i:02d}": globals()[f"_v2_p{i:02d}"] for i in range(1, 21)
})


# v3 algorithms deliberately use independent, standalone standard-library
# solutions. inspect.getsource exports each as a self-contained solve(data).
def _v3_p01(data: str) -> str:
    import json
    obj = json.loads(data)
    values = obj["numbers"][:]
    n = len(values)
    # Two Fenwick trees: parity-signed absolute sum and its index moment.
    trees = [[0] * (n + 1) for _ in range(2)]

    def update(index, old, new):
        difference = (abs(new) - abs(old)) * (1 if index % 2 == 0 else -1)
        index += 1
        position = index
        while index <= n:
            trees[0][index] += difference
            trees[1][index] += difference * position
            index += index & -index

    def prefix(tree, index):
        total = 0
        while index:
            total += tree[index]
            index -= index & -index
        return total

    for i, val in enumerate(values):
        update(i, 0, val)
    result = []
    for action in obj["operations"]:
        kind = action[0]
        if kind == "set":
            _, i, value = action
            update(i, values[i], value)
            values[i] = value
        elif kind == "swap":
            _, i, j = action
            left, right = values[i], values[j]
            update(i, left, right)
            update(j, right, left)
            values[i], values[j] = right, left
        else:
            _, left, right = action
            ordinary = prefix(trees[0], right + 1) - prefix(trees[0], left)
            moment = prefix(trees[1], right + 1) - prefix(trees[1], left)
            sign = 1 if left % 2 == 0 else -1
            result.append([sign * ordinary % 97,
                           sign * (moment - left * ordinary) % 97])
    return json.dumps(result, separators=(",", ":"))


def _v3_p02(data: str) -> str:
    import json
    obj = json.loads(data)
    active = {}
    for a, b in obj["segments"]:
        pair = min(a, b), max(a, b)
        active[pair] = active.get(pair, 0) + 1

    def measure(rank):
        intervals = sorted(pair for pair, count in active.items() if count)
        runs = []
        for a, b in intervals:
            if runs and a <= runs[-1][1] + 1:
                runs[-1][1] = max(b, runs[-1][1])
            else:
                runs.append([a, b])
        total = sum(b - a + 1 for a, b in runs)
        kth = None
        if 0 <= rank < total:
            for a, b in runs:
                span = b - a + 1
                if rank < span:
                    kth = a + rank
                    break
                rank -= span
        return [total, kth]

    answer = [measure(obj["ranks"][0])]
    for index, (operation, a, b) in enumerate(obj["events"]):
        pair = min(a, b), max(a, b)
        if operation == "add":
            active[pair] = active.get(pair, 0) + 1
        else:
            active[pair] -= 1
        answer.append(measure(obj["ranks"][index + 1]))
    return json.dumps(answer, separators=(",", ":"))


def _v3_p03(data: str) -> str:
    import json
    obj = json.loads(data)
    tokens = obj["tokens"][:]
    result = []
    for action in obj["operations"]:
        if action[0] == "set":
            _, index, value = action
            tokens[index] = value
        else:
            _, left, right, k = action
            counts, first = {}, {}
            for index in range(left, right):
                token = tokens[index]
                counts[token] = counts.get(token, 0) + 1
                first.setdefault(token, index - left)
            ranked = sorted(counts, key=lambda token: (-counts[token], first[token]))
            result.append([[token, counts[token], first[token]]
                           for token in ranked[:max(0, k)]])
    return json.dumps(result, separators=(",", ":"), ensure_ascii=False)


def _v3_p04(data: str) -> str:
    import heapq
    import json
    obj = json.loads(data)
    grid = obj["grid"]
    height, width = len(grid), len(grid[0]) if grid else 0
    start, target = tuple(obj["start"]), tuple(obj["target"])
    gates = {}
    for r, row in enumerate(grid):
        for c, char in enumerate(row):
            if char in "01":
                gates.setdefault(char, []).append((r, c))

    def valid(r, c):
        return 0 <= r < height and 0 <= c < width and grid[r][c] != "#"

    sr, sc = start
    tr, tc = target
    if not valid(sr, sc) or not valid(tr, tc) or grid[sr][sc] in "ABC":
        return json.dumps({"cost": -1, "ways": 0}, separators=(",", ":"))
    initial_keys = 1 << "abc".index(grid[sr][sc]) if grid[sr][sc] in "abc" else 0
    initial_switch = int(grid[sr][sc] == "!")
    source = (sr, sc, initial_keys, initial_switch)
    distance = {source: 0}
    ways = {source: 1}
    queue = [(0, source)]
    mod = 1000000007
    while queue:
        cost, state = heapq.heappop(queue)
        if distance[state] != cost:
            continue
        r, c, keys, switch = state
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if not valid(nr, nc):
                continue
            ch = grid[nr][nc]
            if ch in "ABC" and not keys & (1 << "ABC".index(ch)):
                continue
            if ch == "X" and not switch:
                continue
            nkeys = keys | (1 << "abc".index(ch)) if ch in "abc" else keys
            nswitch = switch ^ (ch == "!")
            enter_cost = int(ch) if ch in "234" else 1
            if ch in gates and len(gates[ch]) == 2:
                nr, nc = (gates[ch][1] if (nr, nc) == gates[ch][0]
                          else gates[ch][0])
            successor = (nr, nc, nkeys, nswitch)
            new_cost = cost + enter_cost
            if new_cost < distance.get(successor, 10**30):
                distance[successor] = new_cost
                ways[successor] = ways[state]
                heapq.heappush(queue, (new_cost, successor))
            elif new_cost == distance[successor]:
                ways[successor] = (ways[successor] + ways[state]) % mod
    goal = [state for state in distance
            if state[:2] == target and state[2] & obj["required_mask"] == obj["required_mask"]]
    if not goal:
        return json.dumps({"cost": -1, "ways": 0}, separators=(",", ":"))
    shortest = min(distance[state] for state in goal)
    count = sum(ways[state] for state in goal if distance[state] == shortest) % mod
    return json.dumps({"cost": shortest, "ways": count}, separators=(",", ":"))


def _v3_p05(data: str) -> str:
    import json
    obj = json.loads(data)
    a, b = obj["a"], obj["b"]
    insertion, deletion, substitution, swap = obj["costs"]
    n, m = len(a), len(b)
    # Unrestricted weighted Damerau-Levenshtein, including repeated crossings.
    infinity = (n + m + 1) * max(obj["costs"]) + 1
    dp = [[infinity] * (m + 2) for _ in range(n + 2)]
    dp[1][1] = 0
    for i in range(n + 1):
        dp[i + 1][1] = i * deletion
    for j in range(m + 1):
        dp[1][j + 1] = j * insertion
    last = {}
    for i, ca in enumerate(a, 1):
        matched = 0
        for j, cb in enumerate(b, 1):
            previous_i = last.get(cb, 0)
            previous_j = matched
            if ca == cb:
                matched = j
            dp[i + 1][j + 1] = min(
                dp[i][j] + (0 if ca == cb else substitution),
                dp[i + 1][j] + insertion,
                dp[i][j + 1] + deletion,
                dp[previous_i][previous_j]
                + (i - previous_i - 1) * deletion
                + swap + (j - previous_j - 1) * insertion,
            )
        last[ca] = i
    return str(dp[n + 1][m + 1])


def _v3_p06(data: str) -> str:
    import json
    obj = json.loads(data)
    text, budget = obj["text"], obj["budget"]
    n = len(text)
    inf = n + 1
    dp = [[inf] * (n + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][i] = 0
    pairs = ("()", "[]", "{}")
    for length in range(2, n + 1, 2):
        for left in range(n - length + 1):
            right = left + length
            if any(ch not in "()[]{}?" for ch in text[left:right]):
                continue
            for close in range(left + 1, right, 2):
                if dp[left + 1][close] == inf or dp[close + 1][right] == inf:
                    continue
                edit = min((text[left] not in (opening, "?"))
                           + (text[close] not in (closing, "?"))
                           for opening, closing in pairs)
                dp[left][right] = min(dp[left][right],
                                       edit + dp[left + 1][close] + dp[close + 1][right])
    valid = [(right - left, left) for left in range(n)
             for right in range(left + 2, n + 1, 2)
             if dp[left][right] <= budget]
    length = max((size for size, _ in valid), default=0)
    starts = [start for size, start in valid if size == length]
    return json.dumps({"length": length, "starts": starts}, separators=(",", ":"))


def _v3_p07(data: str) -> str:
    import heapq
    import json
    obj = json.loads(data)
    vertices = obj["vertices"]
    n = len(vertices)
    index = {v: i for i, v in enumerate(vertices)}
    pred = [0] * n
    successor = [set() for _ in vertices]
    for a, b in obj["edges"]:
        i, j = index[a], index[b]
        pred[j] |= 1 << i
        successor[i].add(j)
    indegree = [mask.bit_count() for mask in pred]
    queue = [v for i, v in enumerate(vertices) if indegree[i] == 0]
    heapq.heapify(queue)
    order = []
    layer = [0] * n
    while queue:
        v = heapq.heappop(queue)
        i = index[v]
        order.append(v)
        for j in successor[i]:
            layer[j] = max(layer[j], layer[i] + 1)
            indegree[j] -= 1
            if indegree[j] == 0:
                heapq.heappush(queue, vertices[j])
    if len(order) != n:
        return "CYCLE"
    # Count all linear extensions by subset DP, modulo a prime.
    dp = [0] * (1 << n)
    dp[0] = 1
    mod = 1000000007
    for mask in range(1 << n):
        if not dp[mask]:
            continue
        for i in range(n):
            if not (mask >> i) & 1 and pred[i] & mask == pred[i]:
                nxt = mask | (1 << i)
                dp[nxt] = (dp[nxt] + dp[mask]) % mod
    count = dp[-1]
    # Unique is derived from Kahn's branching, not modular equality.
    indegree = [p.bit_count() for p in pred]
    remaining = [i for i in range(n) if indegree[i] == 0]
    unique = True
    while remaining:
        unique &= len(remaining) == 1
        i = remaining.pop()
        for j in successor[i]:
            indegree[j] -= 1
            if indegree[j] == 0:
                remaining.append(j)
    layers = [[] for _ in range(max(layer, default=-1) + 1)]
    for v in vertices:
        layers[layer[index[v]]].append(v)
    return json.dumps({"order": order, "unique": unique, "count": count,
                       "layers": [sorted(group) for group in layers]},
                      separators=(",", ":"), ensure_ascii=False)


def _v3_p08(data: str) -> str:
    import json
    obj = json.loads(data)
    s = obj["text"]
    n = len(s)
    best = [[0] * (n + 1) for _ in range(n + 1)]
    ways = [[1] * (n + 1) for _ in range(n + 1)]
    mod = 1000000007
    for length in range(1, n + 1):
        for i in range(n - length + 1):
            j = i + length
            score, count = length, 1  # raw literal is a distinct parse tree

            def consider(cost, alternatives):
                nonlocal score, count
                if cost < score:
                    score, count = cost, alternatives
                elif cost == score:
                    count = (count + alternatives) % mod

            for middle in range(i + 1, j):
                consider(best[i][middle] + best[middle][j],
                         ways[i][middle] * ways[middle][j] % mod)
            for size in range(1, length // 2 + 1):
                if length % size == 0 and s[i:j] == s[i:i + size] * (length // size):
                    consider(len(str(length // size)) + 2 + best[i][i + size],
                             ways[i][i + size])
            best[i][j], ways[i][j] = score, count
    return json.dumps({"length": best[0][n], "ways": ways[0][n]},
                      separators=(",", ":"))


def _v3_p09(data: str) -> str:
    import json
    obj = json.loads(data)
    digits = "0123456789ABCDEF"
    answers = []
    for profile in obj["profiles"]:
        number = obj["number"]
        if not number:
            answers.append("0")
            continue
        encoded = []
        position = 0
        while number:
            base = profile[position % len(profile)]
            quotient, remainder = divmod(number, base)
            if remainder < 0:
                quotient += 1
                remainder -= base
            encoded.append(digits[remainder])
            number = quotient
            position += 1
        answers.append("".join(reversed(encoded)))
    return json.dumps(answers, separators=(",", ":"))


def _v3_p10(data: str) -> str:
    import json
    obj = json.loads(data)
    target = obj["amount"]
    # Lexicographic objective: (total fee, coin count).
    best = [None] * (target + 1)
    ways = [0] * (target + 1)
    best[0], ways[0] = (0, 0), 1
    mod = 1000000007
    for denomination, maximum, fee in obj["coins"]:
        nxt = [None] * (target + 1)
        counts = [0] * (target + 1)
        for amount, current in enumerate(best):
            if current is None:
                continue
            for used in range(min(maximum, (target - amount) // denomination) + 1):
                destination = amount + used * denomination
                score = (current[0] + used * fee, current[1] + used)
                if nxt[destination] is None or score < nxt[destination]:
                    nxt[destination], counts[destination] = score, ways[amount]
                elif score == nxt[destination]:
                    counts[destination] = (counts[destination] + ways[amount]) % mod
        best, ways = nxt, counts
    result = {"fee": best[target][0] if best[target] is not None else None,
              "coins": best[target][1] if best[target] is not None else None,
              "ways": ways[target]}
    return json.dumps(result, separators=(",", ":"))


def _v3_p11(data: str) -> str:
    import json
    obj = json.loads(data)
    matrix = [row[:] for row in obj["matrix"]]
    answers = []
    for action in obj["actions"]:
        kind = action[0]
        if kind == "cw":
            matrix = [list(row) for row in zip(*matrix[::-1])] if matrix else []
        elif kind == "ccw":
            matrix = [list(row) for row in zip(*matrix)][::-1] if matrix else []
        elif kind == "half":
            matrix = [row[::-1] for row in matrix[::-1]]
        elif kind == "h":
            matrix = [row[::-1] for row in matrix]
        elif kind == "v":
            matrix = matrix[::-1]
        elif kind == "set":
            _, r, c, value = action
            matrix[r][c] = value
        elif kind == "add":
            _, r0, c0, r1, c1, delta = action
            for row in range(r0, r1 + 1):
                for col in range(c0, c1 + 1):
                    matrix[row][col] += delta
        else:
            _, r0, c0, r1, c1 = action
            values = [matrix[row][col] for row in range(r0, r1 + 1)
                      for col in range(c0, c1 + 1)]
            answers.append(sum(values) if kind == "sum" else min(values))
    return json.dumps({"matrix": matrix, "answers": answers}, separators=(",", ":"))


def _v3_p12(data: str) -> str:
    import json
    from fractions import Fraction
    obj = json.loads(data)
    numbers = obj["numbers"][:]
    result = []
    for action in obj["operations"]:
        if action[0] == "set":
            _, i, value = action
            numbers[i] = value
        else:
            _, left, right, k = action
            order = sorted(numbers[left:right])
            n = len(order)
            median = (Fraction(order[n // 2]) if n % 2
                      else Fraction(order[n // 2 - 1] + order[n // 2], 2))
            result.append([order[0], order[-1], order[k - 1],
                           str(median), sum(order[:k])])
    return json.dumps(result, separators=(",", ":"))


def _v3_p13(data: str) -> str:
    import json
    from collections import deque
    obj = json.loads(data)
    links = obj["links"]
    pending = deque(obj["path"].split("/"))
    resolved = []
    expansions = 0
    while pending:
        part = pending.popleft()
        if part in ("", "."):
            continue
        if part == "..":
            if resolved:
                resolved.pop()
            continue
        directory = resolved[:]
        resolved.append(part)
        current = "/" + "/".join(resolved)
        if current in links:
            expansions += 1
            if expansions > 40:
                return "LOOP"
            target = links[current]
            if target.startswith("/"):
                resolved = []
            else:
                resolved = directory
            pending.extendleft(reversed(target.split("/")))
    return "/" + "/".join(resolved)


def _v3_p14(data: str) -> str:
    import json
    obj = json.loads(data)
    start, count, width = obj["start"], obj["count"], obj["width"]
    required = set(range(start, start + count))
    known, corrupted, parity = {}, set(), []
    for item in obj["fragments"]:
        seq = item["seq"]
        if seq not in required:
            continue
        payload = bytes.fromhex(item["payload"])
        if len(payload) != width or sum(payload) % 256 != item["crc"]:
            corrupted.add(seq)
        else:
            known.setdefault(seq, payload)
    for item in obj["parity"]:
        first, span = item["first"], item["span"]
        payload = bytes.fromhex(item["payload"])
        if (first < start or first + span > start + count or
                len(payload) != width or sum(payload) % 256 != item["crc"]):
            continue
        parity.append((first, span, payload))
    recovered = set()
    changed = True
    while changed:
        changed = False
        for first, span, value in parity:
            missing = [i for i in range(first, first + span) if i not in known]
            if len(missing) != 1:
                continue
            restored = bytearray(value)
            for i in range(first, first + span):
                if i != missing[0]:
                    for j, byte in enumerate(known[i]):
                        restored[j] ^= byte
            known[missing[0]] = bytes(restored)
            recovered.add(missing[0])
            changed = True
    missing = sorted(required - known.keys())
    result = {
        "message": None if missing else "".join(known[i].hex().upper()
                                                for i in range(start, start + count)),
        "missing": missing,
        "corrupt": sorted(corrupted),
        "recovered": sorted(recovered),
    }
    return json.dumps(result, separators=(",", ":"))


def _v3_p15(data: str) -> str:
    import bisect
    import json
    obj = json.loads(data)
    jobs = sorted(obj["jobs"], key=lambda job: (job["end"], job["start"]))
    groups = sorted(set(job["group"] for job in jobs) | set(obj["required"])
                    | {name for pair in obj["incompatible"] for name in pair})
    index = {group: i for i, group in enumerate(groups)}
    size = 1 << len(groups)
    forbidden = [0] * len(groups)
    for a, b in obj["incompatible"]:
        forbidden[index[a]] |= 1 << index[b]
        forbidden[index[b]] |= 1 << index[a]
    mandatory = sum(1 << index[x] for x in set(obj["required"]))
    ends = [job["end"] for job in jobs]
    best = [[None] * size for _ in range(len(jobs) + 1)]
    ways = [[0] * size for _ in range(len(jobs) + 1)]
    best[0][0], ways[0][0] = 0, 1
    mod = 1000000007
    for i, job in enumerate(jobs):
        best[i + 1] = best[i][:]
        ways[i + 1] = ways[i][:]
        previous = bisect.bisect_right(ends, job["start"] - obj["cooldown"], 0, i)
        bit = 1 << index[job["group"]]
        for mask, score in enumerate(best[previous]):
            if score is None or mask & bit or mask & forbidden[index[job["group"]]]:
                continue
            chosen = mask | bit
            candidate = score + job["value"]
            if best[i + 1][chosen] is None or candidate > best[i + 1][chosen]:
                best[i + 1][chosen] = candidate
                ways[i + 1][chosen] = ways[previous][mask]
            elif candidate == best[i + 1][chosen]:
                ways[i + 1][chosen] = (ways[i + 1][chosen] + ways[previous][mask]) % mod
    eligible = [mask for mask in range(size)
                if mask.bit_count() == obj["exact_count"]
                and mask & mandatory == mandatory and best[-1][mask] is not None]
    optimum = max((best[-1][mask] for mask in eligible), default=None)
    answer = {"max": optimum,
              "ways": sum(ways[-1][mask] for mask in eligible
                          if best[-1][mask] == optimum) % mod}
    return json.dumps(answer, separators=(",", ":"))


def _v3_p16(data: str) -> str:
    import json
    obj = json.loads(data)
    raw = bytearray.fromhex(obj["hex"])

    def step(crc, byte):
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ (0x1021 if crc & 0x8000 else 0)) & 65535
        return crc

    original = obj["init"]
    for byte in raw:
        original = step(original, byte)
    target = obj["target"]
    syndrome = original ^ target
    impacts = [0] * (len(raw) * 8)
    effects = [step(0, 1 << (7 - bit)) for bit in range(8)]
    for byte in range(len(raw) - 1, -1, -1):
        if byte < len(raw) - 1:
            effects = [step(effect, 0) for effect in effects]
        for bit in range(8):
            impacts[byte * 8 + bit] = effects[bit]
    selected = [] if syndrome == 0 else None
    if selected is None:
        for i, effect in enumerate(impacts):
            if effect == syndrome:
                selected = [i]
                break
    if selected is None:
        suffix = {}
        for i in range(len(impacts) - 1, -1, -1):
            j = suffix.get(syndrome ^ impacts[i])
            if j is not None:
                selected = [i, j]
            suffix[impacts[i]] = i
    if selected is None:
        return json.dumps({"bits": None, "hex": None}, separators=(",", ":"))
    for i in selected:
        raw[i // 8] ^= 1 << (7 - i % 8)
    return json.dumps({"bits": selected, "hex": raw.hex().upper()},
                      separators=(",", ":"))


def _v3_p17(data: str) -> str:
    import json
    obj = json.loads(data)
    parent, weights = obj["parent"], obj["weights"]
    n = len(parent)
    depth = [0] * n
    distance = [0] * n
    size = max(1, n.bit_length())
    up = [[0] * n for _ in range(size)]
    for i in range(1, n):
        depth[i] = depth[parent[i]] + 1
        distance[i] = distance[parent[i]] + weights[i]
        up[0][i] = parent[i]
    for bit in range(1, size):
        for i in range(n):
            up[bit][i] = up[bit - 1][up[bit - 1][i]]

    def ascend(node, count):
        for bit in range(size):
            if count & (1 << bit):
                node = up[bit][node]
        return node

    def lca(u, v):
        if depth[u] < depth[v]:
            u, v = v, u
        u = ascend(u, depth[u] - depth[v])
        if u == v:
            return u
        for bit in range(size - 1, -1, -1):
            if up[bit][u] != up[bit][v]:
                u, v = up[bit][u], up[bit][v]
        return up[0][u]

    answers = []
    for root, u, v, k in obj["queries"]:
        common = lca(u, v)
        rerooted = max((common, lca(u, root), lca(v, root)),
                       key=lambda node: depth[node])
        first = depth[u] - depth[common]
        total_edges = first + depth[v] - depth[common]
        kth = -1 if k < 0 or k > total_edges else (
            ascend(u, k) if k <= first else ascend(v, total_edges - k))
        answers.append([rerooted, distance[u] + distance[v] - 2 * distance[common],
                        kth])
    return json.dumps(answers, separators=(",", ":"))


def _v3_p18(data: str) -> str:
    import json
    obj = json.loads(data)
    text = obj["text"]
    n = len(text)
    fees = obj["fees"]
    palindrome = [[False] * n for _ in range(n)]
    for end in range(n):
        for start in range(end, -1, -1):
            palindrome[start][end] = (text[start] == text[end] and
                                      (end - start < 2 or palindrome[start + 1][end - 1]))
    # best[end][parts] = (cost, lexicographically earliest cut tuple).
    best = [[None] * (n + 1) for _ in range(n + 1)]
    ways = [[0] * (n + 1) for _ in range(n + 1)]
    best[0][0], ways[0][0] = (0, ()), 1
    mod = 1000000007
    for end in range(1, n + 1):
        for left in range(end):
            if not palindrome[left][end - 1]:
                continue
            for parts in range(1, left + 2):
                previous = best[left][parts - 1]
                if previous is None:
                    continue
                value = (previous[0] + fees[end - left - 1],
                         previous[1] + ((left,) if left else ()))
                current = best[end][parts]
                if current is None or value[0] < current[0]:
                    best[end][parts], ways[end][parts] = value, ways[left][parts - 1]
                elif value[0] == current[0]:
                    ways[end][parts] = (ways[end][parts] + ways[left][parts - 1]) % mod
                    if value[1] < current[1]:
                        best[end][parts] = value
    feasible = [parts for parts in range(obj["min_parts"], min(n, obj["max_parts"]) + 1)
                if best[n][parts] is not None]
    if not feasible:
        return json.dumps({"cost": None, "pieces": None, "ways": 0, "cuts": []},
                          separators=(",", ":"))
    selected = min(feasible, key=lambda parts: (best[n][parts][0], parts))
    cost, cuts = best[n][selected]
    return json.dumps({"cost": cost, "pieces": selected, "ways": ways[n][selected],
                       "cuts": list(cuts)}, separators=(",", ":"))


def _v3_p19(data: str) -> str:
    import json
    obj = json.loads(data)
    line, variables = obj["line"], obj["vars"]

    def valid_name(value):
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_"
        return bool(value) and value[0] in alphabet and all(
            char in alphabet + "0123456789" for char in value[1:])

    def parameter(s, i, depth):
        if depth > 16 or s[i:i + 2] != "$" + "{":
            raise ValueError("variable recursion")
        j = i + 2
        while j < len(s) and s[j] not in ":}":
            j += 1
        name = s[i + 2:j]
        if not valid_name(name) or j == len(s):
            raise ValueError("invalid variable")
        value = variables.get(name, "")
        if s[j] == "}":
            return value, j + 1
        if s[j:j + 2] not in (":-", ":+"):
            raise ValueError("invalid modifier")
        mode = s[j + 1]
        j += 2
        fragment = []
        while j < len(s) and s[j] != "}":
            if s[j:j + 2] == "$" + "{":
                nested, j = parameter(s, j, depth + 1)
                fragment.append(nested)
            elif s[j] == "\\":
                j += 1
                if j == len(s):
                    raise ValueError("invalid escape")
                fragment.append(s[j])
                j += 1
            else:
                fragment.append(s[j])
                j += 1
        if j == len(s):
            raise ValueError("missing brace")
        alternate = "".join(fragment)
        return (value if value else alternate) if mode == "-" else (
            alternate if value else ""), j + 1

    try:
        tokens, current = [], []
        state = "plain"
        active = False
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "'" and state != "double":
                state = "plain" if state == "single" else "single"
                active = True
                i += 1
            elif ch == '"' and state != "single":
                state = "plain" if state == "double" else "double"
                active = True
                i += 1
            elif ch == "\\" and state != "single":
                i += 1
                if i == len(line):
                    raise ValueError("trailing escape")
                current.append(line[i])
                active = True
                i += 1
            elif line[i:i + 2] == "$" + "{" and state != "single":
                expanded, i = parameter(line, i, 0)
                current.append(expanded)
                active = True
            elif ch in " \t" and state == "plain":
                if active:
                    tokens.append("".join(current))
                    current, active = [], False
                i += 1
            else:
                current.append(ch)
                active = True
                i += 1
        if state != "plain":
            raise ValueError("unclosed quote")
        if active:
            tokens.append("".join(current))
        return json.dumps(tokens, ensure_ascii=False, separators=(",", ":"))
    except (ValueError, RecursionError):
        return "ERROR"


def _v3_p20(data: str) -> str:
    import json
    import math
    import re
    from fractions import Fraction
    obj = json.loads(data)
    source = obj["expression"]
    try:
        tokens = re.findall(r"[A-Za-z_][A-Za-z_0-9]*|[0-9]+|[()+*/%^!,-]", source)
        if "".join(tokens) != re.sub(r"\s+", "", source):
            raise ValueError("invalid token")
        position = 0

        def take(symbol=None):
            nonlocal position
            if position == len(tokens) or (symbol is not None and tokens[position] != symbol):
                raise ValueError("unexpected token")
            token = tokens[position]
            position += 1
            return token

        def atom():
            nonlocal position
            token = take()
            if token == "(":
                value = expression()
                take(")")
                return value
            if token.isdecimal():
                return Fraction(int(token))
            if not (token[0].isalpha() or token[0] == "_"):
                raise ValueError("expected atom")
            if position < len(tokens) and tokens[position] == "(":
                take("(")
                args = []
                if position < len(tokens) and tokens[position] != ")":
                    args.append(expression())
                    while position < len(tokens) and tokens[position] == ",":
                        take(",")
                        args.append(expression())
                take(")")
                if token in ("abs", "ceil", "floor") and len(args) == 1:
                    return Fraction({"abs": abs, "ceil": math.ceil,
                                     "floor": math.floor}[token](args[0]))
                if token in ("min", "max") and len(args) == 2:
                    return min(args) if token == "min" else max(args)
                if token in ("gcd", "lcm") and len(args) == 2 and all(
                        x.denominator == 1 for x in args):
                    a, b = (int(x) for x in args)
                    return Fraction(math.gcd(a, b) if token == "gcd" else math.lcm(a, b))
                raise ValueError("invalid function")
            numerator, denominator = obj["vars"][token]
            return Fraction(numerator, denominator)

        def power():
            nonlocal position
            base = atom()
            while position < len(tokens) and tokens[position] == "!":
                take("!")
                if base.denominator != 1 or not 0 <= base.numerator <= 12:
                    raise ValueError("factorial out of bounds")
                base = Fraction(math.factorial(base.numerator))
            if position < len(tokens) and tokens[position] == "^":
                take("^")
                exponent = unary()
                if exponent.denominator != 1 or abs(exponent.numerator) > 12:
                    raise ValueError("invalid exponent")
                base = base ** exponent.numerator
            return base

        def unary():
            if position < len(tokens) and tokens[position] in ("+", "-"):
                return (-1 if take() == "-" else 1) * unary()
            return power()

        def product():
            nonlocal position
            value = unary()
            while position < len(tokens) and tokens[position] in ("*", "/", "%"):
                op = take()
                rhs = unary()
                if op == "*":
                    value *= rhs
                elif op == "/":
                    value /= rhs
                else:
                    if value.denominator != 1 or rhs.denominator != 1:
                        raise ValueError("modulo requires integers")
                    value = Fraction(int(value) % int(rhs))
            return value

        def expression():
            nonlocal position
            value = product()
            while position < len(tokens) and tokens[position] in ("+", "-"):
                op = take()
                rhs = product()
                value = value + rhs if op == "+" else value - rhs
            return value

        result = expression()
        if position != len(tokens):
            raise ValueError("trailing input")
        return str(result)
    except ZeroDivisionError:
        return "DIV0"
    except (ValueError, KeyError, OverflowError, RecursionError, IndexError):
        return "ERROR"


_V3_SPECS = {
    "P01": ("Weighted mutable checksum",
        "Input {numbers:[int],operations:[['set',i,x]|['swap',i,j]|['query',l,r],...]}. "
        "0-based valid indices, inclusive nonempty query ranges. Execute in order; "
        "swap simultaneously exchanges entries. Each query yields TWO residues mod 97: "
        "sum over i=l..r of (-1)^(i-l)*abs(a[i]), and sum of "
        "(-1)^(i-l)*(i-l+1)*abs(a[i]). Return compact JSON array of [residue,residue]."),
    "P02": ("Dynamic interval union and order statistics",
        "Input {segments:[[a,b],...],events:[['add'|'remove',a,b],...],ranks:[int]}. "
        "ranks has len(events)+1 items. Pairs are normalized inclusive intervals "
        "with arbitrary integer coordinates. Maintain a multiset of intervals; remove "
        "deletes one guaranteed present copy. Initially and after each event, return "
        "[number_of_covered_integers,zero_based_kth_smallest_covered_integer_or_null] "
        "using the corresponding rank (rank outside [0,count) yields null). "
        "Return compact JSON array; never enumerate the coordinate span."),
    "P03": ("Mutable range frequency podium with witnesses",
        "Input {tokens:[strings],operations:[['set',index,string]|['top',l,r,k],...]}. "
        "All set indices valid; top uses half-open 0<=l<=r<=n. After each set, "
        "recompute subsequent top results. Each top returns up to max(0,k) DISTINCT "
        "tokens ranked by decreasing slice frequency, then first local 0-based "
        "position in that slice. Each returned record is [token,count,first_local_index]. "
        "Unicode exact, case-sensitive; compact JSON array of top-result arrays."),
    "P04": ("Weighted shortest routes with switches, gates and multiplicity",
        "Input {grid:[equal-length strings],start:[r,c],target:[r,c],required_mask:int 0..7}. "
        "Moves orthogonally, # is impassable. Entry into . a b c A B C ! X 0 1 "
        "costs 1; digits 2,3,4 cost their numeric value. Collect lowercase keys "
        "permanently; uppercase doors need their matching key. Each ! entry toggles "
        "a persistent boolean switch; X requires switch on at entry. Exactly TWO "
        "cells of each used portal symbol 0 or 1 form an instant paired relocation "
        "on entry, with no extra cost; no portal chaining. Start costs zero, "
        "collect a starting key; start on a locked uppercase door is invalid. "
        "Target requires all key bits in required_mask (a=1,b=2,c=4). A distinct "
        "shortest route is a different sequence of entered adjacent cells; count "
        "minimum-cost routes modulo 1000000007. Return compact JSON "
        "{'cost':minimum_cost_or_-1,'ways':count}, unreachable has ways=0."),
    "P05": ("Unrestricted weighted Damerau-Levenshtein",
        "Input {a:string,b:string,costs:[insert,delete,substitute,transpose]}. "
        "All costs are positive integers satisfying 2*transpose >= insert+delete. "
        "Compute minimum total edit cost "
        "over Unicode code points. Insert/delete one, substitute one, or swap "
        "two ADJACENT different characters for their respective costs. "
        "Unrestricted edits: character positions may be affected by multiple "
        "transpositions, unlike restricted optimal string alignment distance. "
        "Return decimal integer string."),
    "P06": ("Error-tolerant longest balanced substrings",
        "Input {text:string,budget:nonnegative int}. Contiguous even-length "
        "substring is accepted if one can replace at most budget bracket "
        "characters to produce a fully balanced mixed-bracket string. "
        "Replacing an existing bracket with ANY of ()[]{} costs 1; '?' is "
        "an arbitrary bracket for ZERO cost; any other character is an "
        "unmodifiable separator. Return compact JSON "
        "{'length':largest_accepted_length,'starts':[all 0-based start offsets "
        "of maximum length, sorted]}; no accepted nonempty substring -> 0,[]."),
    "P07": ("DAG linear extensions and critical layers",
        "Input {vertices:[distinct strings],edges:[[before,after],...]}, "
        "at most 15 vertices. Edges may repeat; self-loops count as cycles. "
        "If cyclic return literal CYCLE. Otherwise return compact JSON "
        "{'order':lexicographically smallest topological order, "
        "'unique':whether exactly one topological order exists, "
        "'count':total topological orders modulo 1000000007, "
        "'layers':groups of vertices by longest predecessor-chain length "
        "(sources layer 0), each group sorted lexicographically}. "
        "An empty DAG has exactly one ordering and no layers."),
    "P08": ("Count optimal repetition-expression parse trees",
        "Input {text:string}. A representation is a parse tree consisting of "
        "a nonempty RAW literal (cost its number of Unicode code points), "
        "a binary CONCAT of two nonempty representations (sum costs), or "
        "REPEAT(k,representation) where integer k>=2 is written as "
        "decimal digits followed by '(' + inner encoding + ')' "
        "(cost len(str(k))+2+inner_cost). REPEAT expands the inner text k "
        "times. Count distinct minimum-cost parse trees: split positions, "
        "repeat counts and tree structures distinguish trees, and RAW is "
        "one distinct choice per interval. Empty text has cost 0 and 1 tree. "
        "Return compact JSON {'length':minimum_cost,'ways':count mod 1000000007}."),
    "P09": ("Periodic mixed negative-radix encoding",
        "Input {number:signed integer,profiles:[[negative_base,...],...]}. "
        "Each profile is nonempty, each base in [-16,-2]. Convert number "
        "by repeated Euclidean steps from LEAST significant digit upward: "
        "at position i use base profile[i modulo len(profile)], require "
        "remainder in [0,abs(base)-1] and quotient as integer. Terminate "
        "when quotient is zero. Emit digits 0..9,A..F, most significant "
        "first, no leading zeroes; zero is '0'. Return compact JSON array "
        "of encodings in profiles order, without float arithmetic."),
    "P10": ("Bounded coin optimization with negative fees",
        "Input {coins:[[positive_denom,nonnegative_limit,signed_fee],...], "
        "amount:nonnegative int}. Coin TYPES are distinct by list position "
        "(their denominations may coincide). Choose a bounded count vector "
        "summing denominations to amount. Minimize lexicographically "
        "(total_fee,number_of_coins), allowing negative fees. Count distinct "
        "optimal count vectors modulo 1000000007. Return compact JSON "
        "{'fee':minimum_fee_or_null,'coins':minimum_number_or_null,'ways':count}; "
        "impossible means null,null,0; amount=0 may still admit different "
        "zero-total denominations only if any are positive (none do)."),
    "P11": ("Interleaved mutable matrix orientations and range queries",
        "Input {matrix:[rectangular rows of integers],actions:[...]}. "
        "Actions in order: ['cw'],['ccw'],['half'],['h'],['v'] "
        "(clockwise/anticlockwise quarter turn, half turn, horizontal/vertical "
        "reflection); ['set',r,c,x] edits a cell; "
        "['add',r0,c0,r1,c1,delta] adds to every cell in an inclusive rectangle; "
        "['sum',r0,c0,r1,c1] or ['min',r0,c0,r1,c1] queries inclusive rectangle. "
        "Coordinates refer to the CURRENT oriented matrix and are always valid. "
        "Return compact JSON {'matrix':final_matrix,'answers':[query_results_in_order]}. "
        "For no elements queries/edits are absent."),
    "P12": ("Mutable range statistics with exact medians",
        "Input {numbers:[integers],operations:[['set',i,x]|['query',l,r,k],...]}. "
        "Query uses half-open nonempty [l,r), 1<=k<=r-l. Each query returns "
        "[minimum,maximum,kth_smallest,exact_median_string,sum_of_k_smallest]. "
        "For even windows median is exact reduced rational of two middle "
        "entries; odd uses integer, denominator positive. Apply sets in order. "
        "Return compact JSON array of answers."),
    "P13": ("Relative and absolute symbolic link expansion",
        "Input {path:string,links:{canonical_absolute_link_path:target_string}}. "
        "Paths are rooted; ignore redundant slash and '.'; '..' removes one "
        "resolved segment without escaping root. After appending any ordinary "
        "segment, immediately follow matching symlink. Absolute target resets "
        "root; RELATIVE target resolves from the directory CONTAINING the "
        "symlink. Targets may themselves contain '/' '.' '..' or other links; "
        "then process remaining original segments. Return canonical resolved "
        "path, or LOOP if more than 40 symlink expansions occur."),
    "P14": ("Packet recovery via overlapping XOR parity windows",
        "Input {start:int,count:int>=0,width:int>0,fragments:[{'seq':int,"
        "'payload':hex,'crc':int},...],parity:[{'first':int,'span':int,"
        "'payload':hex,'crc':int},...]}. Payloads encode width bytes, "
        "case-insensitive hex; CRC=sum(decoded bytes) modulo 256. Ignore "
        "out-of-range data and parity windows; ignore parity with invalid "
        "length/CRC, and mark in-range data with invalid length/CRC corrupt. "
        "For each required data seq choose FIRST valid fragment. Mark a seq "
        "corrupt if ANY in-range data fragment for it is invalid. Each valid "
        "parity window XORs the ORIGINAL width-byte payloads of its span. "
        "Repeatedly recover exactly one unknown member from a parity window "
        "when all others are known. Process windows in input order until stable; "
        "recovered data never overrides existing data. Return compact JSON "
        "{'message':uppercase_concat_of_hex_payloads_or_null, "
        "'missing':[unrecovered_required_seqs_sorted],"
        "'corrupt':[seqs_with_invalid_data_sorted],"
        "'recovered':[parity_restored_seqs_sorted]}."),
    "P15": ("Conflicting groups, cooldowns and exact cardinality",
        "Input {jobs:[{'start':int,'end':int,'value':int,'group':string},...],"
        "cooldown:int>=0,incompatible:[[group,group],...],required:[group,...],"
        "exact_count:int>=0}. Jobs occupy [start,end) with start<end. "
        "Choose EXACTLY exact_count jobs, group at most once. In chronological "
        "order next.start>=previous.end+cooldown. Incompatible groups cannot "
        "both be selected; every required group must appear. Maximize total "
        "signed value and count distinct optimal job-index subsets modulo "
        "1000000007. At most 8 groups; return compact JSON "
        "{'max':optimal_value_or_null,'ways':count}; infeasible null,0."),
    "P16": ("CRC16 syndrome-guided minimum bit repair",
        "Input {hex:hexadecimal_bytes,init:0..65535,target:0..65535}. "
        "CRC16-CCITT-FALSE: XOR byte into high register byte, iterate 8 "
        "MSB-first polynomial 0x1021 steps and mask 16 bits, no final XOR. "
        "Flip at most TWO bits of the INPUT bytes so computed CRC equals "
        "target. Minimize number of flips, then lexicographically smallest "
        "sorted list of bit offsets (byte 0 most-significant bit has offset 0). "
        "Return compact JSON {'bits':[offsets],'hex':UPPERCASE_corrected_hex} "
        "or {'bits':null,'hex':null} if impossible. Zero flips are preferred."),
    "P17": ("Weighted tree paths under query-specific roots",
        "Input {parent:[-1,p1,...],weights:[0,w1,...],queries:[[root,u,v,k],...]}. "
        "Tree is fixed: parent[i]<i for i>0. weights[i] is signed cost "
        "of edge i--parent[i]. In each query, compute LCA(u,v) under TEMPORARY "
        "root, signed sum of edge weights along u..v, and kth node on "
        "the path u..v (0-based, including endpoints), or -1 when k exceeds "
        "path length. Output compact JSON [[rerooted_lca,path_weight,kth_node],...]."),
    "P18": ("Minimum-fee palindrome partition with cardinality",
        "Input {text:string,fees:[int],min_parts:int,max_parts:int}. "
        "fees[len-1] is signed fee for one length-len palindrome. "
        "Partition entire Unicode-codepoint text into between min_parts "
        "and max_parts nonempty palindromic pieces. Minimize total fee, "
        "then minimize number of pieces; count distinct optimal cut placements "
        "modulo 1000000007 and return lexicographically smallest list of "
        "cut positions (between characters, excluding 0 and n). "
        "Empty text has one partition with zero parts. Return compact JSON "
        "{'cost':fee_or_null,'pieces':count_or_null,'ways':count,'cuts':positions}. "
        "Impossible -> null,null,0,[]."),
    "P19": ("Nested shell parameter-expansion lexer",
        "Input {line:string,vars:{ASCII_NAME:string,...}}. Space and tab "
        "split tokens only outside quotes. Single quotes preserve contents "
        "literally; double quotes and unquoted text allow backslash to "
        "escape next character and parameter expansions. Dollar brace "
        "NAME close-brace substitutes its variable or empty string. "
        "Parameter modifier syntax is dollar-sign + '{NAME:-word}' or "
        "dollar-sign + '{NAME:+word}'; the former substitutes its word "
        "when variable missing/empty, the latter substitutes its word "
        "only when variable nonempty. Words "
        "may nest parameter expansions up to depth 16 and use backslash "
        "escaping; their result never re-splits into tokens. NAME must match "
        "ASCII [A-Za-z_][A-Za-z_0-9]*. Evaluate words even in unchosen "
        "branches for syntax validity. Keep empty quoted/expanded tokens; "
        "return compact JSON token list, or ERROR for malformed syntax."),
    "P20": ("Rational expression language with functions and factorial",
        "Input {expression:string,vars:{ASCII_NAME:[numerator,nonzero_denominator]}}. "
        "Parse whitespace, nonnegative base-10 integer literals, variable "
        "names, parentheses, unary +/-, binary +,-,*,/,integer-only %, "
        "right-associative ^, postfix !, and function calls abs(x), "
        "floor(x),ceil(x),min(x,y),max(x,y),gcd(x,y),lcm(x,y). "
        "Use exact reduced rational arithmetic; % uses Python integer "
        "remainder (sign of divisor). Factorial requires integer "
        "0..12; exponent must be an integer of magnitude <=12; gcd/lcm/% "
        "require integer arguments. Priority highest postfix !, then ^, "
        "unary signs, *,/,% then +,-; 2^3^2=512 and -2^2=-4. "
        "Division or negative power of zero gives DIV0; invalid syntax, "
        "arity, variable, or domain gives ERROR. Return integer or reduced "
        "n/d with positive d."),
}


def _v3_random_input(task_id: str, rng: random.Random, slot: int) -> dict:
    """Generate reproducible, bounded v3 instances; negative slots are public."""
    public = slot < 0

    def integers(count, lo=-1000, hi=1000):
        return [rng.randint(lo, hi) for _ in range(count)]

    def word(length, alphabet="abc🙂é"):
        return "".join(rng.choice(alphabet) for _ in range(length))

    if task_id == "P01":
        length = rng.randint(5, 10) if public else rng.randint(300, 1800)
        numbers = integers(length, -10**12, 10**12)
        operations = []
        for index in range(12 if public else rng.randint(75, 220)):
            kind = ("set", "swap", "query")[index % 3] if index < 6 else rng.choice(
                ("set", "swap", "query", "query"))
            if kind == "set":
                operations.append(["set", rng.randrange(length), rng.randint(-10**13, 10**13)])
            else:
                a, b = sorted(rng.sample(range(length), 2))
                operations.append([kind, a, b])
        return {"numbers": numbers, "operations": operations}

    if task_id == "P02":
        width = rng.randint(3, 7) if public else rng.randint(12, 60)
        segments = [[rng.randint(-10**9, 10**9), rng.randint(-10**9, 10**9)]
                    for _ in range(width)]
        active = [(min(a, b), max(a, b)) for a, b in segments]
        events = []
        for _ in range(5 if public else rng.randint(30, 110)):
            if active and rng.random() < .48:
                i = rng.randrange(len(active))
                a, b = active.pop(i)
                if rng.random() < .5:
                    a, b = b, a
                events.append(["remove", a, b])
            else:
                a, b = rng.randint(-10**9, 10**9), rng.randint(-10**9, 10**9)
                active.append((min(a, b), max(a, b)))
                events.append(["add", a, b])
        ranks = []
        for i in range(len(events) + 1):
            choice = i % 7
            ranks.append((-1 if choice == 0 else 10**20 if choice == 1
                          else rng.randint(0, 3 * 10**9) if choice < 5
                          else rng.randint(0, 20)))
        return {"segments": segments, "events": events, "ranks": ranks}

    if task_id == "P03":
        alphabet = ["A", "a", "", "🙂", "é", "e", "ß", "ab", "ba", "0", "x", "y"]
        n = rng.randint(8, 18) if public else rng.randint(200, 1000)
        tokens = [rng.choice(alphabet) for _ in range(n)]
        operations = []
        for index in range(12 if public else rng.randint(45, 140)):
            if index % 4 == 0 or rng.random() < .30:
                operations.append(["set", rng.randrange(n), rng.choice(alphabet)])
            else:
                left, right = sorted((rng.randrange(n + 1), rng.randrange(n + 1)))
                operations.append(["top", left, right, rng.randint(-2, 15)])
        return {"tokens": tokens, "operations": operations}

    if task_id == "P04":
        height, width = (5, 10) if public else (rng.randint(8, 15), rng.randint(10, 16))
        grid = [[rng.choice((".",".",".",".","#","2","3","4"))
                 for _ in range(width)] for _ in range(height)]
        for col in range(width):
            grid[0][col] = "."
        for row in range(height):
            grid[row][-1] = "."
        for col, char in ((1,"a"),(3,"A"),(4,"b"),(5,"B"),(6,"c"),(7,"C")):
            grid[0][col] = char
        grid[1][-1] = "!"
        grid[2][-1] = "X"
        # A pair of zero-cost-relocation portals, but entry itself costs 1.
        grid[height // 2][0] = "0"
        grid[height // 2][width - 2] = "0"
        if slot >= 0 and slot % 11 == 0:
            grid[0][0] = "#"
        if slot >= 0 and slot % 13 == 0:
            grid[height - 1][-1] = "#"
        required_mask = (0 if public and slot == -1 else rng.randrange(8))
        return {"grid": ["".join(row) for row in grid], "start": [0, 0],
                "target": [height-1, width-1], "required_mask": required_mask}

    if task_id == "P05":
        n = rng.randint(4, 8) if public else rng.randint(45, 125)
        original = list(word(n, "abcde🙂é"))
        changed = original[:]
        for _ in range(rng.randint(2, 4) if public else rng.randint(12, 30)):
            op = rng.randrange(4)
            if op == 0 and len(changed) > 1:
                i = rng.randrange(len(changed) - 1)
                changed[i], changed[i+1] = changed[i+1], changed[i]
            elif op == 1:
                changed.insert(rng.randrange(len(changed) + 1), rng.choice("abc🙂"))
            elif op == 2 and changed:
                changed.pop(rng.randrange(len(changed)))
            elif changed:
                changed[rng.randrange(len(changed))] = rng.choice("abc🙂é")
        ins, delete, substitute = (rng.randint(1, 6) for _ in range(3))
        transpose = rng.randint((ins + delete + 1) // 2, 9)
        return {"a": "".join(original), "b": "".join(changed),
                "costs": [ins, delete, substitute, transpose]}

    if task_id == "P06":
        chunks = ("([?])", "??", "[?]", "{[]}", "([)]", "x", "{}",
                  "((?", ")]", "????", "[]()", "([{}])")
        text = "".join(rng.choice(chunks)
                       for _ in range(4 if public else rng.randint(9, 17)))
        return {"text": text[:25 if public else 76],
                "budget": rng.randint(0, 2) if public else rng.randint(0, 9)}

    if task_id == "P07":
        count = rng.randint(4, 6) if public else rng.randint(8, 14)
        order = [f"v{i:02d}" for i in range(count)]
        rng.shuffle(order)
        edges = [[a, b] for i, a in enumerate(order) for b in order[i+1:]
                 if rng.random() < (.4 if public else .26)]
        if slot % 5 == 0 and edges:
            edges.append(edges[0][:])
        if slot % 7 == 3:
            edges.append([order[-1], order[0]])
            edges.append([order[0], order[-1]])
        if slot % 11 == 4:
            edges.append([order[0], order[0]])
        return {"vertices": sorted(order), "edges": edges}

    if task_id == "P08":
        if slot % 3 == 0:
            pattern = word(rng.randint(1, 4), "ab🙂")
            raw = pattern * rng.randint(4, 12)
        elif slot % 3 == 1:
            block = word(rng.randint(2, 8), "abc")
            raw = (block + block) * rng.randint(1, 4)
        else:
            raw = word(rng.randint(5, 13) if public else rng.randint(23, 35),
                       "abc🙂")
        return {"text": raw[:19 if public else 36]}

    if task_id == "P09":
        count = rng.randint(2, 3) if public else rng.randint(3, 7)
        profiles = [[-rng.randint(2, 16)
                     for _ in range(rng.randint(1, 4 if public else 7))]
                    for _ in range(count)]
        magnitude = rng.randint(0, 10000) if public else rng.randint(10**22, 10**75)
        if slot % 9 == 0:
            magnitude = 0
        return {"number": magnitude * rng.choice((-1, 1)), "profiles": profiles}

    if task_id == "P10":
        count = rng.randint(3, 5) if public else rng.randint(6, 12)
        coins = []
        for i in range(count):
            denomination = (1 if i == 0 else rng.randint(1, 40))
            coins.append([denomination, rng.randint(1, 15), rng.randint(-9, 19)])
        return {"coins": coins, "amount": rng.randint(0, 23 if public else 230)}

    if task_id == "P11":
        height = rng.randint(2, 4) if public else rng.randint(7, 24)
        width = rng.randint(2, 5) if public else rng.randint(7, 21)
        matrix = [integers(width, -100, 100) for _ in range(height)]
        actions = []
        for i in range(14 if public else rng.randint(30, 110)):
            kind = ("cw", "set", "add", "sum", "h", "min")[i % 6] if i < 9 else rng.choice(
                ("cw", "ccw", "half", "h", "v", "set", "add", "sum", "min"))
            if kind in ("cw", "ccw", "half", "h", "v"):
                actions.append([kind])
                if kind in ("cw", "ccw"):
                    height, width = width, height
            elif kind == "set":
                actions.append(["set", rng.randrange(height), rng.randrange(width),
                                rng.randint(-1000, 1000)])
            else:
                r0, r1 = sorted((rng.randrange(height), rng.randrange(height)))
                c0, c1 = sorted((rng.randrange(width), rng.randrange(width)))
                action = [kind, r0, c0, r1, c1]
                if kind == "add":
                    action.append(rng.randint(-100, 100))
                actions.append(action)
        return {"matrix": matrix, "actions": actions}

    if task_id == "P12":
        n = rng.randint(7, 19) if public else rng.randint(250, 1400)
        numbers = integers(n, -10**8, 10**8)
        operations = []
        for i in range(12 if public else rng.randint(75, 240)):
            if i % 4 == 0 or rng.random() < .37:
                operations.append(["set", rng.randrange(n), rng.randint(-10**12, 10**12)])
            else:
                left = rng.randrange(n)
                right = rng.randint(left + 1, n)
                k = rng.choice((1, right-left, rng.randint(1, right-left)))
                operations.append(["query", left, right, k])
        return {"numbers": numbers, "operations": operations}

    if task_id == "P13":
        tag = f"d{rng.randint(10000, 99999)}"
        links = {
            "/a": "root/sub",
            "/root/sub": "../target",
            "/root/target": "/final",
            "/final/x": "../end",
            "/b": "/a",
            "/x": "/y",
            "/y": "/x" if slot % 4 == 0 else "/done",
            "/done/t": "../z",
            f"/{tag}": "/root/target",
        }
        path = rng.choice(("/a/x/../file", "/b/../../safe", "/x/test",
                           "/final/x/file", "/done/t", f"/{tag}/deep",
                           "///a/./p/../q", "/y/../tail"))
        if slot % 5 == 0:
            links["/root/target"] = "/a"
        if slot % 3 == 0:
            links["/final"] = "/final/x"
        return {"path": path, "links": links}

    if task_id == "P14":
        start = rng.randint(-20, 20)
        count = rng.randint(4, 7) if public else rng.randint(8, 21)
        width = rng.randint(2, 3) if public else rng.randint(2, 9)
        original = {i: bytes(integers(width, 0, 255))
                    for i in range(start, start + count)}
        fragments = []
        for seq, raw in original.items():
            if rng.random() < .75:
                fragments.append({"seq": seq, "payload": raw.hex(),
                                  "crc": sum(raw) % 256})
            if rng.random() < .40:
                fragments.append({"seq": seq, "payload": raw.hex().upper(),
                                  "crc": (sum(raw) + 1) % 256})
            if rng.random() < .16:
                fragments.append({"seq": seq, "payload": raw.hex(),
                                  "crc": sum(raw) % 256})
        fragments.append({"seq": start - 1, "payload": original[start].hex(),
                          "crc": 0})
        rng.shuffle(fragments)
        parity = []
        for _ in range(rng.randint(4, 7) if public else rng.randint(9, 24)):
            first = rng.randint(start, start + count - 2)
            span = rng.randint(2, min(6, start + count - first))
            result = bytearray(width)
            for seq in range(first, first + span):
                for j, byte in enumerate(original[seq]):
                    result[j] ^= byte
            checksum = sum(result) % 256
            if rng.random() < .15:
                checksum = (checksum + 1) % 256
            parity.append({"first": first, "span": span,
                           "payload": result.hex(), "crc": checksum})
        return {"start": start, "count": count, "width": width,
                "fragments": fragments, "parity": parity}

    if task_id == "P15":
        names = [f"g{i}" for i in range(rng.randint(3, 5) if public
                                      else rng.randint(5, 8))]
        jobs = []
        for i in range(9 if public else rng.randint(30, 95)):
            start = rng.randint(-40, 130)
            jobs.append({"start": start, "end": start + rng.randint(1, 25),
                         "value": rng.randint(-80, 100),
                         "group": rng.choice(names)})
        incompatible = [[a, b] for i, a in enumerate(names)
                        for b in names[i + 1:] if rng.random() < .12]
        exact_count = (len(names) if slot >= 0 and slot % 11 == 0 else
                       rng.randint(1, min(3, len(names))))
        required = rng.sample(names, rng.randint(0, min(2, exact_count)))
        return {"jobs": jobs, "cooldown": rng.randint(0, 3),
                "incompatible": incompatible, "required": required,
                "exact_count": exact_count}

    if task_id == "P16":
        raw = bytearray(integers(rng.randint(3, 7) if public
                                 else rng.randint(30, 170), 0, 255))
        init = rng.randint(0, 65535)

        def crc(bytes_data):
            state = init
            for byte in bytes_data:
                state ^= byte << 8
                for _ in range(8):
                    state = ((state << 1) ^ (0x1021 if state & 0x8000 else 0)) & 65535
            return state

        target_bytes = raw[:]
        bit_count = rng.choice((0, 1, 2, 2))
        for bit in rng.sample(range(8 * len(raw)), bit_count):
            target_bytes[bit // 8] ^= 1 << (7 - bit % 8)
        return {"hex": raw.hex(), "init": init, "target": crc(target_bytes)}

    if task_id == "P17":
        n = rng.randint(7, 18) if public else rng.randint(300, 2000)
        parents = [-1] + [rng.randrange(i) for i in range(1, n)]
        weights = [0] + integers(n - 1, -10**7, 10**7)
        queries = []
        for i in range(12 if public else rng.randint(100, 450)):
            root, u, v = (rng.randrange(n) for _ in range(3))
            k = rng.choice((0, rng.randint(0, n + 5), n + 1))
            queries.append([root, u, v, k])
        return {"parent": parents, "weights": weights, "queries": queries}

    if task_id == "P18":
        if slot % 3 == 0:
            pattern = word(rng.randint(1, 4), "ab")
            raw = pattern * rng.randint(2, 9)
        elif slot % 3 == 1:
            raw = word(rng.randint(5, 13) if public else rng.randint(37, 84), "ab🙂")
        else:
            raw = word(rng.randint(7, 14) if public else rng.randint(35, 78), "aaabb")
        text = raw[:22 if public else 88]
        n = len(text)
        fees = integers(n, -15, 17)
        min_parts = rng.randint(0, min(n, 4))
        max_parts = rng.randint(max(min_parts, 1), n) if n else 0
        return {"text": text, "fees": fees, "min_parts": min_parts,
                "max_parts": max_parts}

    if task_id == "P19":
        dollar = "$" + "{"
        atoms = ("plain", "'single text'", '"double text"', "a\\ b",
                 "''", '"x\\"y"', dollar + "X}",
                 dollar + "Y:-nested" + dollar + "Z:-fallback}}",
                 dollar + "Z:+active}", dollar + "Y:+unused}",
                 "'" + dollar + "X}'", "🙂", "é")
        line = " ".join(rng.choice(atoms)
                        for _ in range(5 if public else rng.randint(9, 28)))
        if slot % 8 == 6:
            line += " " + dollar + "BAD-NAME}"
        elif slot % 10 == 8:
            line += " 'unclosed"
        return {"line": line,
                "vars": {"X": "a b🙂", "Y": "", "Z": "ok", "W": "ignored"}}

    if task_id == "P20":
        x, y, z = integers(3, 0, 12)
        templates = (
            f"min(x + {x},abs(-{y})) / (y + 1)",
            f"gcd({x}!,lcm({y}+1,{z}+1))",
            f"ceil((x - {x}) / (y+1)) + floor((-{y})/3)",
            f"max({x}^2, min({y}+x, {z}*y))",
            f"({x}+{y}) % ({z}+1) + abs(x)",
            f"-({x}+y)^2 + ({z}+1)! / (x+1)",
            f"gcd({x}+1, x/2)",
            f"(x+{y})! / ({z}+1)",
            f"({x} / ({y}-{y})) + y",
            f"(x+y) ^ (-{z})",
            f"lcm(x,y) + {z} - floor(x / y)",
        )
        return {"expression": rng.choice(templates),
                "vars": {"x": [rng.randint(-20, 20), rng.randint(1, 9)],
                         "y": [rng.randint(-10, 10), rng.randint(1, 6)]}}

    raise KeyError(task_id)


_SOLVERS.update({
    f"P{i:02d}": globals()[f"_v3_p{i:02d}"] for i in range(1, 21)
})


def _compact(value: object) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def reference(case: dict) -> str:
    """Return the executable, standalone reference program for a case."""
    task_id = case["id"]
    function = _SOLVERS[task_id]
    # inspect draws from our own static file. User submissions never enter this
    # path or run in the host interpreter.
    source = inspect.getsource(function)
    return source.replace("def " + function.__name__ + "(", "def solve(", 1)


def generate(seed: int, *, _only: str | None = None) -> list[dict]:
    """Twenty v4.0 expert programming tasks, with isolated private inputs."""
    if type(seed) is not int:
        raise TypeError("seed must be int")
    if _only is not None and _only not in _V4_SPECS:
        raise KeyError(_only)
    from collections import Counter
    output = []
    for task_id, spec in _V4_SPECS.items():
        if _only is not None and task_id != _only:
            continue  # Internal focused audit: skip unrelated trusted cases.
        title, instruction = spec
        rng = random.Random(f"NOEMA-100|programming|v4|{seed}|{task_id}")
        solver = _SOLVERS[task_id]
        examples = [
            _v4_random_input(task_id,
                             random.Random(f"NOEMA-100|v4|public|{task_id}|{slot}"), slot)
            for slot in (-2, -1)
        ]
        example_rows = [
            {"input": _compact(payload), "output": solver(_compact(payload))}
            for payload in examples
        ]
        seen = {row["input"] for row in example_rows}
        tests = []
        answers = Counter()

        def append(payload):
            encoded = _compact(payload)
            if encoded in seen:
                return
            expected = solver(encoded)
            # A constant answer can earn at most 5/20 hidden cases.
            if answers[expected] >= 5:
                return
            seen.add(encoded)
            answers[expected] += 1
            tests.append({"input": encoded, "expected": expected})

        fixtures = [
            _v4_random_input(task_id,
                             random.Random(f"NOEMA-100|v4|fixed|{task_id}|{slot}"), slot)
            for slot in range(4)
        ]
        for payload in fixtures:
            append(payload)
        attempts = 0
        while len(tests) < 20:
            attempts += 1
            if attempts > 1000:
                raise RuntimeError(f"Insufficient unique hidden inputs for {task_id}")
            slot = len(tests)
            append(_v4_random_input(task_id, rng, slot + attempts))
        prompt = (
            f"{title}\n\nWrite Python 3.12 code defining "
            "def solve(data: str) -> str. The runner passes one JSON object "
            "as data and checks the returned string. Use only the standard "
            "library. Return only Python source. No stdin, print-based answer, "
            "files or network.\n\n"
            f"Specification: {instruction}\n\n"
            "Compact JSON output means no extraneous spaces, preserving "
            "non-ASCII characters. Do not add a trailing newline.\n\n"
            "Public examples:\n"
            + "\n".join(
                f"Input: {row['input']}\nOutput: {row['output']}"
                for row in example_rows
            )
        )
        output.append({
            "id": task_id,
            "title": title,
            "category": "programming",
            "difficulty": "expert",
            "version": "4.0",
            "seed": seed,
            "prompt": prompt,
            "max_tokens": 8000,
            "timeout": 600,
            "metadata": {
                "language": "python3.12",
                "interface": "solve(data:str)->str",
                "public_examples": example_rows,
                "hidden_test_count": len(tests),
                "needs_docker": True,
            },
            "_tests": tests,
            "_memory_mb": 192,
        })
    return output


def grade(case: dict, response: str) -> dict:
    """Run the candidate only in Docker and score passed private cases."""
    if (not isinstance(case, dict) or case.get("id") not in _SOLVERS or
            case.get("category") != "programming" or
            not isinstance(case.get("_tests"), list) or
            not case["_tests"]):
        return {"score": 0.0, "status": "benchmark_error",
                "details": "Malformed internal programming case."}
    response = _unwrap_code(response)
    if not _check_code(response):
        return {"score": 0.0, "status": "invalid",
                "details": "Python source must define def solve(data: str) -> str."}
    # Normalize JSON only inside the sandbox. Literal error responses stay literal.
    def normalize(value):
        try:
            return json.dumps(json.loads(value), sort_keys=True, ensure_ascii=False,
                              separators=(",", ":"))
        except (ValueError, TypeError):
            return value

    tests = [{**row, "expected": normalize(row["expected"])} for row in case["_tests"]]
    response += (
            "\n\nimport json as _noema_json\n"
            "_noema_solve = solve\n"
            "def solve(data):\n"
            "    answer = _noema_solve(data)\n"
            "    if not isinstance(answer, str): raise TypeError('solve must return str')\n"
            "    try: return _noema_json.dumps(_noema_json.loads(answer), sort_keys=True, "
            "ensure_ascii=False, separators=(',', ':'))\n"
            "    except ValueError: return answer\n"
    )
    result = run_python(response, tests, timeout=_SANDBOX_TIMEOUT,
                        memory_mb=case.get("_memory_mb", 128))
    status = result["status"]
    passed, total = result["passed"], result["total"]
    return {
        "score": round(passed / total, 6) if status == "graded" and total else 0.0,
        "status": status,
        "details": result["details"],
    }


# V4 references are exported as standalone source by reference().
def _v4_p01(data: str) -> str:
    import json
    t = json.loads(data)
    a = t["numbers"][:]
    n = len(a)
    trees = [[0] * (n + 1) for _ in range(2)]

    def update(i, delta):
        x = i + 1
        signed = delta if i % 2 == 0 else -delta
        while x <= n:
            trees[0][x] += signed
            trees[1][x] += signed * i
            x += x & -x

    def prefix(tree, x):
        total = 0
        while x:
            total += tree[x]
            x -= x & -x
        return total

    for i, x in enumerate(a):
        update(i, abs(x))
    origin, direction, answers = 0, 1, []
    for op in t["operations"]:
        kind = op[0]
        if kind == "rotate":
            origin = (origin - direction * op[1]) % n
        elif kind == "reverse":
            origin = (origin + direction * (n - 1)) % n
            direction = -direction
        elif kind in ("set", "swap"):
            i = (origin + direction * op[1]) % n
            j = (origin + direction * op[2]) % n if kind == "swap" else i
            x, y = (a[j], a[i]) if kind == "swap" else (op[2], op[2])
            if kind == "swap" and i == j:
                continue
            update(i, abs(x) - abs(a[i]))
            a[i] = x
            if kind == "swap":
                update(j, abs(y) - abs(a[j]))
                a[j] = y
        else:
            start = (origin + direction * op[1]) % n
            left, done, ordinary, moment = op[2], 0, 0, 0
            while left:
                size = min(left, n - start if direction == 1 else start + 1)
                lo, hi = ((start, start + size) if direction == 1
                          else (start - size + 1, start + 1))
                s = prefix(trees[0], hi) - prefix(trees[0], lo)
                m = prefix(trees[1], hi) - prefix(trees[1], lo)
                sign = (1 if start % 2 == 0 else -1) * (1 if done % 2 == 0 else -1)
                ordinary += sign * s
                moment += sign * (direction * m + (done + 1 - direction * start) * s)
                done += size
                left -= size
                start = (start + direction * size) % n
            answers.append([ordinary % 97, moment % 97])
    return json.dumps(answers, separators=(",", ":"))


def _v4_p02(data: str) -> str:
    import json
    t = json.loads(data)
    active = {}

    def change(a, b, delta):
        pair = min(a, b), max(a, b)
        active[pair] = active.get(pair, 0) + delta
        if not active[pair]:
            del active[pair]

    def probe(lo, hi, threshold, rank):
        events = {}
        if lo > hi:
            return [0, None]
        for (a, b), copies in active.items():
            a, b = max(a, lo), min(b, hi)
            if a <= b:
                events[a] = events.get(a, 0) + copies
                events[b + 1] = events.get(b + 1, 0) - copies
        count, coverage, previous, kth = 0, 0, None, None
        for point, delta in sorted(events.items()):
            if previous is not None and coverage >= threshold:
                length = point - previous
                if 0 <= rank - count < length:
                    kth = previous + rank - count
                count += length
            coverage += delta
            previous = point
        return [count, kth]

    for a, b in t["segments"]:
        change(a, b, 1)
    answers = [[probe(*q) for q in t["probes"][0]]]
    for i, (op, a, b) in enumerate(t["events"], 1):
        change(a, b, 1 if op == "add" else -1)
        answers.append([probe(*q) for q in t["probes"][i]])
    return json.dumps(answers, separators=(",", ":"))


def _v4_p03(data: str) -> str:
    import json
    t = json.loads(data)
    a, answers = t["tokens"][:], []
    for op in t["operations"]:
        if op[0] == "set":
            a[op[1]] = op[2]
        elif op[0] == "reverse":
            a[op[1]:op[2]] = a[op[1]:op[2]][::-1]
        elif op[0] == "rotate":
            _, l, r, k = op
            if r > l:
                k %= r - l
                part = a[l:r]
                a[l:r] = part[-k:] + part[:-k] if k else part
        else:
            _, l, r, k, minimum, side = op
            positions = {}
            for i, token in enumerate(a[l:r]):
                positions.setdefault(token, []).append(i)
            items = [(token, len(pos), pos[0], pos[-1])
                     for token, pos in positions.items() if len(pos) >= minimum]
            items.sort(key=lambda x: (-x[1], x[2] if side == "first" else -x[3]))
            answers.append([list(x) for x in items[:max(0, k)]])
    return json.dumps(answers, ensure_ascii=False, separators=(",", ":"))


def _v4_p04(data: str) -> str:
    import heapq
    import json
    t = json.loads(data)
    grid = t["grid"]
    h, w, cap = len(grid), len(grid[0]), t["capacity"]
    start, target = tuple(t["start"]), tuple(t["target"])
    portals = {}
    for r in range(h):
        for c in range(w):
            if grid[r][c] in "01":
                portals.setdefault(grid[r][c], []).append((r, c))
    sr, sc = start
    ch = grid[sr][sc]
    if ch in "#ABCX":
        return '{"cost":-1,"ways":0}'
    key = 1 << "abc".index(ch) if ch in "abc" else 0
    initial = (sr, sc, key, int(ch == "!"), cap, 0)
    dist, ways, queue = {initial: 0}, {initial: 1}, [(0, initial)]
    mod = 1000000007
    while queue:
        cost, state = heapq.heappop(queue)
        if dist[state] != cost:
            continue
        r, c, keys, switch, battery, parity = state
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w):
                continue
            cell = grid[nr][nc]
            if cell == "#" or cell in "ABC" and not keys & (1 << "ABC".index(cell)):
                continue
            if cell == "X" and not switch or cell == "~" and not battery:
                continue
            step = int(cell) if cell in "234" else 1
            new_parity = (parity + step) % 2
            if cell == "E" and new_parity or cell == "O" and not new_parity:
                continue
            nk = keys | (1 << "abc".index(cell)) if cell in "abc" else keys
            ns = switch ^ int(cell == "!")
            nb = cap if cell == "+" else battery - int(cell == "~")
            if cell in portals:
                pair = portals[cell]
                nr, nc = pair[1] if (nr, nc) == pair[0] else pair[0]
            nxt = (nr, nc, nk, ns, nb, new_parity)
            ncst = cost + step
            if ncst < dist.get(nxt, 10**30):
                dist[nxt], ways[nxt] = ncst, ways[state]
                heapq.heappush(queue, (ncst, nxt))
            elif ncst == dist[nxt]:
                ways[nxt] = (ways[nxt] + ways[state]) % mod
    goals = [s for s in dist if s[:2] == target
             and s[2] & t["required_mask"] == t["required_mask"]
             and (t["end_switch"] < 0 or s[3] == t["end_switch"])
             and s[4] >= t["min_charge"]]
    best = min((dist[s] for s in goals), default=-1)
    count = sum(ways[s] for s in goals if dist[s] == best) % mod
    return json.dumps({"cost": best, "ways": count}, separators=(",", ":"))


def _v4_p05(data: str) -> str:
    import json
    t = json.loads(data)
    a, b = t["a"], t["b"]
    io, ie, do, de, sub, swap = t["costs"]
    cap, mod = t["max_swaps"], 1000000007
    n, m = len(a), len(b)
    dp = [[{} for _ in range(m + 1)] for _ in range(n + 1)]
    dp[0][0][("M", 0)] = (0, 1)

    def relax(i, j, last, used, cost, count):
        key = last, used
        old = dp[i][j].get(key)
        if old is None or cost < old[0]:
            dp[i][j][key] = cost, count
        elif cost == old[0]:
            dp[i][j][key] = cost, (old[1] + count) % mod

    for i in range(n + 1):
        for j in range(m + 1):
            for (last, used), (cost, count) in dp[i][j].items():
                if i < n:
                    relax(i + 1, j, "D", used, cost + (de if last == "D" else do), count)
                if j < m:
                    relax(i, j + 1, "I", used, cost + (ie if last == "I" else io), count)
                if i < n and j < m:
                    relax(i + 1, j + 1, "M", used, cost + (0 if a[i] == b[j] else sub), count)
                if (used < cap and i + 1 < n and j + 1 < m
                        and a[i] != a[i + 1] and a[i:i+2] == b[j:j+2][::-1]):
                    relax(i + 2, j + 2, "M", used + 1, cost + swap, count)
    end = dp[n][m].values()
    best = min(x[0] for x in end)
    return json.dumps([best, sum(c for v, c in end if v == best) % mod], separators=(",", ":"))


def _v4_p06(data: str) -> str:
    import json
    t = json.loads(data)
    s, budget, locked = t["text"], t["budget"], set(t["locked"])
    n, inf, mod = len(s), 10**9, 1000000007
    pairs = ("()", "[]", "{}")
    alphabet = "()[]{}"

    def penalty(i, ch):
        old = s[i]
        if old == "?":
            return 0
        if old == ch:
            return 0
        if i in locked or old not in alphabet:
            return inf
        a, b = alphabet.index(old), alphabet.index(ch)
        return int(a // 2 != b // 2) + 2 * int(a % 2 != b % 2)

    cost = [[inf] * (n + 1) for _ in range(n + 1)]
    ways = [[0] * (n + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        cost[i][i], ways[i][i] = 0, 1
    for size in range(2, n + 1, 2):
        for l in range(n - size + 1):
            r = l + size
            for mid in range(l + 1, r, 2):
                if cost[l + 1][mid] == inf or cost[mid + 1][r] == inf:
                    continue
                for opening, closing in pairs:
                    x = (penalty(l, opening) + penalty(mid, closing)
                         + cost[l + 1][mid] + cost[mid + 1][r])
                    count = ways[l + 1][mid] * ways[mid + 1][r] % mod
                    if x < cost[l][r]:
                        cost[l][r], ways[l][r] = x, count
                    elif x == cost[l][r] and x < inf:
                        ways[l][r] = (ways[l][r] + count) % mod
    valid = [(r - l, l, cost[l][r], ways[l][r])
             for l in range(n) for r in range(l + 2, n + 1, 2) if cost[l][r] <= budget]
    length = max((x[0] for x in valid), default=0)
    return json.dumps({"length": length, "windows": [[l, c, w] for z, l, c, w in valid if z == length]},
                      separators=(",", ":"))


def _v4_p07(data: str) -> str:
    import json
    from functools import lru_cache
    t = json.loads(data)
    names = sorted(t["vertices"])
    n = len(names)
    index = {x: i for i, x in enumerate(names)}
    pred = [0] * n
    for a, b in t["edges"]:
        pred[index[b]] |= 1 << index[a]
    mask = 0
    while True:
        nxt = mask
        for i in range(n):
            if pred[i] & mask == pred[i]:
                nxt |= 1 << i
        if nxt == mask:
            break
        mask = nxt
    full = (1 << n) - 1
    if mask != full:
        return "CYCLE"
    windows = [t["windows"][name] for name in names]

    def available(mask, i):
        return not mask >> i & 1 and pred[i] & mask == pred[i] and windows[i][0] <= mask.bit_count() <= windows[i][1]

    @lru_cache(None)
    def finish(mask):
        if mask == full:
            return True
        return any(available(mask, i) and finish(mask | 1 << i) for i in range(n))

    if not finish(0):
        return "IMPOSSIBLE"
    count = [0] * (full + 1)
    reachable = bytearray(full + 1)
    count[0], reachable[0] = 1, 1
    choices = [set() for _ in names]
    for mask in range(full):
        if not reachable[mask]:
            continue
        pos = mask.bit_count()
        for i in range(n):
            if available(mask, i) and finish(mask | 1 << i):
                nxt = mask | 1 << i
                reachable[nxt] = 1
                count[nxt] = (count[nxt] + count[mask]) % 1000000007
                choices[pos].add(names[i])
    order, mask = [], 0
    while mask != full:
        for i in range(n):
            if available(mask, i) and finish(mask | 1 << i):
                order.append(names[i])
                mask |= 1 << i
                break
    return json.dumps({"order": order, "count": count[full], "choices": [sorted(x) for x in choices]},
                      ensure_ascii=False, separators=(",", ":"))


def _v4_p08(data: str) -> str:
    import json
    t = json.loads(data)
    s, depth = t["text"], t["depth"]
    n, mod = len(s), 1000000007
    if not n:
        return '{"length":0,"ways":1}'
    repetitions = {}
    mirrors = set()
    for l in range(n):
        for r in range(l + 2, n + 1):
            word = s[l:r]
            repetitions[l, r] = [(l + k, (r - l) // k)
                                  for k in range(1, (r - l) // 2 + 1)
                                  if (r - l) % k == 0 and word[:k] * ((r - l) // k) == word]
            if len(word) % 2 == 0 and word[:len(word)//2] == word[len(word)//2:][::-1]:
                mirrors.add((l, r))
    previous = None
    for d in range(depth + 1):
        cost = [[0] * (n + 1) for _ in range(n + 1)]
        ways = [[0] * (n + 1) for _ in range(n + 1)]
        for size in range(1, n + 1):
            for l in range(n - size + 1):
                r = l + size
                best, count = size, 1
                def consider(value, number):
                    nonlocal best, count
                    if value < best:
                        best, count = value, number
                    elif value == best:
                        count = (count + number) % mod
                for mid in range(l + 1, r):
                    consider(cost[l][mid] + cost[mid][r], ways[l][mid] * ways[mid][r] % mod)
                if d:
                    pc, pw = previous
                    for mid, k in repetitions.get((l, r), ()):
                        consider(len(str(k)) + 2 + pc[l][mid], pw[l][mid])
                    if (l, r) in mirrors:
                        mid = (l + r) // 2
                        consider(3 + pc[l][mid], pw[l][mid])
                cost[l][r], ways[l][r] = best, count
        previous = cost, ways
    return json.dumps({"length": cost[0][n], "ways": ways[0][n]}, separators=(",", ":"))


def _v4_p09(data: str) -> str:
    import json
    t = json.loads(data)
    answer = []
    for profile in t["profiles"]:
        bases, allowed = profile["bases"], profile["allowed"]
        states = {t["number"]: ((), 1)}
        found = None
        for pos in range(t["max_digits"]):
            base, digits = bases[pos % len(bases)], set(allowed[pos % len(bases)])
            following, endings = {}, []
            for value, (suffix, count) in states.items():
                for digit in digits:
                    if (value - digit) % base:
                        continue
                    quotient = (value - digit) // base
                    word = (digit,) + suffix
                    if quotient == 0 and (digit != 0 or pos == 0):
                        endings.append((word, count))
                    else:
                        old = following.get(quotient)
                        following[quotient] = ((min(old[0], word), old[1] + count)
                                               if old else (word, count))
            if endings:
                found = [list(min(x[0] for x in endings)), sum(x[1] for x in endings)]
                break
            states = following
        answer.append(found if found is not None else [None, 0])
    return json.dumps(answer, separators=(",", ":"))


def _v4_p10(data: str) -> str:
    import json
    t = json.loads(data)
    groups = {}
    for denom, limit, unit, activation, group in t["coins"]:
        groups.setdefault(group, []).append((denom, limit, unit, activation))
    amount, active, mod = t["amount"], t["active"], 1000000007
    dp = {(0, 0): (0, 0, 1)}
    for coins in groups.values():
        nxt = dict(dp)
        for (value, used), (fee, number, ways) in dp.items():
            if used >= active:
                continue
            for denom, limit, unit, activation in coins:
                for k in range(1, min(limit, (amount - value) // denom) + 1):
                    key = value + k * denom, used + 1
                    candidate = fee + k * unit + activation, number + k
                    old = nxt.get(key)
                    if old is None or candidate < old[:2]:
                        nxt[key] = (*candidate, ways)
                    elif candidate == old[:2]:
                        nxt[key] = (*candidate, (old[2] + ways) % mod)
        dp = nxt
    result = dp.get((amount, active))
    return json.dumps({"fee": result[0] if result else None, "coins": result[1] if result else None,
                       "ways": result[2] if result else 0}, separators=(",", ":"))


def _v4_p11(data: str) -> str:
    import json
    t = json.loads(data)
    a = [row[:] for row in t["matrix"]]
    checkpoints, answers = [], []
    for op in t["actions"]:
        kind = op[0]
        if kind == "begin":
            checkpoints.append([row[:] for row in a])
        elif kind == "commit":
            checkpoints.pop()
        elif kind == "rollback":
            a = checkpoints.pop()
        elif kind == "cw":
            a = [list(row) for row in zip(*a[::-1])]
        elif kind == "ccw":
            a = [list(row) for row in zip(*a)][::-1]
        elif kind == "slide":
            _, r, k = op
            k %= len(a[r])
            if k:
                a[r] = a[r][-k:] + a[r][:-k]
        elif kind == "turn":
            _, r, c, size = op
            square = [row[c:c+size] for row in a[r:r+size]]
            for i, row in enumerate(zip(*square[::-1])):
                a[r+i][c:c+size] = row
        elif kind == "set":
            _, r, c, x = op
            a[r][c] = x
        elif kind == "add":
            _, r0, c0, r1, c1, x = op
            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    a[r][c] += x
        else:
            _, r0, c0, r1, c1 = op
            cells = [(a[r][c], r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
            if kind == "sum":
                answers.append(sum(x for x, _, _ in cells))
            else:
                value, r, c = min(cells)
                answers.append([value, sum(x == value for x, _, _ in cells), [r, c]])
    return json.dumps({"matrix": a, "answers": answers}, separators=(",", ":"))


def _v4_p12(data: str) -> str:
    import json
    from fractions import Fraction
    t = json.loads(data)
    a, answers = t["numbers"][:], []
    for op in t["operations"]:
        if op[0] == "set":
            a[op[1]] = op[2]
        elif op[0] == "add":
            _, l, r, delta = op
            for i in range(l, r):
                a[i] += delta
        else:
            _, l, r, k = op
            part = sorted(a[l:r])
            pivot = part[k-1]
            median = Fraction(part[(len(part)-1)//2] + part[len(part)//2], 2)
            answers.append([part[0], part[-1], pivot, str(median), sum(part[:k]),
                            sum(abs(x - pivot) for x in part)])
    return json.dumps(answers, separators=(",", ":"))


def _v4_p13(data: str) -> str:
    import json
    from collections import deque
    t = json.loads(data)
    links = t["links"]
    answers = []
    for q in t["queries"]:
        path = q["path"]
        parts = [] if path.startswith("/") else [x for x in q["cwd"].split("/") if x]
        pending = deque(x for x in path.split("/") if x)
        followed, failed = [], False
        while pending:
            component = pending.popleft()
            if component == ".":
                continue
            if component == "..":
                if parts:
                    parts.pop()
                continue
            parts.append(component)
            name = "/" + "/".join(parts)
            if name not in links or (q["nofollow"] and not pending):
                continue
            if len(followed) == q["limit"]:
                failed = True
                break
            followed.append(name)
            parts.pop()
            target = links[name]
            if target.startswith("/"):
                parts.clear()
            pending.extendleft(reversed([x for x in target.split("/") if x]))
        answers.append(["LOOP", None, followed] if failed else
                       ["OK", "/" + "/".join(parts), followed])
    return json.dumps(answers, ensure_ascii=False, separators=(",", ":"))


def _v4_p14(data: str) -> str:
    import json
    t = json.loads(data)
    start, n, width = t["start"], t["count"], t["width"]

    def decode(row):
        raw = row["payload"]
        if len(raw) != 2 * width or any(c not in "0123456789abcdefABCDEF" for c in raw):
            return None
        b = bytes.fromhex(raw)
        return int.from_bytes(b, "big") if sum(b) % 256 == row["crc"] else None

    known, corrupt = {}, set()
    for row in t["fragments"]:
        i = row["seq"] - start
        if not 0 <= i < n:
            continue
        value = decode(row)
        if value is None:
            corrupt.add(i)
        elif i not in known:
            known[i] = value
    rows = []
    for row in t["parity"]:
        rhs = decode(row)
        if rhs is None or any(not start <= s < start + n for s in row["terms"]):
            continue
        mask = 0
        for s in row["terms"]:
            i = s - start
            if i in known:
                rhs ^= known[i]
            else:
                mask ^= 1 << i
        rows.append([mask, rhs])
    pivot = 0
    for i in range(n):
        bit = 1 << i
        found = next((j for j in range(pivot, len(rows)) if rows[j][0] & bit), None)
        if found is None:
            continue
        rows[pivot], rows[found] = rows[found], rows[pivot]
        for j in range(len(rows)):
            if j != pivot and rows[j][0] & bit:
                rows[j][0] ^= rows[pivot][0]
                rows[j][1] ^= rows[pivot][1]
        pivot += 1
    recovered = set()
    for mask, value in rows:
        if mask and mask & (mask - 1) == 0:
            i = mask.bit_length() - 1
            known[i] = value
            recovered.add(i)
    missing = [start + i for i in range(n) if i not in known]
    message = None if missing else b"".join(known[i].to_bytes(width, "big") for i in range(n)).hex().upper()
    return json.dumps({"message": message, "missing": missing, "corrupt": sorted(start+i for i in corrupt),
                       "recovered": sorted(start+i for i in recovered)}, separators=(",", ":"))


def _v4_p15(data: str) -> str:
    import json
    t = json.loads(data)
    jobs = sorted(t["jobs"], key=lambda x: (x["start"], x["end"]))
    names = sorted({x["group"] for x in jobs} | set(t["required"])
                   | {g for pair in t["incompatible"] for g in pair}
                   | set(t["requires"]) | {g for seq in t["requires"].values() for g in seq})
    ids = {g: i for i, g in enumerate(names)}
    required = sum(1 << ids[g] for g in set(t["required"]))
    needs, banned = [0] * len(names), [0] * len(names)
    for g, seq in t["requires"].items():
        needs[ids[g]] = sum(1 << ids[x] for x in set(seq))
    for a, b in t["incompatible"]:
        banned[ids[a]] |= 1 << ids[b]
        banned[ids[b]] |= 1 << ids[a]
    delays = {(a, b): d for a, b, d in t["delays"]}
    mod = 1000000007
    ending = []
    for j, job in enumerate(jobs):
        group = ids[job["group"]]
        bit = 1 << group
        states = {}
        if not needs[group]:
            states[bit] = (job["value"], 1)
        for i in range(j):
            prev = jobs[i]
            if job["start"] < prev["end"] + t["cooldown"] + delays.get((prev["group"], job["group"]), 0):
                continue
            for mask, (score, ways) in ending[i].items():
                if mask & (bit | banned[group]) or mask & needs[group] != needs[group]:
                    continue
                key, value = mask | bit, score + job["value"]
                old = states.get(key)
                if old is None or value > old[0]:
                    states[key] = value, ways
                elif value == old[0]:
                    states[key] = value, (old[1] + ways) % mod
        ending.append(states)
    candidates = [(score, ways) for states in ending for mask, (score, ways) in states.items()
                  if mask.bit_count() == t["exact_count"] and mask & required == required]
    if t["exact_count"] == 0 and not required:
        candidates.append((0, 1))
    best = max((x[0] for x in candidates), default=None)
    ways = sum(x[1] for x in candidates if x[0] == best) % mod
    return json.dumps({"max": best, "ways": ways}, separators=(",", ":"))


def _v4_p16(data: str) -> str:
    import json
    t = json.loads(data)
    raw = bytearray.fromhex(t["hex"])

    def advance(x):
        return ((x << 1) ^ (0x1021 if x & 0x8000 else 0)) & 65535

    crc = t["init"]
    for byte in raw:
        crc ^= byte << 8
        for _ in range(8):
            crc = advance(crc)
    syndrome = crc ^ t["target"]
    effects = [0] * (8 * len(raw))
    x = 0x1021
    for i in range(len(effects) - 1, -1, -1):
        effects[i] = x
        x = advance(x)
    allowed = [i for i in range(len(effects)) if i not in set(t["protected"])]
    weights, limit = t["penalties"], t["limit"]
    best = (0, 0, ()) if syndrome == 0 else None

    def consider(bits):
        nonlocal best
        candidate = sum(weights[i] for i in bits), len(bits), tuple(bits)
        if best is None or candidate < best:
            best = candidate

    pairs = {}
    for pos, k in enumerate(allowed):
        if limit >= 1 and effects[k] == syndrome:
            consider([k])
        if limit >= 3 and syndrome ^ effects[k] in pairs:
            _, ij = pairs[syndrome ^ effects[k]]
            consider([*ij, k])
        if limit >= 2:
            for i in allowed[:pos]:
                effect = effects[i] ^ effects[k]
                if effect == syndrome:
                    consider([i, k])
                if limit >= 3:
                    candidate = weights[i] + weights[k], (i, k)
                    if effect not in pairs or candidate < pairs[effect]:
                        pairs[effect] = candidate
    if best is None:
        return '{"bits":null,"hex":null,"cost":null}'
    bits = best[2]
    for i in bits:
        raw[i // 8] ^= 1 << (7 - i % 8)
    return json.dumps({"bits": list(bits), "hex": raw.hex().upper(), "cost": best[0]}, separators=(",", ":"))


def _v4_p17(data: str) -> str:
    import json
    t = json.loads(data)
    parent, weights = t["parent"], t["weights"][:]
    n = len(parent)
    children = [[] for _ in parent]
    depth = [0] * n
    up = [[0] * n for _ in range(n.bit_length())]
    for i in range(1, n):
        children[parent[i]].append(i)
        depth[i] = depth[parent[i]] + 1
        up[0][i] = parent[i]
    for k in range(1, len(up)):
        for i in range(n):
            up[k][i] = up[k-1][up[k-1][i]]
    tin, tout, timer = [0] * n, [0] * n, 0
    stack = [(0, False)]
    while stack:
        v, leaving = stack.pop()
        if leaving:
            tout[v] = timer
        else:
            tin[v] = timer
            timer += 1
            stack.append((v, True))
            stack.extend((c, False) for c in reversed(children[v]))

    def ascend(v, steps):
        for k in range(len(up)):
            if steps >> k & 1:
                v = up[k][v]
        return v

    def lca(a, b):
        if depth[a] < depth[b]:
            a, b = b, a
        a = ascend(a, depth[a] - depth[b])
        if a == b:
            return a
        for k in range(len(up)-1, -1, -1):
            if up[k][a] != up[k][b]:
                a, b = up[k][a], up[k][b]
        return up[0][a]

    paths, subtree = [0] * (n + 1), [0] * (n + 1)
    def add(tree, i, value):
        i += 1
        while i <= n:
            tree[i] += value
            i += i & -i
    def prefix(tree, i):
        value = 0
        while i:
            value += tree[i]
            i -= i & -i
        return value
    def change(v, delta):
        add(paths, tin[v], delta)
        add(paths, tout[v], -delta)
        add(subtree, tin[v], delta)
    for i in range(1, n):
        change(i, weights[i])
    answers = []
    for op in t["operations"]:
        if op[0] == "set":
            _, v, value = op
            change(v, value - weights[v])
            weights[v] = value
            continue
        _, root, u, v, k, x = op
        common = lca(u, v)
        reroot = max((common, lca(u, root), lca(v, root)), key=lambda a: depth[a])
        first = depth[u] - depth[common]
        length = first + depth[v] - depth[common]
        kth = (-1 if not 0 <= k <= length else
               ascend(u, k) if k <= first else ascend(v, length - k))
        distance = prefix(paths, tin[u]+1) + prefix(paths, tin[v]+1) - 2*prefix(paths, tin[common]+1)
        total = prefix(subtree, n)
        if x == root:
            inside = total
        elif tin[x] <= tin[root] < tout[x]:
            child = ascend(root, depth[root] - depth[x] - 1)
            inside = total - (prefix(subtree, tout[child]) - prefix(subtree, tin[child]))
        else:
            inside = prefix(subtree, tout[x]) - prefix(subtree, tin[x]+1)
        answers.append([reroot, distance, kth, inside])
    return json.dumps(answers, separators=(",", ":"))


def _v4_p18(data: str) -> str:
    import json
    t = json.loads(data)
    s, n = t["text"], len(t["text"])
    required, forbidden = set(t["required"]), set(t["forbidden"])
    if required & forbidden:
        return '{"cost":null,"pieces":null,"ways":0,"cuts":[]}'
    pal = [[False] * (n+1) for _ in range(n+1)]
    for r in range(1, n+1):
        for l in range(r-1, -1, -1):
            pal[l][r] = s[l] == s[r-1] and (r-l < 3 or pal[l+1][r-1])
    dp = [dict() for _ in range(n+1)]
    dp[0][0] = (0, 1, ())
    mod = 1000000007
    for r in range(1, n+1):
        if r < n and r in forbidden:
            continue
        for l in range(r):
            if not pal[l][r] or any(l < x < r for x in required):
                continue
            for pieces, (cost, ways, cuts) in dp[l].items():
                if pieces >= t["max_parts"]:
                    continue
                value = cost + t["fees"][r-l-1] + (t["cut_fees"][l-1] if l else 0)
                path = cuts + ((l,) if l else ())
                old = dp[r].get(pieces+1)
                if old is None or value < old[0]:
                    dp[r][pieces+1] = value, ways, path
                elif value == old[0]:
                    dp[r][pieces+1] = value, (old[1] + ways) % mod, min(old[2], path)
    options = [(cost, parts, ways, cuts) for parts, (cost, ways, cuts) in dp[n].items()
               if t["min_parts"] <= parts <= t["max_parts"]]
    if not options:
        return '{"cost":null,"pieces":null,"ways":0,"cuts":[]}'
    cost, parts, ways, cuts = min(options, key=lambda x: x[:2])
    return json.dumps({"cost": cost, "pieces": parts, "ways": ways, "cuts": list(cuts)}, separators=(",", ":"))


def _v4_p19(data: str) -> str:
    import json
    import re
    t = json.loads(data)
    line, variables = t["line"], dict(t["vars"])
    dollar = chr(36) + "{"

    def parameter(i, depth):
        if depth > 16:
            raise ValueError()
        j = i + 2
        while j < len(line) and line[j] not in ":}":
            j += 1
        name = line[i+2:j]
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name) or j == len(line):
            raise ValueError()
        if line[j] == "}":
            return ("var", name, "", ()), j + 1
        mode = line[j:j+2]
        if mode not in (":-", ":+", ":="):
            raise ValueError()
        j += 2
        nodes = []
        while j < len(line) and line[j] != "}":
            if line.startswith(dollar, j):
                node, j = parameter(j, depth + 1)
                nodes.append(node)
            elif line[j] == "\\":
                j += 1
                if j == len(line):
                    raise ValueError()
                nodes.append(("lit", line[j]))
                j += 1
            else:
                nodes.append(("lit", line[j]))
                j += 1
        if j == len(line):
            raise ValueError()
        return ("var", name, mode, nodes), j + 1

    def expand(nodes):
        out = []
        for node in nodes:
            if node[0] == "lit":
                out.append(node[1])
                continue
            _, name, mode, word = node
            value = variables.get(name, "")
            if mode == ":+":
                value = expand(word) if value else ""
            elif mode in (":-", ":=") and not value:
                value = expand(word)
                if mode == ":=":
                    variables[name] = value
            out.append(value)
        return "".join(out)

    try:
        tokens, current, state, active, i = [], [], "", False, 0
        while i < len(line):
            ch = line[i]
            if ch in ("'", '"') and (not state or state == ch):
                state = "" if state else ch
                active = True
                i += 1
            elif ch == "\\" and state != "'":
                i += 1
                if i == len(line):
                    raise ValueError()
                current.append(("lit", line[i]))
                active = True
                i += 1
            elif line.startswith(dollar, i) and state != "'":
                node, i = parameter(i, 0)
                current.append(node)
                active = True
            elif ch in " \t" and not state:
                if active:
                    tokens.append(current)
                    current, active = [], False
                i += 1
            else:
                current.append(("lit", ch))
                active = True
                i += 1
        if state:
            raise ValueError()
        if active:
            tokens.append(current)
        return json.dumps({"tokens": [expand(x) for x in tokens], "vars": variables},
                          ensure_ascii=False, separators=(",", ":"))
    except (ValueError, RecursionError):
        return "ERROR"


def _v4_p20(data: str) -> str:
    import json
    import math
    import re
    from fractions import Fraction
    t = json.loads(data)
    source = t["expression"]
    try:
        tokens = re.findall(r"[A-Za-z_][A-Za-z_0-9]*|[0-9]+|\|\||&&|<=|>=|==|!=|[()+*/%^!,:?<>-]", source)
        if "".join(tokens) != re.sub(r"\s+", "", source):
            raise ValueError()
        pos = 0
        def peek():
            return tokens[pos] if pos < len(tokens) else ""
        def take(want=None):
            nonlocal pos
            if pos == len(tokens) or want is not None and tokens[pos] != want:
                raise ValueError()
            token = tokens[pos]
            pos += 1
            return token
        def atom():
            token = take()
            if token == "(":
                result = conditional()
                take(")")
                return result
            if token.isdecimal():
                return ("num", Fraction(int(token)))
            if not (token[0].isalpha() or token[0] == "_"):
                raise ValueError()
            if peek() != "(":
                return ("var", token)
            take("(")
            args = []
            if peek() != ")":
                args.append(conditional())
                while peek() == ",":
                    take(",")
                    args.append(conditional())
            take(")")
            arity = {"abs": 1, "floor": 1, "ceil": 1, "min": 2, "max": 2, "gcd": 2, "lcm": 2}
            if arity.get(token) != len(args):
                raise ValueError()
            return ("call", token, args)
        def power():
            node = atom()
            while peek() == "!":
                take("!")
                node = ("fact", node)
            if peek() == "^":
                take("^")
                node = ("^", node, unary())
            return node
        def unary():
            if peek() in ("+", "-"):
                return ("unary", take(), unary())
            return power()
        def binary(next_level, ops):
            node = next_level()
            while peek() in ops:
                node = (take(), node, next_level())
            return node
        def product():
            return binary(unary, ("*", "/", "%"))
        def sum_expr():
            return binary(product, ("+", "-"))
        def comparison():
            node = sum_expr()
            if peek() in ("<", "<=", ">", ">=", "==", "!="):
                node = (take(), node, sum_expr())
            return node
        def conjunction():
            return binary(comparison, ("&&",))
        def disjunction():
            return binary(conjunction, ("||",))
        def conditional():
            node = disjunction()
            if peek() == "?":
                take("?")
                yes = conditional()
                take(":")
                node = ("?", node, yes, conditional())
            return node
        tree = conditional()
        if pos != len(tokens):
            raise ValueError()

        def integer(x):
            if x.denominator != 1:
                raise ValueError()
            return x.numerator
        def evaluate(node):
            op = node[0]
            if op == "num":
                return node[1]
            if op == "var":
                return Fraction(*t["vars"][node[1]])
            if op == "unary":
                x = evaluate(node[2])
                return x if node[1] == "+" else -x
            if op == "fact":
                x = integer(evaluate(node[1]))
                if not 0 <= x <= 12:
                    raise ValueError()
                return Fraction(math.factorial(x))
            if op == "call":
                name, args = node[1], [evaluate(x) for x in node[2]]
                if name in ("gcd", "lcm"):
                    f = math.gcd if name == "gcd" else math.lcm
                    return Fraction(f(*(integer(x) for x in args)))
                f = {"abs": abs, "floor": math.floor, "ceil": math.ceil,
                     "min": min, "max": max}[name]
                return Fraction(f(*args))
            x = evaluate(node[1])
            if op == "?":
                return evaluate(node[2] if x else node[3])
            if op == "&&":
                return Fraction(bool(x) and bool(evaluate(node[2])))
            if op == "||":
                return Fraction(bool(x) or bool(evaluate(node[2])))
            y = evaluate(node[2])
            if op == "+": return x + y
            if op == "-": return x - y
            if op == "*": return x * y
            if op == "/": return x / y
            if op == "%": return Fraction(integer(x) % integer(y))
            if op == "^":
                k = integer(y)
                if abs(k) > 12:
                    raise ValueError()
                return x ** k
            return Fraction({"<": x < y, "<=": x <= y, ">": x > y,
                             ">=": x >= y, "==": x == y, "!=": x != y}[op])
        return str(evaluate(tree))
    except ZeroDivisionError:
        return "DIV0"
    except (ValueError, KeyError, OverflowError, RecursionError, IndexError, TypeError):
        return "ERROR"


_V4_SPECS = {
    "P01": ("Circular mutable checksum",
        "Input {numbers:[int],operations:[...]}, numbers nonempty. Maintain a circularly indexed "
        "logical array. ['rotate',k] rotates it right by signed k, ['reverse'] reverses the logical "
        "array, ['set',i,x] and ['swap',i,j] use current 0-based logical indices. "
        "['query',i,length] reads length consecutive entries from i, wrapping at the end, "
        "1<=length<=n. For the read values x_j, j starting at 0, return "
        "[sum((-1)^j*abs(x_j)) mod 97, sum((-1)^j*(j+1)*abs(x_j)) mod 97]. "
        "Return a compact JSON array of query results in order."),
    "P02": ("Thresholded dynamic interval coverage",
        "Input {segments:[[a,b]],events:[['add'|'remove',a,b]],probes:[...]}. Endpoints are "
        "signed integers; normalize each pair. Maintain a multiset of inclusive integer intervals. "
        "Remove one guaranteed present copy. probes has len(events)+1 entries, each a list of "
        "[lo,hi,k,rank] queries for the initial or corresponding post-event state. Count integers "
        "in inclusive [lo,hi] covered by at least k copies (k>=1), and find their zero-based "
        "rank-th smallest integer, or null for an invalid rank. lo>hi has count 0. Return nested "
        "compact JSON arrays by snapshot, then query, with [count,kth_or_null] per query. "
        "Coordinates can be huge; do not enumerate them."),
    "P03": ("Mutable frequency podium under sequence edits",
        "Input {tokens:[string],operations:[...]}. All indices are valid. ['set',i,s] replaces "
        "one token, ['reverse',l,r] reverses half-open [l,r), ['rotate',l,r,k] rotates that "
        "slice right by signed k (empty is unchanged). ['top',l,r,k,minimum,side] examines "
        "the current half-open slice. Keep distinct tokens occurring at least minimum (>=1) "
        "times. Rank by decreasing count, then by earliest first local index when side='first', "
        "or latest last local index when side='last'. Return up to max(0,k) records "
        "[token,count,first_local_index,last_local_index] per top operation, in compact JSON. "
        "Tokens compare by exact Unicode code points."),
    "P04": ("Routes with parity gates, switches and battery",
        "Input {grid:[strings],start:[r,c],target:[r,c],capacity:int,required_mask:int,"
        "end_switch:int,min_charge:int}. Move orthogonally inside a rectangular grid. '#' is "
        "blocked; a,b,c collect permanent keys (bits 1,2,4), A,B,C require matching keys. "
        "'!' toggles a switch on entry; 'X' requires it on. '~' consumes one battery unit "
        "on entry and cannot be entered at zero; '+' refills to capacity. 'E'/'O' require "
        "even/odd total cost AFTER entry. Each portal symbol '0' or '1' occurs exactly twice "
        "if used and teleports to its partner on entry without chaining. Digits 2,3,4 cost "
        "their value to enter; every other traversable cell costs 1. Start costs zero, has "
        "full battery, switch off, collects a starting key and toggles if '!'; starting on "
        "#, A/B/C or X is invalid. No other entry effects occur at start. Goal requires all "
        "required_mask bits, switch equal to end_switch (or any if -1), and battery >= "
        "min_charge. Return compact JSON {'cost':minimum_cost_or_-1,'ways':number_of_"
        "minimum_cost_entered_cell_sequences_mod_1000000007}."),
    "P05": ("Affine-gap alignment with limited adjacent swaps",
        "Input {a:string,b:string,costs:[insert_open,insert_extend,delete_open,delete_extend,"
        "substitute,swap],max_swaps:int}. Align Unicode code points left to right. At each step "
        "consume one source and one target (match cost 0 or substitute), delete one source, "
        "insert one target, or consume two distinct adjacent source characters matching the "
        "reverse of the next two target characters (swap). Swap steps use the budget. A "
        "maximal consecutive run of insertions/deletions costs open+(length-1)*extend for its "
        "kind. Count minimum-cost distinct alignment step sequences modulo 1000000007; return "
        "compact JSON [cost,ways]. All costs positive. Swaps do not overlap other steps."),
    "P06": ("Minimum-cost bracket repair windows",
        "Input {text:string,budget:nonnegative int,locked:[indices]}. Find longest nonempty "
        "even-length contiguous substrings repairable to a balanced string over ()[]{}. '?' "
        "can become any bracket at cost 0. Other non-brackets are immutable separators. "
        "A locked bracket cannot change. For an unlocked bracket, changing type (round, "
        "square, curly) costs 1, changing direction (open/close) costs 2, and costs add. "
        "Accept if minimum repair cost <= budget. Return compact JSON {'length':max_length_"
        "or_0,'windows':[[start,minimum_cost,number_of_distinct_minimum_cost_repaired_strings],"
        "...]} for all maximum-length windows in ascending start order; count modulo 1000000007."),
    "P07": ("Time-windowed topological schedules",
        "Input {vertices:[distinct strings],edges:[[before,after]],windows:{vertex:[earliest,"
        "latest]}}. At most 15 vertices. Assign every vertex a distinct position 0..n-1 "
        "inside its inclusive window and respect all directed edges. Duplicate edges do not "
        "matter; self-loops are cycles. Return literal CYCLE if the graph is cyclic, otherwise "
        "IMPOSSIBLE if no schedule meets windows. Else return compact JSON {'order':"
        "lexicographically smallest valid order,'count':number of valid orders modulo "
        "1000000007,'choices':[sorted distinct vertices that can occupy position i in some "
        "valid order, for each i]}."),
    "P08": ("Depth-limited repetition and mirror expression trees",
        "Input {text:string,depth:int 0..4}. A nonempty RAW literal costs its Unicode length. "
        "CONCAT of two nonempty expressions costs the sum. REPEAT(k,x), k>=2, expands to k "
        "copies of x and costs len(decimal k)+2+cost(x). MIRROR(x) expands to x followed by "
        "reverse(x) and costs 3+cost(x). At most depth unary REPEAT/MIRROR nodes may occur "
        "on any root-to-leaf path; CONCAT does not consume depth. Count distinct minimum-cost "
        "parse trees modulo 1000000007, including distinct split positions and unary choices. "
        "Empty text has cost 0 and one tree. Return compact JSON {'length':cost,'ways':count}."),
    "P09": ("Constrained periodic negative-base representations",
        "Input {number:signed int,max_digits:1..60,profiles:[{bases:[negative_base],"
        "allowed:[[signed_digit,...],...]}]}. Each base is -16..-2 and allowed has one "
        "nonempty list per phase; digits are distinct integers in [-(abs(base)-1),"
        "abs(base)-1]. Position 0 is least significant and uses phase position modulo "
        "number of bases. Its digit d contributes d times the product of all previous "
        "bases. For each profile find representations of number using 1..max_digits digits, "
        "no leading zero except the single digit zero. Minimize length, then choose the "
        "lexicographically smallest MSD-first integer digit list. Count ALL shortest "
        "representations. Return compact JSON [[digits,count],...] in profile order, "
        "or [null,0] for an impossible profile."),
    "P10": ("Bounded coins with exclusive families and activation costs",
        "Input {coins:[[denom,limit,unit_fee,activation_fee,group],...],amount:nonnegative int,"
        "active:nonnegative int}. Positive denominations, nonnegative limits, signed fees. "
        "Choose bounded counts summing to amount, using exactly active distinct coin types, "
        "and at most one type per group. Types are distinguished by input index. A used type "
        "costs activation_fee+count*unit_fee. Minimize (total_fee,total_coins) "
        "lexicographically and count optimal count vectors modulo 1000000007. Return compact "
        "JSON {'fee':fee_or_null,'coins':number_or_null,'ways':count}; impossible gives "
        "null,null,0."),
    "P11": ("Transactional matrix transforms and rectangle witnesses",
        "Input {matrix:[nonempty rectangular integer rows],actions:[...]}. ['cw'] and ['ccw'] "
        "rotate the entire matrix 90 degrees; ['slide',r,k] rotates row r right by signed k; "
        "['turn',r,c,size] rotates the indicated in-bounds square clockwise. ['set',r,c,x] "
        "replaces a cell, ['add',r0,c0,r1,c1,x] adds x to the inclusive rectangle. "
        "['sum',r0,c0,r1,c1] returns its sum. ['min',r0,c0,r1,c1] returns "
        "[minimum,multiplicity,[first_row,first_col]] with row-major tie breaking. "
        "['begin'] saves the whole current matrix including orientation, ['commit'] discards "
        "the latest savepoint, ['rollback'] restores it. Savepoints are always valid. "
        "Coordinates refer to current orientation. Return compact JSON {'matrix':final_matrix,"
        "'answers':[query_results]}."),
    "P12": ("Range-add order statistics and absolute deviations",
        "Input {numbers:[int],operations:[...]}. ['set',i,x] replaces a value. "
        "['add',l,r,delta] adds delta to every index in half-open [l,r). "
        "['query',l,r,k] uses nonempty [l,r), 1<=k<=r-l. Return "
        "[minimum,maximum,kth_smallest,exact_median_string,sum_of_k_smallest,"
        "sum_of_absolute_deviations_from_kth] per query. Median is the reduced exact "
        "average of the two middle values, or the middle integer for odd length. Return "
        "a compact JSON array in query order."),
    "P13": ("Per-query symbolic link resolution with traces",
        "Input {links:{canonical_absolute_path:target_string},queries:[{cwd,path,nofollow,"
        "limit},...]}. cwd is an already resolved canonical absolute directory. Split paths "
        "on '/', ignoring empty pieces. '.' is a no-op; '..' pops a component unless at root. "
        "Absolute paths start at root, relative ones at cwd. After appending an ordinary "
        "component, follow any matching link immediately, except when nofollow is true and "
        "there are NO remaining components. Relative link targets start in the link's "
        "containing directory, absolute targets at root. Record each followed absolute link "
        "path in order. If another follow would exceed limit, return ['LOOP',null,trace] "
        "without recording that link. Otherwise return ['OK',canonical_path,trace]. Return "
        "compact JSON results in query order."),
    "P14": ("Recover packets from linear XOR equations",
        "Input {start:int,count:int,width:positive int,fragments:[{seq,payload,crc}],"
        "parity:[{terms:[seq],payload,crc}]}. Required seqs are [start,start+count). "
        "Payload must be exactly width bytes encoded as hex; crc is byte sum mod 256. "
        "Ignore out-of-range fragments. Mark an in-range seq corrupt if ANY of its "
        "fragments is invalid; keep its FIRST valid payload. Ignore invalid parity or any "
        "parity containing an out-of-range seq. A parity payload is the XOR of all its "
        "terms, including repeated terms (which cancel in pairs). Valid equations are "
        "consistent with the retained fragments. Recover every uniquely determined "
        "missing payload from the full system of XOR equations, even when no equation "
        "initially has one unknown. Return compact JSON {'message':uppercase concatenated "
        "hex or null if incomplete,'missing':sorted seqs,'corrupt':sorted seqs,"
        "'recovered':sorted newly determined seqs}."),
    "P15": ("Group-constrained scheduling with directional delays",
        "Input {jobs:[{start,end,value,group}],cooldown:int,delays:[[from_group,to_group,"
        "extra_delay]],requires:{group:[earlier_groups]},incompatible:[[group,group]],"
        "required:[group],exact_count:int}. Jobs occupy [start,end), start<end. Select "
        "exactly exact_count jobs, at most one per group. In chronological order each next "
        "job must start >= previous.end+cooldown+the directional delay (default 0). "
        "Every group's requires must already have been selected earlier. Incompatible groups "
        "cannot both appear, and all required groups must appear. Maximize signed total "
        "value and count distinct optimal job-index subsets mod 1000000007. Return compact "
        "JSON {'max':value_or_null,'ways':count}, impossible null,0. At most 8 groups."),
    "P16": ("Weighted CRC16 repair with protected bits",
        "Input {hex:bytes_as_hex,init:0..65535,target:0..65535,protected:[bit_offsets],"
        "penalties:[positive int per bit],limit:0..3}. CRC16-CCITT-FALSE with supplied init, "
        "polynomial 0x1021, MSB first, mask to 16 bits, no final XOR. Flip at most limit "
        "input bits (byte 0 MSB is bit 0), never protected bits, to obtain target. Minimize "
        "(sum of penalties,number of flips,sorted bit-offset list) lexicographically. "
        "Return compact JSON {'bits':offsets,'hex':uppercase_corrected_hex,'cost':penalty}, "
        "or all three null if impossible."),
    "P17": ("Dynamic tree paths and rerooted subtree sums",
        "Input {parent:[-1,p1,...],weights:[0,w1,...],operations:[...]}. parent[i]<i; "
        "weights[i] is signed cost of edge i--parent[i]. ['set',v,w] changes that edge "
        "for v>0. ['query',root,u,v,k,x] returns [LCA(u,v) under temporary root, "
        "signed sum of weights on path u..v,kth node on u..v (0-based, -1 if invalid),"
        "sum of weights of edges entirely within the subtree of x under temporary root]. "
        "The path and subtree use current weights. Return compact JSON query results."),
    "P18": ("Palindrome partitions with required and forbidden cuts",
        "Input {text:string,fees:[int per length],cut_fees:[int per interior position],"
        "min_parts:int,max_parts:int,required:[positions],forbidden:[positions]}. "
        "Partition entire Unicode text into nonempty palindromes. Interior cuts must include "
        "all required positions and exclude forbidden positions. Position p lies between "
        "text[p-1] and text[p]; cut_fees[p-1] is added for each cut, plus fees[len-1] "
        "for each piece. Minimize total signed cost, then number of pieces. Count distinct "
        "optimal cuts modulo 1000000007 and return lexicographically smallest cuts. Empty "
        "text has one zero-piece partition. Return compact JSON {'cost':cost_or_null,"
        "'pieces':count_or_null,'ways':count,'cuts':[positions]}; impossible null,null,0,[]."),
    "P19": ("Shell expansion with conditional assignments",
        "Input {line:string,vars:{ASCII_NAME:string}}. Spaces/tabs separate tokens outside "
        "quotes. Single quotes are literal. Double quotes and plain text allow backslash "
        "to escape the next character and parameter expansion. Adjacent quoted/plain parts "
        "join one token; empty quotes and empty expansions still create tokens. Dollar "
        "followed by {NAME} substitutes the current value or empty. Modifiers "
        ":-word, :+word, :=word inside the braces respectively use word when empty/missing, "
        "use word when nonempty (else empty), or assign and return word when empty/missing. "
        "Words allow nested expansions and backslash escapes; other characters including "
        "quotes/spaces are literal in words. Parse all branches for syntax but evaluate "
        "only selected branches. NAME matches [A-Za-z_][A-Za-z_0-9]*, nesting at most "
        "16 inside the outer expansion. Return compact JSON {'tokens':[...],'vars':final_map} "
        "or literal ERROR for malformed syntax. Assignments persist left to right."),
    "P20": ("Lazy rational expression language",
        "Input {expression:string,vars:{ASCII_NAME:[numerator,nonzero_denominator]}}. "
        "Parse nonnegative decimal integers, names, parentheses, unary +/-, postfix !, "
        "right-associative ^, *, /, integer-only %, +, -, comparisons < <= > >= == !=, "
        "&&, ||, and right-associative condition ? yes : no. Precedence high to low "
        "is postfix !, ^, unary, */%, +-, comparison (at most one), &&, ||, ?: . "
        "Function calls abs, floor, ceil take one argument; min,max,gcd,lcm take two. "
        "Use exact rational arithmetic; gcd/lcm/% require integers, factorial requires "
        "integer 0..12, exponent integer magnitude <=12. Comparisons and booleans return "
        "0 or 1. &&, || and ?: short-circuit evaluation; all branches must parse, and "
        "unknown variables/domain errors in unselected branches are ignored. Division "
        "by zero gives DIV0; syntax, arity, unknown variables or invalid domain gives "
        "ERROR. Return reduced integer or n/d with positive denominator."),
}


def _v4_random_input(task_id: str, rng: random.Random, slot: int) -> dict:
    public = slot < 0
    integer = rng.randint
    def ints(n, lo, hi):
        return [integer(lo, hi) for _ in range(n)]
    def word(n, alphabet):
        return "".join(rng.choice(alphabet) for _ in range(n))

    if task_id == "P01":
        n = integer(3, 7) if public else integer(20, 250)
        ops = []
        for i in range(10 if public else 180):
            kind = rng.choice(("rotate", "reverse", "set", "swap", "query", "query", "query"))
            if kind == "rotate":
                ops.append([kind, integer(-3*n, 3*n)])
            elif kind == "reverse":
                ops.append([kind])
            elif kind == "set":
                ops.append([kind, integer(0, n-1), integer(-1000, 1000)])
            elif kind == "swap":
                ops.append([kind, integer(0, n-1), integer(0, n-1)])
            else:
                ops.append([kind, integer(0, n-1), integer(1, n)])
        return {"numbers": ints(n, -1000, 1000), "operations": ops}
    if task_id == "P02":
        span = 15 if public else 10**rng.choice((2, 6, 15))
        def pair():
            return ints(2, -span, span)
        initial = [pair() for _ in range(4 if public else 35)]
        active = initial[:]
        events = []
        for _ in range(4 if public else 35):
            if active and rng.random() < .48:
                p = active.pop(rng.randrange(len(active)))
                events.append(["remove", *p[::-1]])
            else:
                p = rng.choice(active)[:] if active and rng.random() < .3 else pair()
                active.append(p)
                events.append(["add", *p])
        probes = []
        for _ in range(len(events)+1):
            probes.append([[*pair(), integer(1, 5), integer(-1, span*2+1)] for _ in range(2)])
        return {"segments": initial, "events": events, "probes": probes}
    if task_id == "P03":
        n = integer(4, 10) if public else integer(50, 350)
        alphabet = ["a", "A", "é", "e\u0301", "🙂", "", "ß", "SS"]
        a = [rng.choice(alphabet) for _ in range(n)]
        ops = []
        for _ in range(12 if public else 95):
            kind = rng.choice(("set", "reverse", "rotate", "top", "top"))
            l, r = sorted(ints(2, 0, n))
            if kind == "set":
                ops.append([kind, integer(0, n-1), rng.choice(alphabet)])
            elif kind == "reverse":
                ops.append([kind, l, r])
            elif kind == "rotate":
                ops.append([kind, l, r, integer(-n, n)])
            else:
                ops.append([kind, l, r, integer(-1, 8), integer(1, 5),
                            rng.choice(("first", "last"))])
        return {"tokens": a, "operations": ops}
    if task_id == "P04":
        h, w = (3, 4) if public else (integer(5, 8), integer(5, 8))
        cells = [(r, c) for r in range(h) for c in range(w)]
        grid = [[rng.choice("....##abcABC!X~+EO234") for _ in range(w)] for _ in range(h)]
        rng.shuffle(cells)
        for p in range(2):
            if rng.random() < .7:
                for r, c in cells[2*p:2*p+2]:
                    grid[r][c] = str(p)
        start, target = cells[-2:]
        grid[start[0]][start[1]] = rng.choice(".!a~+EO")
        grid[target[0]][target[1]] = rng.choice("..~+abc")
        return {"grid": ["".join(row) for row in grid], "start": start, "target": target,
                "capacity": integer(1, 3), "required_mask": rng.choice((0, 0, 1, 3, 7)),
                "end_switch": rng.choice((-1, 0, 1)), "min_charge": integer(0, 1)}
    if task_id == "P05":
        alphabet = rng.choice(("ab", "aab🙂", "abcé"))
        n = integer(2, 6) if public else integer(8, 24)
        a = word(n, alphabet)
        b = list(a)
        for _ in range(integer(2, n)):
            if len(b) > 1 and rng.random() < .5:
                i = rng.randrange(len(b)-1)
                b[i], b[i+1] = b[i+1], b[i]
            elif rng.random() < .5 and b:
                b.pop(rng.randrange(len(b)))
            else:
                b.insert(rng.randrange(len(b)+1), rng.choice(alphabet))
        return {"a": a, "b": "".join(b), "costs": ints(6, 1, 7), "max_swaps": integer(0, 3)}
    if task_id == "P06":
        n = integer(4, 10) if public else integer(16, 36)
        s = word(n, "()[]{}???#")
        return {"text": s, "budget": integer(0, n//2),
                "locked": [i for i, c in enumerate(s) if c in "()[]{}" and rng.random() < .3]}
    if task_id == "P07":
        n = integer(3, 6) if public else integer(8, 14)
        order = [f"v{i:02d}" for i in range(n)]
        rng.shuffle(order)
        edges = [[order[i], order[j]] for i in range(n) for j in range(i+1, n)
                 if rng.random() < .17]
        if edges and rng.random() < .5:
            edges.append(rng.choice(edges)[:])
        if slot % 7 == 0:
            edges.append([order[-1], order[0]])
            edges.append([order[0], order[-1]])
        windows = {}
        for i, name in enumerate(order):
            if slot % 3 == 0:
                windows[name] = sorted(ints(2, 0, n-1))
            else:
                windows[name] = [max(0, i-integer(0, 3)), min(n-1, i+integer(0, 3))]
        return {"vertices": sorted(order), "edges": edges, "windows": windows}
    if task_id == "P08":
        x = word(integer(2, 5), "ab🙂")
        y = word(integer(2, 5), "aab")
        s = rng.choice((x * integer(2, 7), x + x[::-1], (x + y + y[::-1] + x[::-1]) * 2,
                        word(integer(8, 35), "aabb🙂")))
        return {"text": s[:12 if public else 42], "depth": integer(0, 3)}
    if task_id == "P09":
        profiles = []
        for _ in range(2 if public else 4):
            bases = [-integer(2, 10) for _ in range(integer(1, 3))]
            allowed = [sorted(rng.sample(range(1-abs(b), abs(b)),
                                          integer(1, min(5, 2*abs(b)-1)))) for b in bases]
            profiles.append({"bases": bases, "allowed": allowed})
        number, factor = 0, 1
        profile = rng.choice(profiles)
        max_digits = integer(3, 12)
        for i in range(integer(1, min(max_digits, 3 if public else 10))):
            phase = i % len(profile["bases"])
            number += rng.choice(profile["allowed"][phase]) * factor
            factor *= profile["bases"][phase]
        if slot % 5 == 0:
            number += 1
        return {"number": number, "max_digits": max_digits, "profiles": profiles}
    if task_id == "P10":
        groups = [f"g{i}" for i in range(3 if public else 7)]
        coins = [[integer(1, 14), integer(1, 8), integer(-8, 9), integer(-8, 9),
                  rng.choice(groups)] for _ in range(5 if public else 18)]
        return {"coins": coins, "amount": integer(0, 35 if public else 100),
                "active": integer(0, len(groups))}
    if task_id == "P11":
        h, w = (2, 3) if public else (integer(2, 6), integer(2, 6))
        matrix = [ints(w, -5, 5) for _ in range(h)]
        actions, shapes = [], []
        for _ in range(12 if public else 55):
            kind = rng.choice(("cw", "ccw", "slide", "turn", "set", "add",
                               "sum", "min", "begin", "commit", "rollback"))
            if kind in ("cw", "ccw"):
                actions.append([kind])
                h, w = w, h
            elif kind == "begin":
                shapes.append((h, w))
                actions.append([kind])
            elif kind in ("commit", "rollback"):
                if shapes:
                    old = shapes.pop()
                    if kind == "rollback":
                        h, w = old
                    actions.append([kind])
            elif kind == "slide":
                actions.append([kind, integer(0, h-1), integer(-2*w, 2*w)])
            elif kind == "turn":
                z = integer(1, min(h, w))
                actions.append([kind, integer(0, h-z), integer(0, w-z), z])
            elif kind == "set":
                actions.append([kind, integer(0, h-1), integer(0, w-1), integer(-20, 20)])
            else:
                r0, r1 = sorted(ints(2, 0, h-1))
                c0, c1 = sorted(ints(2, 0, w-1))
                actions.append([kind, r0, c0, r1, c1] + ([integer(-8, 8)] if kind == "add" else []))
        return {"matrix": matrix, "actions": actions}
    if task_id == "P12":
        n = integer(4, 9) if public else integer(35, 200)
        ops = []
        for _ in range(12 if public else 90):
            kind = rng.choice(("set", "add", "query", "query"))
            l, r = sorted(rng.sample(range(n+1), 2))
            if kind == "set":
                ops.append([kind, integer(0, n-1), integer(-40, 40)])
            elif kind == "add":
                ops.append([kind, l, r, integer(-20, 20)])
            else:
                ops.append([kind, l, r, integer(1, r-l)])
        return {"numbers": ints(n, -30, 30), "operations": ops}
    if task_id == "P13":
        links = {"/a/x": "../b/y", "/b/y": "/c", "/c": "a/x",
                 "/a/z": "../b/../end", "/end": "done",
                 "/b/z": "./y/../z", "/self": "self"}
        paths = ("/a/x", "/a/z/../x", "../b/y", "/self", "/a/z", "./z", "/b/z", "/a/x/..")
        return {"links": links, "queries": [
            {"cwd": rng.choice(("/", "/a", "/a/sub", "/b")), "path": rng.choice(paths),
             "nofollow": bool(rng.getrandbits(1)), "limit": integer(0, 8)}
            for _ in range(4 if public else 12)]}
    if task_id == "P14":
        start, n, width = integer(-15, 15), (4 if public else integer(5, 12)), integer(1, 4)
        original = [bytes(ints(width, 0, 255)) for _ in range(n)]
        def encode(data):
            return {"payload": data.hex(), "crc": sum(data) % 256}
        fragments = []
        for i, data in enumerate(original):
            if rng.random() < .52:
                fragments.append({"seq": start+i, **encode(data)})
            if rng.random() < .26:
                fragments.append({"seq": start+i, "payload": "zz", "crc": 0})
        rng.shuffle(fragments)
        parity = []
        for _ in range(5 if public else n+3):
            ids = [rng.randrange(n) for _ in range(integer(1, 5))]
            value = 0
            for i in ids:
                value ^= int.from_bytes(original[i], "big")
            row = {"terms": [start+i for i in ids], **encode(value.to_bytes(width, "big"))}
            if rng.random() < .12:
                row["crc"] ^= 1
            parity.append(row)
        return {"start": start, "count": n, "width": width, "fragments": fragments, "parity": parity}
    if task_id == "P15":
        groups = [f"g{i}" for i in range(3 if public else 7)]
        jobs = []
        for _ in range(8 if public else 28):
            start = integer(0, 60)
            jobs.append({"start": start, "end": start+integer(1, 10),
                         "value": integer(-10, 25), "group": rng.choice(groups)})
        requires = {g: [p for p in groups[:i] if rng.random() < .15]
                    for i, g in enumerate(groups)}
        delays = [[a, b, integer(1, 5)] for a in groups for b in groups
                  if a != b and rng.random() < .14]
        incompatible = [[a, b] for i, a in enumerate(groups) for b in groups[i+1:]
                        if rng.random() < .12]
        cooldown = integer(0, 3)
        if slot % 3:
            chosen = rng.sample(groups, integer(1, min(4, len(groups))))
            for i, g in enumerate(chosen):
                requires[g] = [p for p in chosen[:i] if rng.random() < .5]
            incompatible = [pair for pair in incompatible if not set(pair).issubset(chosen)]
            for i, g in enumerate(chosen):
                start = 100 + 20*i
                jobs.append({"start": start, "end": start+1, "value": integer(-10, 25), "group": g})
            required, exact = rng.sample(chosen, integer(0, len(chosen))), len(chosen)
        else:
            required, exact = rng.sample(groups, integer(0, 2)), integer(0, len(groups))
        return {"jobs": jobs, "cooldown": cooldown, "delays": delays, "requires": requires,
                "incompatible": incompatible, "required": required, "exact_count": exact}
    if task_id == "P16":
        n = integer(2, 5) if public else integer(9, 24)
        raw = bytearray(ints(n, 0, 255))
        init = integer(0, 65535)
        protected = rng.sample(range(8*n), integer(0, n))
        limit = integer(0, 3)
        desired = raw[:]
        available = [i for i in range(8*n) if i not in protected]
        bits = rng.sample(available, integer(0, limit))
        for bit in bits:
            desired[bit//8] ^= 1 << (7-bit%8)
        crc = init
        for byte in desired:
            crc ^= byte << 8
            for _ in range(8):
                crc = ((crc << 1) ^ (0x1021 if crc & 0x8000 else 0)) & 65535
        if slot % 7 == 0:
            crc = integer(0, 65535)
        return {"hex": raw.hex(), "init": init, "target": crc, "protected": protected,
                "penalties": ints(8*n, 1, 15), "limit": limit}
    if task_id == "P17":
        n = integer(5, 12) if public else integer(100, 700)
        parent = [-1] + [rng.randrange(i) for i in range(1, n)]
        operations = []
        for _ in range(8 if public else 100):
            if rng.random() < .3:
                operations.append(["set", integer(1, n-1), integer(-50, 50)])
            else:
                operations.append(["query", *ints(3, 0, n-1), integer(-1, n), integer(0, n-1)])
        return {"parent": parent, "weights": [0] + ints(n-1, -30, 30), "operations": operations}
    if task_id == "P18":
        n = integer(4, 10) if public else integer(15, 38)
        s = word(n, "aab🙂")
        if slot % 3:
            sizes = []
            while sum(sizes) < n:
                sizes.append(integer(1, min(5, n-sum(sizes))))
            pieces = []
            for size in sizes:
                half = word((size+1)//2, "ab🙂")
                pieces.append(half + half[:size//2][::-1])
            s = "".join(pieces)
        n = len(s)
        if slot % 3:
            cuts, position = [], 0
            for size in sizes[:-1]:
                position += size
                cuts.append(position)
            required = rng.sample(cuts, integer(0, min(3, len(cuts))))
            allowed = [i for i in range(1, n) if i not in cuts]
            forbidden = rng.sample(allowed, integer(0, min(4, len(allowed))))
            min_parts, max_parts = integer(0, len(sizes)), integer(len(sizes), n)
        else:
            required = rng.sample(range(1, n), integer(0, min(3, n-1)))
            forbidden = rng.sample(range(1, n), integer(0, min(4, n-1)))
            min_parts, max_parts = integer(0, min(n, 4)), integer(min(n, 4), n)
        return {"text": s, "fees": ints(n, -8, 10), "cut_fees": ints(n-1, -5, 8),
                "min_parts": min_parts, "max_parts": max_parts,
                "required": required, "forbidden": forbidden}
    if task_id == "P19":
        d = chr(36) + "{"
        atoms = ["plain", "'x y'", '"a b"', "a\\ b", d+"X:=value}", d+"X}",
                 d+"Y:-"+d+"Z:=nested}}", d+"X:+"+d+"Q:=yes}}",
                 d+"M:-"+d+"X:+ok}}", "''", d+"Y}", d+"Z:=\\}}"]
        line = " ".join(rng.choice(atoms) for _ in range(5 if public else 14))
        if slot % 8 == 3:
            line += " " + d + "bad-name}"
        return {"line": line, "vars": {"X": rng.choice(("", "hi🙂")), "Y": "", "Z": ""}}
    if task_id == "P20":
        x, y = integer(0, 9), integer(0, 9)
        exprs = (f"x ? {x} + y : 1/0", f"0 && (1/0) || {x} > {y}",
                 f"{x} <= {y} ? abs(-x) : floor(y/2)",
                 f"x ? 0 ? 1/0 : {x}! : missing", f"gcd({x}, {y}) + lcm(x,y)",
                 f"1 || missing", f"0 ? bad(1) : {x}", f"-{x}^2 + {y}!",
                 f"x != y ? x % {y} : 1/0", f"({x} ? x/y : ceil(x)) + 1")
        return {"expression": rng.choice(exprs),
                "vars": {"x": [integer(-8, 8), integer(1, 4)], "y": [integer(-8, 8), 1]}}
    raise KeyError(task_id)


_SOLVERS.update({f"P{i:02d}": globals()[f"_v4_p{i:02d}"] for i in range(1, 21)})
