"""NOEMA-100: twenty deterministic Python coding challenges.

Public prompts have example inputs and outputs. Private _tests stay inside
the evaluator. Each reference is self-contained Python 3.12 source.
"""

from __future__ import annotations

import inspect
import json
import random

from sandbox.runner import run_python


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
    """Exactly P01..P20 v2.0, reproducible with hidden/oracle isolation."""
    if not isinstance(seed, int):
        raise TypeError("seed must be int")
    if _only is not None and _only not in _V2_SPECS:
        raise KeyError(_only)
    output = []
    for index, (task_id, spec) in enumerate(_V2_SPECS.items(), start=1):
        if _only is not None and task_id != _only:
            continue  # Internal focused audit: skip unrelated trusted cases.
        title, instruction, difficulty, examples, fixtures = spec
        rng = random.Random(f"NOEMA-100|programming|{seed}|{task_id}")
        solver = _SOLVERS[task_id]
        example_rows = [
            {"input": _compact(payload), "output": solver(_compact(payload))}
            for payload in examples
        ]
        seen = {row["input"] for row in example_rows}
        tests = []
        for payload in fixtures:
            encoded = _compact(payload)
            if encoded in seen:
                continue
            seen.add(encoded)
            tests.append({"input": encoded, "expected": solver(encoded)})
        attempts = 0
        while len(tests) < 12:
            attempts += 1
            if attempts > 1000:
                raise RuntimeError(f"Insufficient unique hidden inputs for {task_id}")
            slot = len(tests) - len(fixtures)
            encoded = _compact(_v2_random_input(task_id, rng, slot))
            if encoded in seen:
                continue
            seen.add(encoded)
            tests.append({"input": encoded, "expected": solver(encoded)})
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
            "difficulty": difficulty,
            "version": "2.0",
            "seed": seed,
            "prompt": prompt,
            "max_tokens": 5200,
            "timeout": 6,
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
    result = run_python(
        response, case["_tests"], timeout=case.get("timeout", 3),
        memory_mb=case.get("_memory_mb", 128),
    )
    status = result["status"]
    passed, total = result["passed"], result["total"]
    return {
        "score": round(passed / total, 6) if status == "graded" and total else 0.0,
        "status": status,
        "details": result["details"],
    }
