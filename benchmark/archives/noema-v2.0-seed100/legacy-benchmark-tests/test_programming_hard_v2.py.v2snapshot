"""Hard programming v2 contracts, trusted references and independent oracles.

Never execute candidate/model source on the host. The only executed solver
functions are checked-in trusted references; Docker is never invoked here.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import product
import json
import random

import pytest

from backend.core.catalog import public_case
from benchmark import programming as p


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def solve(task_id, obj):
    return p._SOLVERS[task_id](encode(obj))


@pytest.mark.parametrize("seed", (0, 1, 17, 100, 2026, -9))
def test_all_twenty_v2_are_deterministic_and_private(seed):
    cases = p.generate(seed)
    assert cases == p.generate(seed)
    assert [c["id"] for c in cases] == [f"P{i:02d}" for i in range(1, 21)]
    for case in cases:
        assert case["version"] == "2.0" and case["difficulty"] == "hard"
        assert case["metadata"]["needs_docker"] is True
        assert case["metadata"]["hidden_test_count"] == 12
        assert len(case["_tests"]) == 12
        assert len({row["input"] for row in case["_tests"]}) == 12
        assert len(case["metadata"]["public_examples"]) == 2
        assert case["timeout"] == 6 and case["_memory_mb"] == 192
        assert "def solve(data: str) -> str" in case["prompt"]
        source = p.reference(case)
        assert source.startswith("def solve(data: str) -> str:")
        compile(source, case["id"], "exec")  # Syntax only; never execute it.
        visible = public_case(case)
        assert "_tests" not in visible and "_memory_mb" not in visible
        assert all(row["input"] not in case["prompt"] for row in case["_tests"])
        for row in case["metadata"]["public_examples"] + case["_tests"]:
            assert solve(case["id"], json.loads(row["input"])) == row["output"] if "output" in row else (
                solve(case["id"], json.loads(row["input"])) == row["expected"]
            )


def test_case_input_diversity_no_public_oracle_leak_and_all_version_bumps():
    first = {c["id"]: c for c in p.generate(100)}
    other = {c["id"]: c for c in p.generate(2026)}
    for task_id, case in first.items():
        assert case["version"] != ("1.2" if task_id == "P04" else "1.0")
        assert [row["input"] for row in case["_tests"]] != [
            row["input"] for row in other[task_id]["_tests"]
        ]
        # New random inputs must actually test more than the old tiny
        # constant-output sets.
        outputs = {r["expected"] for r in case["_tests"]}
        assert len(outputs) >= 2, task_id


def test_all_twenty_resist_constant_answer_mutants_across_seeds():
    # This is a general anti-shortcut property, not one hardcoded output.
    # A solver returning the most frequent answer must fail at least 7/12
    # private checks in every one of 25 independently seeded suites.
    from collections import Counter

    for seed in range(25):
        for case in p.generate(seed):
            answer_counts = Counter(row["expected"] for row in case["_tests"])
            assert max(answer_counts.values()) <= 5, (
                seed, case["id"], answer_counts.most_common(3)
            )


def test_private_focused_generator_preserves_byte_exact_public_case():
    for seed in (0, 100, 2026):
        full = p.generate(seed)[3]
        focused = p.generate(seed, _only="P04")
        assert focused == [full]
    with pytest.raises(KeyError):
        p.generate(100, _only="UNKNOWN")


def test_private_inputs_are_meaningfully_stressful_but_bounded():
    cases = {case["id"]: case for case in p.generate(100)}
    assert max(len(row["input"]) for row in cases["P01"]["_tests"]) >= 20000
    assert max(len(row["input"]) for row in cases["P17"]["_tests"]) >= 4000
    assert max(len(json.loads(row["input"])["text"])
               for row in cases["P06"]["_tests"]) >= 100
    assert all(len(row["input"]) < 55000
               for case in cases.values() for row in case["_tests"])
    assert any(any(char in "234" for line in json.loads(row["input"])["grid"]
                   for char in line)
               for row in cases["P04"]["_tests"])
    assert any(any(char in "AB" for line in json.loads(row["input"])["grid"]
                   for char in line)
               for row in cases["P04"]["_tests"])


def test_p01_fenwick_updates_matches_independent_naive_ranges():
    rng = random.Random(172)
    numbers = [rng.randint(-1000, 1000) for _ in range(110)]
    mutable = numbers[:]
    actions, expected = [], []
    for i in range(210):
        if i % 3 == 0:
            idx = rng.randrange(len(mutable))
            value = rng.randint(-10**14, 10**14)
            actions.append(["set", idx, value])
            mutable[idx] = value
        else:
            a, b = sorted(rng.sample(range(len(mutable)), 2))
            actions.append(["query", a, b])
            expected.append(sum((1 if k % 2 == 0 else -1) * abs(x)
                                for k, x in enumerate(mutable[a:b + 1])) % 97)
    assert json.loads(solve("P01", {"numbers": numbers, "operations": actions})) == expected


def test_p02_interval_multiset_bruteforce_and_huge_coordinates():
    payload = {"segments": [[4, 2], [2, 4], [-10, 1]],
               "events": [["remove", 4, 2], ["add", 100, 104],
                          ["remove", 2, 4], ["add", -100, -90]]}
    live = [sorted(s) for s in payload["segments"]]
    expected = []
    for event in [None, *payload["events"]]:
        if event:
            _, a, b = event
            interval = sorted((a, b))
            if event[0] == "add":
                live.append(interval)
            else:
                live.remove(interval)
        expected.append(len({point for a, b in live for point in range(a, b + 1)}))
    assert json.loads(solve("P02", payload)) == expected
    assert json.loads(solve("P02", {"segments": [[-10**18, 10**18]],
                                   "events": []})) == [2 * 10**18 + 1]


def test_p03_window_rankings_have_local_ties_not_global_first_index():
    data = {"tokens": ["🙂", "x", "y", "y", "x", "🙂", "x", "y"],
            "queries": [[0, 8, 3], [2, 8, 3], [3, 3, 5], [1, 6, -1]]}
    expected = []
    for a, b, k in data["queries"]:
        window = data["tokens"][a:b]
        counts = Counter(window)
        expected.append(sorted(counts, key=lambda v: (-counts[v], window.index(v)))
                        [:max(0, k)])
    assert json.loads(solve("P03", data)) == expected


def independent_weighted_grid(payload):
    """Independent bounded Bellman-Ford relaxation over (cell, key-bitset)."""
    grid = payload["grid"]
    rows, cols = len(grid), len(grid[0]) if grid else 0
    start, target = tuple(payload["start"]), tuple(payload["target"])
    def valid(cell):
        r, c = cell
        return 0 <= r < rows and 0 <= c < cols and grid[r][c] != "#"
    if not valid(start) or not valid(target):
        return -1
    sr, sc = start
    if grid[sr][sc] in "AB":
        return -1
    key_mask = 1 << ("ab".index(grid[sr][sc])) if grid[sr][sc] in "ab" else 0
    initial = (*start, key_mask)
    distances = {initial: 0}
    # Monotone relaxation to a fixed point, algorithmically independent of
    # the heap-based reference and bounded by 4 states per cell.
    changed = True
    while changed:
        changed = False
        for (r, c, mask), cost in list(distances.items()):
            for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                nxt = (r + dr, c + dc)
                if not valid(nxt):
                    continue
                ch = grid[nxt[0]][nxt[1]]
                if ch in "AB" and not mask & (1 << "AB".index(ch)):
                    continue
                next_mask = mask | (1 << "ab".index(ch)) if ch in "ab" else mask
                score = cost + (int(ch) if ch in "234" else 1)
                state = (*nxt, next_mask)
                if score < distances.get(state, 10**18):
                    distances[state] = score
                    changed = True
    hits = [score for (r, c, _), score in distances.items()
            if (r, c) == target]
    return min(hits) if hits else -1


def test_p04_key_door_weights_and_independent_shortest_paths():
    examples = [
        ({"grid": [".aA."], "start": [0, 0], "target": [0, 3]}, 3),
        ({"grid": [".A."], "start": [0, 0], "target": [0, 2]}, -1),
        ({"grid": [".4.", "..."], "start": [0, 0], "target": [0, 2]}, 4),
        ({"grid": ["aB.", "b.."], "start": [0, 0], "target": [0, 2]}, 4),
    ]
    for payload, expected in examples:
        assert int(solve("P04", payload)) == expected
        assert independent_weighted_grid(payload) == expected
    negatives = 0
    examples_total = 0
    for seed in range(60):
        case = p.generate(seed)[3]
        for entry in case["_tests"]:
            payload = json.loads(entry["input"])
            independent = independent_weighted_grid(payload)
            assert int(entry["expected"]) == independent
            negatives += independent == -1
            examples_total += 1
    assert negatives / examples_total < .35


def test_p05_transpositions_and_p06_bruteforce_balanced_substrings():
    assert solve("P05", {"a": "ab", "b": "ba"}) == "1"
    assert solve("P05", {"a": "🙂é", "b": "é🙂"}) == "1"
    assert solve("P05", {"a": "abcd", "b": "badc"}) == "2"
    rng = random.Random(64)
    pairs = {")": "(", "]": "[", "}": "{"}
    def balanced(text):
        stack = []
        for ch in text:
            if ch in "([{":
                stack.append(ch)
            elif ch in pairs and stack and stack[-1] == pairs[ch]:
                stack.pop()
            else:
                return False
        return not stack
    for _ in range(45):
        text = "".join(rng.choice("()[]{}x") for _ in range(12))
        found = [(j-i, i) for i in range(len(text)) for j in range(i+1, len(text)+1)
                 if balanced(text[i:j])]
        longest = max([length for length, _ in found], default=0)
        starts = sorted(i for length, i in found if length == longest)
        assert json.loads(solve("P06", {"text": text})) == {
            "length": longest, "starts": starts
        }


def test_p07_topological_uniqueness_and_critical_layers():
    a = {"vertices": ["a", "b", "c", "d"],
         "edges": [["a", "b"], ["a", "c"], ["b", "d"], ["c", "d"]]}
    assert json.loads(solve("P07", a)) == {
        "order": ["a", "b", "c", "d"], "unique": False,
        "layers": [["a"], ["b", "c"], ["d"]],
    }
    assert solve("P07", {"vertices": ["x", "y"], "edges": [["x", "y"], ["y", "x"]]}) == "CYCLE"
    assert json.loads(solve("P07", {"vertices": [], "edges": []})) == {
        "order": [], "unique": True, "layers": [],
    }


def test_p08_repetition_grammar_bottom_up_independent_oracle():
    def brute(text):
        n = len(text)
        dp = [[0] * (n + 1) for _ in range(n + 1)]
        for length in range(1, n + 1):
            for left in range(n - length + 1):
                right = left + length
                candidate = length
                for mid in range(left + 1, right):
                    candidate = min(candidate, dp[left][mid] + dp[mid][right])
                for unit in range(1, length):
                    if length % unit == 0 and text[left:right] == text[left:left+unit] * (length // unit):
                        candidate = min(candidate, len(str(length // unit)) + 2 + dp[left][left+unit])
                dp[left][right] = candidate
        return dp[0][n]
    rng = random.Random(78)
    assert solve("P08", {"text": "a" * 20}) == "5"
    for _ in range(35):
        text = "".join(rng.choice("ab🙂") for _ in range(rng.randint(0, 17)))
        assert int(solve("P08", {"text": text})) == brute(text)


def test_p09_roundtrip_arbitrary_precision_and_canonical_digits():
    rng = random.Random(91)
    digits = "0123456789ABCDEF"
    for _ in range(60):
        number = rng.randint(-(10**38), 10**38)
        bases = [-2, -3, -7, -10, -16]
        outputs = json.loads(solve("P09", {"number": number, "bases": bases}))
        for base, encoded in zip(bases, outputs):
            assert encoded == "0" or not encoded.startswith("0")
            assert set(encoded).issubset(set(digits[:abs(base)]))
            value = 0
            for ch in encoded:
                value = value * base + digits.index(ch)
            assert value == number


def test_p10_bounded_coin_optimal_ways_bruteforce():
    rng = random.Random(610)
    for _ in range(55):
        denoms = rng.sample(range(1, 10), rng.randint(0, 5))
        coins = [[d, rng.randint(0, 4)] for d in denoms]
        amount = rng.randint(0, 25)
        solutions = [sum(counts)
                     for counts in product(*(range(limit+1) for _, limit in coins))
                     if sum(count*d for count, (d, _) in zip(counts, coins)) == amount]
        expected = {"min": min(solutions) if solutions else -1,
                    "ways": solutions.count(min(solutions)) if solutions else 0}
        assert json.loads(solve("P10", {"coins": coins, "amount": amount})) == expected


def test_p11_matrix_composition_and_p12_exact_sliding_medians():
    matrix = [[1, -2, 3], [4, 5, -6]]
    assert json.loads(solve("P11", {
        "matrix": matrix, "ops": ["cw"]*4, "queries": [[0, 0, 1, 2]]
    })) == {"matrix": matrix, "sums": [sum(map(sum, matrix))]}
    assert json.loads(solve("P11", {
        "matrix": matrix, "ops": ["h", "h", "v", "v"], "queries": []
    }))["matrix"] == matrix
    rng = random.Random(1200)
    for _ in range(40):
        nums = [rng.randint(-12, 12) for _ in range(rng.randint(1, 27))]
        width = rng.randint(1, len(nums))
        expect_max = []
        expect_median = []
        for i in range(len(nums) - width + 1):
            chunk = sorted(nums[i:i+width])
            expect_max.append(chunk[-1])
            med = Fraction(chunk[width//2]) if width % 2 else Fraction(chunk[width//2-1]+chunk[width//2], 2)
            expect_median.append(str(med))
        assert json.loads(solve("P12", {"numbers": nums, "window": width})) == {
            "maxima": expect_max, "medians": expect_median
        }


def test_p13_symlink_cycles_and_p14_first_valid_crc():
    assert solve("P13", {"path": "/link/../after", "links": {"/link": "/a/b"}}) == "/a/after"
    assert solve("P13", {"path": "/x", "links": {"/x": "/y", "/y": "/x"}}) == "LOOP"
    assert solve("P13", {"path": "../root/../ok", "links": {}}) == "/ok"
    data = {"start": 1, "count": 3,
            "fragments": [
                {"seq": 1, "payload": "bad", "crc": 0},
                {"seq": 1, "payload": "a", "crc": 97},
                {"seq": 1, "payload": "z", "crc": 122},
                {"seq": 3, "payload": "🙂", "crc": sum("🙂".encode()) % 256},
            ]}
    assert json.loads(solve("P14", data)) == {
        "message": None, "missing": [2], "corrupt": [1]
    }


def test_p15_group_cooldown_bruteforce_small_jobs():
    rng = random.Random(1515)
    for _ in range(35):
        jobs = []
        for i in range(rng.randint(0, 10)):
            start = rng.randint(-4, 20)
            jobs.append({"start": start, "end": start + rng.randint(1, 8),
                         "value": rng.randint(-15, 25),
                         "group": rng.choice(["a", "b", "c", "d"])})
        cooldown = rng.randint(0, 3)
        best = 0
        for mask in range(1 << len(jobs)):
            selected = sorted((job for i, job in enumerate(jobs) if mask & (1 << i)),
                              key=lambda j: j["start"])
            if len({job["group"] for job in selected}) != len(selected):
                continue
            if any(second["start"] < first["end"] + cooldown
                   for first, second in zip(selected, selected[1:])):
                continue
            best = max(best, sum(job["value"] for job in selected))
        assert int(solve("P15", {"jobs": jobs, "cooldown": cooldown})) == best


def test_p16_known_crc_vector_and_streaming_invariance():
    assert solve("P16", {"hex": "313233343536373839", "init": 65535}) == "29B1"
    bytes_data = b"NOEMA-v2-CRC-" * 10
    expected = solve("P16", {"hex": bytes_data.hex(), "init": 0x1D0F})
    first = int(solve("P16", {"hex": bytes_data[:25].hex(), "init": 0x1D0F}), 16)
    assert solve("P16", {"hex": bytes_data[25:].hex(), "init": first}) == expected


def test_p17_rerooted_lca_against_independent_bfs():
    from collections import deque
    rng = random.Random(1717)
    for _ in range(22):
        n = rng.randint(2, 35)
        parent = [-1] + [rng.randrange(i) for i in range(1, n)]
        edges = [[] for _ in parent]
        for v in range(1, n):
            edges[v].append(parent[v])
            edges[parent[v]].append(v)
        queries = [[rng.randrange(n) for _ in range(3)] for _ in range(40)]
        expected = []
        for root, u, v in queries:
            root_parent = {root: -1}
            queue = deque([root])
            while queue:
                x = queue.popleft()
                for y in edges[x]:
                    if y not in root_parent:
                        root_parent[y] = x
                        queue.append(y)
            ancestors = set()
            while u != -1:
                ancestors.add(u)
                u = root_parent[u]
            while v not in ancestors:
                v = root_parent[v]
            expected.append(v)
        assert json.loads(solve("P17", {"parent": parent, "queries": queries})) == expected


def test_p18_optimal_palindrome_partition_count_bruteforce():
    rng = random.Random(1818)
    for _ in range(50):
        text = "".join(rng.choice("ab🙂") for _ in range(rng.randint(0, 10)))
        if not text:
            expected = {"cuts": 0, "ways": 1}
        else:
            solutions = []
            for mask in range(1 << (len(text)-1)):
                cuts = [i+1 for i in range(len(text)-1) if mask & (1 << i)]
                partitions = [text[a:b] for a,b in zip([0,*cuts], [*cuts,len(text)])]
                if all(part == part[::-1] for part in partitions):
                    solutions.append(len(cuts))
            expected = {"cuts": min(solutions), "ways": solutions.count(min(solutions))}
        assert json.loads(solve("P18", {"text": text})) == expected


def test_p19_shell_lexer_quotes_and_errors_and_p20_power_precedence():
    variable = "$" + "{X}"
    assert json.loads(solve("P19", {
        "line": "echo '" + variable + "' \"" + variable + "\" " + variable,
        "vars": {"X": "a b"}
    })) == ["echo", variable, "a b", "a b"]
    assert solve("P19", {"line": "x\\", "vars": {}}) == "ERROR"
    assert solve("P19", {"line": "$" + "{BAD-NAME}", "vars": {}}) == "ERROR"
    assert solve("P20", {"expression": "-2^2"}) == "-4"
    assert solve("P20", {"expression": "2^3^2"}) == "512"
    assert solve("P20", {"expression": "2^-2"}) == "1/4"
    assert solve("P20", {"expression": "2^(1/2)"}) == "ERROR"
    assert solve("P20", {"expression": "0^-1"}) == "DIV0"
    assert solve("P20", {"expression": "1 / (2 - 2)"}) == "DIV0"


def test_grade_never_executes_candidate_on_host_and_keeps_sandbox_contract(monkeypatch):
    case = p.generate(100)[3]
    recorded = []

    def fake_docker_only(source, tests, *, timeout, memory_mb):
        recorded.append((source, tests, timeout, memory_mb))
        return {"status": "graded", "passed": 9, "total": 12,
                "details": "trusted fake sandbox response"}

    monkeypatch.setattr(p, "run_python", fake_docker_only)
    candidate = "untrusted model source must never be executed on host"
    graded = p.grade(case, candidate)
    assert graded == {"score": .75, "status": "graded",
                      "details": "trusted fake sandbox response"}
    assert len(recorded) == 1 and recorded[0] == (
        candidate, case["_tests"], case["timeout"], case["_memory_mb"]
    )
