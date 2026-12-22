"""Programming v3 independent CPU oracles and adversarial contracts.

Checked-in trusted reference functions may execute on the host. No candidate,
untrusted source, provider, Docker, GPU or production store is accessed.
"""

from __future__ import annotations

from collections import Counter, deque
from fractions import Fraction
from itertools import combinations, permutations, product
import heapq
import inspect
import json
import random

import pytest

from backend.core.catalog import public_case
from benchmark import programming as p


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def solve(task_id, value):
    # Keep the independent v3 algorithm checks as regression coverage.
    return getattr(p, f"_v3_{task_id.lower()}")(encode(value))


@pytest.mark.parametrize("seed", [0, 42, 100, 2027, 99173])
def test_twenty_deterministic_expert_tasks_private_and_sandbox_only(seed):
    cases = p.generate(seed)
    assert cases == p.generate(seed)
    assert [case["id"] for case in cases] == [f"P{i:02d}" for i in range(1, 21)]
    for case in cases:
        assert case == p.generate(seed, _only=case["id"])[0]
        assert case["version"] == "4.0"
        assert case["difficulty"] == "expert"
        assert case["metadata"]["needs_docker"] is True
        assert case["metadata"]["hidden_test_count"] == 20
        assert len(case["_tests"]) == 20
        assert len({row["input"] for row in case["_tests"]}) == 20
        assert len(case["metadata"]["public_examples"]) == 2
        assert case["timeout"] == 600 and case["_memory_mb"] == 192
        assert "def solve(data: str) -> str" in case["prompt"]
        source = p.reference(case)
        assert source.startswith("def solve(data: str) -> str:")
        compile(source, case["id"], "exec")
        visible = public_case(case)
        assert "_tests" not in visible and "_memory_mb" not in visible
        assert all(row["input"] not in case["prompt"] for row in case["_tests"])
        assert all(len(row["input"]) < 90000 for row in case["_tests"])
        for row in case["metadata"]["public_examples"] + case["_tests"]:
            expected = row["output"] if "output" in row else row["expected"]
            assert p._SOLVERS[case["id"]](row["input"]) == expected


def test_references_are_standalone_and_do_not_depend_on_private_helpers():
    cases = p.generate(100)
    for case in cases:
        namespace = {}
        # This is source generated from checked-in trusted reference functions.
        exec(compile(p.reference(case), case["id"], "exec"), namespace)
        for row in case["metadata"]["public_examples"]:
            assert namespace["solve"](row["input"]) == row["output"]
    with pytest.raises(KeyError):
        p.generate(100, _only="P21")


def test_private_answer_diversity_and_mutated_outputs_do_not_pass():
    for seed in [0, 42, 100, 2027, 99173]:
        for case in p.generate(seed):
            answers = [row["expected"] for row in case["_tests"]]
            frequencies = Counter(answers)
            assert len(frequencies) >= 3, (case["id"], seed, frequencies)
            assert frequencies.most_common(1)[0][1] <= 12, (
                case["id"], seed, frequencies.most_common(3)
            )
            # A constant, empty JSON or v2-style unstructured answer fails.
            assert sum(answer == "[]" for answer in answers) <= 12
            assert sum(answer == "-1" for answer in answers) <= 12


def test_p01_weighted_swap_and_moment_matches_naive_simulation():
    rng = random.Random(3001)
    for _ in range(45):
        values = [rng.randint(-100, 100) for _ in range(17)]
        live = values[:]
        actions, expected = [], []
        for index in range(110):
            a, b = sorted(rng.sample(range(len(live)), 2))
            if index % 4 == 0:
                x = rng.randint(-1000, 1000)
                actions.append(["set", a, x])
                live[a] = x
            elif index % 4 == 1:
                actions.append(["swap", a, b])
                live[a], live[b] = live[b], live[a]
            else:
                actions.append(["query", a, b])
                terms = [(-1) ** i * abs(x) for i, x in enumerate(live[a:b+1])]
                expected.append([sum(terms) % 97,
                                 sum((i + 1) * x for i, x in enumerate(terms)) % 97])
        assert json.loads(solve("P01", {"numbers": values, "operations": actions})) == expected


def test_p02_union_rank_against_literal_integer_sets():
    rng = random.Random(3002)
    for _ in range(50):
        segments = [[rng.randint(-8, 8), rng.randint(-8, 8)] for _ in range(5)]
        live = [sorted(x) for x in segments]
        events = []
        ranks = [rng.randint(-2, 15)]
        expected = []

        def measure(rank):
            points = sorted({p for a, b in live for p in range(a, b + 1)})
            return [len(points), points[rank] if 0 <= rank < len(points) else None]

        expected.append(measure(ranks[0]))
        for _ in range(23):
            if live and rng.random() < .5:
                pair = live.pop(rng.randrange(len(live)))
                events.append(["remove", *pair[::-1]])
            else:
                pair = sorted([rng.randint(-8, 8), rng.randint(-8, 8)])
                live.append(pair)
                events.append(["add", *pair])
            ranks.append(rng.randint(-2, 25))
            expected.append(measure(ranks[-1]))
        assert json.loads(solve("P02", {"segments": segments, "events": events,
                                       "ranks": ranks})) == expected
    assert json.loads(solve("P02", {"segments": [[-10**18, 10**18]],
                                   "events": [], "ranks": [10**18]})) == [
        [2*10**18+1, 0]
    ]


def test_p03_mutable_local_frequency_ties_and_unicode():
    rng = random.Random(3003)
    alphabet = ["a", "b", "B", "🙂", "", "é"]
    for _ in range(35):
        initial = [rng.choice(alphabet) for _ in range(40)]
        live = initial[:]
        operations = []
        expected = []
        for _ in range(60):
            if rng.random() < .4:
                index, value = rng.randrange(40), rng.choice(alphabet)
                operations.append(["set", index, value])
                live[index] = value
            else:
                a, b = sorted((rng.randrange(41), rng.randrange(41)))
                k = rng.randint(-2, 7)
                operations.append(["top", a, b, k])
                window = live[a:b]
                freq = Counter(window)
                ranked = sorted(freq, key=lambda x: (-freq[x], window.index(x)))
                expected.append([[token, freq[token], window.index(token)]
                                 for token in ranked[:max(0, k)]])
        assert json.loads(solve("P03", {"tokens": initial,
                                       "operations": operations})) == expected


def test_p04_weighted_portal_switch_and_route_multiplicity():
    # Distinct sequences matter, even if they arrive at the same state.
    assert json.loads(solve("P04", {"grid": ["..", ".."], "start": [0, 0],
                                     "target": [1, 1], "required_mask": 0})) == {
        "cost": 2, "ways": 2
    }
    assert json.loads(solve("P04", {"grid": [".aA.", "!X.."], "start": [0, 0],
                                     "target": [0, 3], "required_mask": 1})) == {
        "cost": 3, "ways": 1
    }
    assert json.loads(solve("P04", {"grid": [".A", ".."], "start": [0, 0],
                                     "target": [0, 1], "required_mask": 0})) == {
        "cost": -1, "ways": 0
    }
    assert json.loads(solve("P04", {"grid": [".0#.", "##0."], "start": [0, 0],
                                     "target": [1, 3], "required_mask": 0})) == {
        "cost": 2, "ways": 1
    }


def test_p04_randomized_bellman_ford_state_oracle():
    rng = random.Random(3044)
    for _ in range(28):
        grid = [[rng.choice("...##abAB!X23") for _ in range(5)]
                for _ in range(4)]
        grid[0][0] = grid[-1][-1] = "."
        if rng.random() < .7:
            grid[1][1] = grid[2][3] = "0"
        payload = {"grid": ["".join(row) for row in grid],
                   "start": [0, 0], "target": [3, 4],
                   "required_mask": rng.randint(0, 3)}
        pairs = [(r, c) for r in range(4) for c in range(5)
                 if grid[r][c] == "0"]
        source = (0, 0, 0, 0)
        dist = {source: 0}

        def adjacent(state):
            r, c, keymask, switch = state
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < 4 and 0 <= nc < 5):
                    continue
                char = grid[nr][nc]
                if char == "#":
                    continue
                if char in "AB" and not keymask & (1 << "AB".index(char)):
                    continue
                if char == "X" and not switch:
                    continue
                newmask = keymask | (1 << "ab".index(char)) if char in "ab" else keymask
                newswitch = switch ^ (char == "!")
                cost = int(char) if char in "23" else 1
                if char == "0" and len(pairs) == 2:
                    nr, nc = pairs[1] if (nr, nc) == pairs[0] else pairs[0]
                yield (nr, nc, newmask, newswitch), cost

        while True:
            changed = False
            for state, total in list(dist.items()):
                for nxt, price in adjacent(state):
                    if total + price < dist.get(nxt, 10**18):
                        dist[nxt] = total + price
                        changed = True
            if not changed:
                break
        ways = {source: 1}
        for state in sorted(dist, key=lambda item: dist[item]):
            for nxt, price in adjacent(state):
                if dist.get(nxt) == dist[state] + price:
                    ways[nxt] = (ways.get(nxt, 0) + ways.get(state, 0)) % 1000000007
        goal = [state for state in dist
                if state[:2] == (3, 4) and
                state[2] & payload["required_mask"] == payload["required_mask"]]
        minimum = min((dist[state] for state in goal), default=None)
        expected = {"cost": -1 if minimum is None else minimum,
                    "ways": (sum(ways.get(state, 0) for state in goal
                                 if dist[state] == minimum) % 1000000007
                             if minimum is not None else 0)}
        assert json.loads(solve("P04", payload)) == expected


def test_p05_weighted_unrestricted_edit_against_shortest_edit_graph():
    rng = random.Random(3005)
    alphabet = "abc"
    for _ in range(35):
        source = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 3)))
        target = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 3)))
        ins, delete, substitute = (rng.randint(1, 4) for _ in range(3))
        costs = [ins, delete, substitute,
                 rng.randint((ins + delete + 1) // 2, 6)]
        queue = [(0, source)]
        distances = {source: 0}
        while queue:
            cost, state = heapq.heappop(queue)
            if cost != distances[state]:
                continue
            if state == target:
                break
            transitions = []
            for i in range(len(state) + 1):
                transitions.extend((state[:i] + char + state[i:], costs[0])
                                   for char in alphabet if len(state) < 5)
            for i in range(len(state)):
                transitions.append((state[:i] + state[i+1:], costs[1]))
                transitions.extend((state[:i] + char + state[i+1:], costs[2])
                                   for char in alphabet)
            for i in range(len(state) - 1):
                swapped = state[:i] + state[i+1] + state[i] + state[i+2:]
                transitions.append((swapped, costs[3]))
            for nxt, fee in transitions:
                if cost + fee < distances.get(nxt, 10**10):
                    distances[nxt] = cost + fee
                    heapq.heappush(queue, (cost + fee, nxt))
        assert int(solve("P05", {"a": source, "b": target, "costs": costs})) == distances[target]
    assert solve("P05", {"a": "ca", "b": "abc", "costs": [1, 1, 1, 1]}) == "2"


def test_p06_bracket_substitution_matches_exhaustive_languages():
    # Generate all valid mixed-bracket words up to length eight independently.
    balanced = {"": 0}
    for length in (2, 4, 6, 8):
        words = set()
        for prefix in range(0, length, 2):
            for opening, closing in (("(", ")"), ("[", "]"), ("{", "}")):
                for inside in (s for s in balanced if len(s) == prefix):
                    for suffix in (s for s in balanced if len(s) == length - prefix - 2):
                        words.add(opening + inside + closing + suffix)
        balanced.update({s: length for s in words})
    rng = random.Random(3006)
    for _ in range(30):
        text = "".join(rng.choice("([)]{}?x") for _ in range(8))
        budget = rng.randint(0, 3)
        hits = []
        for left in range(len(text)):
            for right in range(left + 2, len(text) + 1, 2):
                segment = text[left:right]
                if any(ch == "x" for ch in segment):
                    continue
                if any(sum(a != b and a != "?" for a, b in zip(segment, candidate))
                       <= budget for candidate in balanced if len(candidate) == right-left):
                    hits.append((right-left, left))
        largest = max((size for size, _ in hits), default=0)
        expected = {"length": largest,
                    "starts": [offset for size, offset in hits if size == largest]}
        assert json.loads(solve("P06", {"text": text, "budget": budget})) == expected


def test_p07_linear_extensions_verified_by_permutation_enumeration():
    rng = random.Random(3007)
    for _ in range(32):
        vertices = [f"v{i}" for i in range(rng.randint(0, 6))]
        edges = [(a, b) for a in vertices for b in vertices
                 if rng.random() < .12]
        payload = {"vertices": vertices, "edges": edges}
        valid = [perm for perm in permutations(vertices)
                 if all(perm.index(a) < perm.index(b) for a, b in edges)]
        answer = solve("P07", payload)
        if not valid:
            assert answer == "CYCLE"
            continue
        parsed = json.loads(answer)
        assert parsed["order"] == list(min(valid))
        assert parsed["unique"] == (len(valid) == 1)
        assert parsed["count"] == len(valid)
        layer = {v: 0 for v in vertices}
        for v in min(valid):
            for a, b in edges:
                if a == v:
                    layer[b] = max(layer[b], layer[v] + 1)
        expected_layers = [[v for v in vertices if layer[v] == k]
                           for k in range(max(layer.values(), default=-1) + 1)]
        assert parsed["layers"] == expected_layers


def test_p08_minimal_parse_tree_counts_not_merely_minimal_length():
    assert json.loads(solve("P08", {"text": ""})) == {"length": 0, "ways": 1}
    assert json.loads(solve("P08", {"text": "ab"})) == {"length": 2, "ways": 2}
    assert json.loads(solve("P08", {"text": "abc"})) == {"length": 3, "ways": 5}
    assert json.loads(solve("P08", {"text": "aaaaaa"}))["length"] == 4


def test_p09_periodic_negative_base_roundtrip():
    rng = random.Random(3009)
    digits = "0123456789ABCDEF"
    for _ in range(60):
        number = rng.randint(-10**45, 10**45)
        profiles = [[-rng.randint(2, 16) for _ in range(rng.randint(1, 6))]
                    for _ in range(5)]
        answers = json.loads(solve("P09", {"number": number, "profiles": profiles}))
        for profile, encoded in zip(profiles, answers):
            assert encoded == "0" or not encoded.startswith("0")
            reconstructed = 0
            place = 1
            for i, digit in enumerate(reversed(encoded)):
                assert digits.index(digit) < abs(profile[i % len(profile)])
                reconstructed += place * digits.index(digit)
                place *= profile[i % len(profile)]
            assert reconstructed == number


def test_p10_bounded_fee_lexicographic_optimum_by_exhaustive_vectors():
    rng = random.Random(3010)
    for _ in range(50):
        coins = [[rng.randint(1, 8), rng.randint(0, 3), rng.randint(-5, 5)]
                 for _ in range(rng.randint(0, 5))]
        amount = rng.randint(0, 20)
        solutions = []
        for counts in product(*(range(limit + 1) for _, limit, _ in coins)):
            if sum(count * value for count, (value, _, _) in zip(counts, coins)) == amount:
                solutions.append((sum(count * fee for count, (_, _, fee)
                                      in zip(counts, coins)), sum(counts)))
        best = min(solutions) if solutions else None
        expected = {"fee": best[0] if best else None,
                    "coins": best[1] if best else None,
                    "ways": solutions.count(best)}
        assert json.loads(solve("P10", {"coins": coins, "amount": amount})) == expected


def test_p11_matrix_orientation_interleaved_edits_and_queries():
    matrix = [[1, 2, 3], [4, 5, 6]]
    actions = [
        ["cw"], ["add", 0, 1, 2, 1, 10], ["sum", 0, 0, 2, 1],
        ["h"], ["min", 0, 0, 2, 1], ["set", 1, 1, -100],
        ["ccw"], ["sum", 0, 0, 1, 2],
    ]
    assert json.loads(solve("P11", {"matrix": matrix, "actions": actions})) == {
        "matrix": [[4, -100, 6], [11, 12, 13]],
        "answers": [51, 4, -54]
    }
    identity = [["cw"], ["cw"], ["cw"], ["cw"], ["h"], ["h"], ["v"], ["v"]]
    assert json.loads(solve("P11", {"matrix": matrix, "actions": identity})) == {
        "matrix": matrix, "answers": []
    }


def test_p12_mutating_exact_order_statistics_against_naive_lists():
    rng = random.Random(3012)
    for _ in range(35):
        initial = [rng.randint(-500, 500) for _ in range(22)]
        live = initial[:]
        operations = []
        expected = []
        for index in range(75):
            if index % 4 == 0:
                i, val = rng.randrange(22), rng.randint(-2000, 2000)
                live[i] = val
                operations.append(["set", i, val])
            else:
                left = rng.randrange(22)
                right = rng.randint(left + 1, 22)
                count = rng.randint(1, right - left)
                operations.append(["query", left, right, count])
                window = sorted(live[left:right])
                n = len(window)
                median = (Fraction(window[n // 2]) if n % 2 else
                          Fraction(window[n // 2 - 1] + window[n // 2], 2))
                expected.append([window[0], window[-1], window[count-1],
                                 str(median), sum(window[:count])])
        assert json.loads(solve("P12", {"numbers": initial,
                                       "operations": operations})) == expected


def test_p13_relative_symlink_paths_chains_and_cycles():
    cases = [
        ({"path": "/folder/link/next",
          "links": {"/folder/link": "../dest"}}, "/dest/next"),
        ({"path": "/folder/link/../next",
          "links": {"/folder/link": "sibling/child"}}, "/folder/sibling/next"),
        ({"path": "/x/done",
          "links": {"/x": "/y", "/y": "/x"}}, "LOOP"),
        ({"path": "../a/../../z",
          "links": {}}, "/z"),
        ({"path": "/go/deep",
          "links": {"/go": "../root/sub", "/root/sub": "../end"}}, "/end/deep"),
    ]
    for payload, expected in cases:
        assert solve("P13", payload) == expected


def test_p14_parity_cascade_crc_corruption_and_first_valid_copy():
    def fragment(seq, byte, bad=False):
        return {"seq": seq, "payload": f"{byte:02X}",
                "crc": (byte + (1 if bad else 0)) % 256}

    # Recover index 2 only after index 1 was restored by a later parity entry.
    payload = {
        "start": 0, "count": 3, "width": 1,
        "fragments": [fragment(1, 9, True), fragment(0, 1)],
        "parity": [fragment(2, 6), fragment(1, 3)],
    }
    payload["parity"][0] = {"first": 1, "span": 2, "payload": "06", "crc": 6}
    payload["parity"][1] = {"first": 0, "span": 2, "payload": "03", "crc": 3}
    assert json.loads(solve("P14", payload)) == {
        "message": "010204", "missing": [], "corrupt": [1], "recovered": [1, 2]
    }
    payload["parity"] = []
    assert json.loads(solve("P14", payload)) == {
        "message": None, "missing": [1, 2], "corrupt": [1], "recovered": []
    }


def test_p15_schedule_constraints_and_optimal_subset_count_by_brute_force():
    rng = random.Random(3015)
    for _ in range(42):
        groups = list("abcd")
        jobs = []
        for _ in range(rng.randint(0, 9)):
            begin = rng.randint(0, 14)
            jobs.append({"start": begin, "end": begin + rng.randint(1, 5),
                         "value": rng.randint(-8, 15), "group": rng.choice(groups)})
        cooldown = rng.randint(0, 2)
        conflict = [[a, b] for a, b in combinations(groups, 2)
                    if rng.random() < .28]
        required = rng.sample(groups, rng.randint(0, 2))
        count = rng.randint(0, 4)
        valid = []
        for mask in range(1 << len(jobs)):
            subset = [job for i, job in enumerate(jobs) if mask & (1 << i)]
            if len(subset) != count:
                continue
            if len({job["group"] for job in subset}) != len(subset):
                continue
            if not set(required).issubset({job["group"] for job in subset}):
                continue
            if any(a in {j["group"] for j in subset} and b in {j["group"] for j in subset}
                   for a, b in conflict):
                continue
            subset.sort(key=lambda j: j["start"])
            if any(b["start"] < a["end"] + cooldown
                   for a, b in zip(subset, subset[1:])):
                continue
            valid.append(sum(j["value"] for j in subset))
        maximum = max(valid) if valid else None
        assert json.loads(solve("P15", {
            "jobs": jobs, "cooldown": cooldown, "incompatible": conflict,
            "required": required, "exact_count": count,
        })) == {"max": maximum, "ways": valid.count(maximum)}


def test_p16_bit_repair_small_bruteforce_and_crc_invariance():
    def crc(raw, initial):
        reg = initial
        for byte in raw:
            reg ^= byte << 8
            for _ in range(8):
                reg = ((reg << 1) ^ (0x1021 if reg & 0x8000 else 0)) & 65535
        return reg

    rng = random.Random(3016)
    for _ in range(42):
        raw = bytes(rng.randrange(256) for _ in range(rng.randint(0, 3)))
        init = rng.randrange(65536)
        target = rng.randrange(65536) if rng.random() < .35 else crc(
            raw, init) ^ rng.randrange(65536)
        expected = None
        for size in range(3):
            candidates = []
            for bits in combinations(range(8 * len(raw)), size):
                changed = bytearray(raw)
                for bit in bits:
                    changed[bit // 8] ^= 1 << (7 - bit % 8)
                if crc(changed, init) == target:
                    candidates.append((list(bits), changed.hex().upper()))
            if candidates:
                expected = min(candidates)
                break
        answer = json.loads(solve("P16", {"hex": raw.hex(), "init": init,
                                         "target": target}))
        assert answer == ({"bits": expected[0], "hex": expected[1]}
                          if expected else {"bits": None, "hex": None})
    for row in p.generate(100, _only="P16")[0]["_tests"]:
        payload = json.loads(row["input"])
        output = json.loads(row["expected"])
        if output["bits"] is not None:
            assert crc(bytes.fromhex(output["hex"]), payload["init"]) == payload["target"]
            assert len(output["bits"]) <= payload["limit"]


def test_p17_weighted_path_rerooted_lca_and_kth_by_bfs():
    rng = random.Random(3017)
    for _ in range(31):
        n = rng.randint(2, 26)
        parent = [-1] + [rng.randrange(i) for i in range(1, n)]
        weights = [0] + [rng.randint(-20, 20) for _ in range(n-1)]
        graph = [[] for _ in range(n)]
        for v in range(1, n):
            graph[parent[v]].append((v, weights[v]))
            graph[v].append((parent[v], weights[v]))
        queries = [[rng.randrange(n), rng.randrange(n), rng.randrange(n),
                    rng.randint(0, n+2)] for _ in range(60)]
        expected = []
        for root, u, v, kth in queries:
            # Traverse from query-specific root to reconstruct ancestor chains.
            predecessors = {root: -1}
            queue = deque([root])
            while queue:
                node = queue.popleft()
                for nxt, _ in graph[node]:
                    if nxt not in predecessors:
                        predecessors[nxt] = node
                        queue.append(nxt)
            ancestors = set()
            node = u
            while node != -1:
                ancestors.add(node)
                node = predecessors[node]
            lca = v
            while lca not in ancestors:
                lca = predecessors[lca]
            predecessor = {u: None}
            queue = deque([u])
            while v not in predecessor:
                node = queue.popleft()
                for nxt, _ in graph[node]:
                    if nxt not in predecessor:
                        predecessor[nxt] = node
                        queue.append(nxt)
            route = [v]
            while route[-1] != u:
                route.append(predecessor[route[-1]])
            route.reverse()
            route_cost = sum(next(weight for nxt, weight in graph[a] if nxt == b)
                             for a, b in zip(route, route[1:]))
            expected.append([lca, route_cost, route[kth] if kth < len(route) else -1])
        assert json.loads(solve("P17", {"parent": parent, "weights": weights,
                                       "queries": queries})) == expected


def test_p18_palindrome_fee_exact_cardinality_count_and_lex_cuts():
    rng = random.Random(3018)
    for _ in range(60):
        text = "".join(rng.choice("ab🙂") for _ in range(rng.randint(0, 9)))
        fees = [rng.randint(-7, 8) for _ in text]
        min_parts = rng.randint(0, len(text))
        max_parts = rng.randint(min_parts, len(text))
        candidates = []
        if not text:
            candidates = [(0, 0, ())]
        else:
            for mask in range(1 << (len(text) - 1)):
                cuts = tuple(i+1 for i in range(len(text)-1) if mask >> i & 1)
                boundaries = [0, *cuts, len(text)]
                chunks = [text[a:b] for a, b in zip(boundaries, boundaries[1:])]
                if min_parts <= len(chunks) <= max_parts and all(
                        fragment == fragment[::-1] for fragment in chunks):
                    candidates.append((sum(fees[len(fragment)-1] for fragment in chunks),
                                       len(chunks), cuts))
        candidates = [x for x in candidates if min_parts <= x[1] <= max_parts]
        winner = min(candidates) if candidates else None
        assert json.loads(solve("P18", {
            "text": text, "fees": fees, "min_parts": min_parts,
            "max_parts": max_parts,
        })) == {
            "cost": winner[0] if winner else None,
            "pieces": winner[1] if winner else None,
            "ways": sum(x[:2] == winner[:2] for x in candidates) if winner else 0,
            "cuts": list(winner[2]) if winner else [],
        }


def test_p19_nested_parameter_expansion_quote_context_and_errors():
    token = "$" + "{"
    tests = [
        ({"line": "say " + token + "X:-fallback}",
          "vars": {"X": "hello world"}}, ["say", "hello world"]),
        ({"line": "say " + token + "X:-" + token + "Y:+active}fallback}",
          "vars": {"X": "", "Y": "nonempty"}}, ["say", "activefallback"]),
        ({"line": "'" + token + "X:+word}' " + token + "X:+word}",
          "vars": {"X": "yes"}}, [token + "X:+word}", "word"]),
        ({"line": 'a "' + token + "X:-" + token + "Y:-ok}}\"",
          "vars": {"X": ""}}, ["a", "ok"]),
    ]
    for payload, expected in tests:
        assert json.loads(solve("P19", payload)) == expected
    for invalid in (token + "BAD-NAME}", token + "X:-" + token + "Y}",
                    token + "X:+a", "'unclosed", "end\\"):
        assert solve("P19", {"line": invalid, "vars": {}}) == "ERROR"


def test_p20_functions_modulus_factorial_and_exact_precedence():
    examples = [
        ("-2^2+3!", {}, "2"),
        ("2^3^2", {}, "512"),
        ("gcd(54,24)+lcm(2,3)", {}, "12"),
        ("min(1/2,2/3)+max(-3,4)", {}, "9/2"),
        ("abs(-3)+floor(-5/2)+ceil(-5/2)", {}, "-2"),
        ("7%3+10%4", {}, "3"),
        ("x! + y", {"x": [3, 1], "y": [1, 2]}, "13/2"),
        ("x/y", {"x": [1, 2], "y": [2, 3]}, "3/4"),
        ("2^(1/2)", {}, "ERROR"),
        ("abs(1,2)", {}, "ERROR"),
        ("gcd(1/2,3)", {}, "ERROR"),
        ("13!", {}, "ERROR"),
        ("1%0", {}, "DIV0"),
        ("0^-1", {}, "DIV0"),
        ("x", {}, "ERROR"),
    ]
    for expression, variables, expected in examples:
        assert solve("P20", {"expression": expression, "vars": variables}) == expected


def test_grade_never_executes_untrusted_program_on_host(monkeypatch):
    case = p.generate(100, _only="P04")[0]
    called = []

    def fake_sandbox(source, tests, *, timeout, memory_mb):
        called.append((source, tests, timeout, memory_mb))
        return {"status": "graded", "passed": 15, "total": 20,
                "details": "sandbox fake"}

    monkeypatch.setattr(p, "run_python", fake_sandbox)
    candidate = "def solve(data): return '[]'"
    result = p.grade(case, candidate)
    assert result == {"score": 0.75, "status": "graded", "details": "sandbox fake"}
    source, tests, timeout, memory = called[0]
    assert source.startswith(candidate) and len(tests) == 20
    assert (timeout, memory) == (6, case["_memory_mb"])

