"""NOEMA-100 v3.0: deterministic expert-grade compositional reasoning R01-R20.

Every private oracle is recomputed from the complete generated instance by an
exhaustive search, shortest-path algorithm, or exact integer/rational arithmetic.
Neither planted witnesses nor solver annotations are exported in public_case().
Expected model response: one valid JSON object with the sole key "answer".
"""
from __future__ import annotations

from collections import deque
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
import heapq
import json
import math
import random
from typing import Any

_CATEGORY = "reasoning"


def _rng(seed: int, index: int) -> random.Random:
    return random.Random(((seed & ((1 << 64) - 1)) * 0x9E3779B185EBCA87
                         + index * 0xD1B54A32D192ED03) & ((1 << 128) - 1))


def _make(index: int, seed: int, title: str, prompt: str, answer: Any,
          *, max_tokens: int = 1800, timeout: int = 120,
          complexity: dict | None = None) -> dict:
    return {
        "id": f"R{index:02d}", "title": title, "category": _CATEGORY,
        "difficulty": "expert", "version": "3.0", "seed": seed,
        "prompt": prompt + '\nReturn only valid JSON with the key "answer"; do not include explanation.',
        "max_tokens": max_tokens, "timeout": timeout,
        "metadata": {"domain": "reasoning", "requires_external_data": False,
                     "output_format": "json"},
        "_answer": answer,
        "_complexity": complexity or {},
    }


def _truth_value(kind: int, q: tuple[int, ...], bits: tuple[int, ...]) -> bool:
    a, b, c, d = (bool(bits[i]) for i in q)
    if kind == 0:
        return (a != b) and (c or not d)
    if kind == 1:
        return (a and not b) or (c != d)
    if kind == 2:
        return sum((a, b, c, d)) == 2
    if kind == 3:
        return (not a or b) and (c != d)
    return (a == b) != (c and not d)


def _truth_text(kind: int, values: list[str]) -> str:
    a, b, c, d = values
    return (
        f"(({a} XOR {b}) AND ({c} OR NOT {d}))",
        f"(({a} AND NOT {b}) OR ({c} XOR {d}))",
        f"(exactly two of {a},{b},{c},{d} are knights)",
        f"(({a} IMPLIES {b}) AND ({c} XOR {d}))",
        f"(({a} IFF {b}) XOR ({c} AND NOT {d}))",
    )[kind]


# Every v3 oracle computes the answer from the full generated puzzle; planted
# feasible witnesses only ensure that a deterministic instance is solvable.
def _r01(seed: int) -> dict:
    rng = _rng(seed, 101)
    nodes = "ABCDEFGHIJKL"
    planted = (0, 2, 4, 6, 9, 11)
    edges = {(a, b): (rng.randint(2, 7), rng.randint(0, 2),
                      int(i in (0, 2)), int(i in (1, 3)))
             for i, (a, b) in enumerate(zip(planted, planted[1:]))}
    for a in range(12):
        for b in range(a + 1, 12):
            if (a, b) not in edges and rng.random() < .67:
                edges[a, b] = (rng.randint(2, 9), rng.randint(0, 3),
                               rng.randrange(2), rng.randrange(2))
    budget = sum(a + b for a, b, _, _ in (edges[p] for p in zip(planted, planted[1:]))) + 9
    outgoing = {i: [] for i in range(12)}
    for (a, b), attributes in edges.items():
        outgoing[a].append((b, *attributes))

    @lru_cache(None)
    def solve(node: int, expense: int, reds: int, amber: int, marked: int,
              previous_red: int, seen_f: int) -> int:
        if node == 11:
            return int(reds == 2 and amber >= 2 and marked == 1)
        ways = 0
        for target, base, toll, red, yellow in outgoing[node]:
            new_red = reds + red
            new_marked = marked + int(target in (3, 6))
            extra = 2 * int(previous_red == red == 1)
            discount = int(bool(seen_f) and bool(yellow))
            new_expense = expense + base + toll + extra - discount
            if (new_expense <= budget and new_red <= 2
                    and new_marked <= 1):
                ways += solve(target, new_expense, new_red, min(2, amber + yellow),
                              new_marked, red, int(seen_f or target == 5))
        return ways
    answer = solve(0, 0, 0, 0, 0, 0, 0)
    assert answer >= 1
    prompt = (
        f"Directed ACYCLIC network A-L: count distinct A-to-L paths with total "
        f"cost at most {budget}, exactly two RED arcs, at least two AMBER arcs, "
        "and exactly ONE of the vertices D/G visited. Edge cost is base+toll, "
        "plus 2 on each RED arc immediately preceded by another RED arc, "
        "minus 1 on an AMBER arc if F has been visited strictly earlier "
        "(discount is per qualifying arc). All costs remain nonnegative. "
        "Every directed arc is listed (base,toll,red,amber):\n"
        + "\n".join(f"{nodes[a]}->{nodes[b]}: {base},{toll},{red},{amber}"
                    for (a, b), (base, toll, red, amber) in sorted(edges.items()))
        + "\nReport the exact integer count of admissible paths."
    )
    return _make(1, seed, "History-dependent constrained DAG path counting",
                 prompt, answer, complexity={"nodes": 12, "arcs": len(edges),
                                              "states": solve.cache_info().currsize,
                                              "history_constraints": 7})


def _r02(seed: int) -> dict:
    rng = _rng(seed, 102)
    people = "ABCDEFGHI"
    planted = tuple(rng.sample(people, 9))
    allowed = [tuple(sorted(p for p in people if p == planted[i] or rng.random() < .62))
               for i in range(9)]
    precedence = sorted(set((planted[a], planted[b])
                            for a, b in rng.sample(list(combinations(range(9), 2)), 5)))
    rivals = sorted(set(tuple(sorted((planted[a], planted[b])))
                        for a, b in rng.sample([(i, j) for i in range(9)
                                                for j in range(i + 2, 9)], 3)))
    trained = set(rng.sample(people, 4)) | {planted[2], planted[6]}
    junior = set(rng.sample(planted[:5], 3)) | set(rng.sample(planted[5:], 2))
    teams = {p: int(p in set(planted[:5:2]) | set(planted[5::2])) for p in people}
    teams[planted[4]] = 0
    teams[planted[5]] = 1
    prereq = {p: sum(1 << people.index(a) for a, b in precedence if b == p)
              for p in people}
    rival_pairs = {frozenset(pair) for pair in rivals}

    @lru_cache(None)
    def solve(mask: int, last: int) -> tuple[int, str]:
        shift = mask.bit_count()
        if shift == 9:
            return (1, "") if (mask & sum(1 << people.index(p) for p in junior)).bit_count() == 5 else (0, "")
        if shift == 5 and (mask & sum(1 << people.index(p) for p in junior)).bit_count() != 3:
            return 0, ""
        count, best = 0, None
        for i, person in enumerate(people):
            if mask >> i & 1 or person not in allowed[shift] or prereq[person] & ~mask:
                continue
            if last >= 0 and frozenset((person, people[last])) in rival_pairs:
                continue
            if shift in (2, 6) and person not in trained:
                continue
            if shift == 5 and teams[person] == teams[people[last]]:
                continue
            amount, suffix = solve(mask | (1 << i), i)
            if amount:
                count += amount
                option = person + suffix
                best = option if best is None else min(best, option)
        return count, best or ""

    count, first = solve(0, -1)
    assert count >= 1 and "".join(planted) >= first
    prompt = (
        "Assign A-I once each to ordered shifts 1..9. Each shift accepts only "
        "listed eligible workers. All precedence rules must hold, and rivals "
        "may never occupy consecutive shifts. Shifts 3 and 7 require a TRAINED "
        "worker. Exactly THREE JUNIOR workers must appear within shifts 1..5. "
        "The workers in shifts 5 and 6 must belong to DIFFERENT teams.\n"
        + "\n".join(f"Shift {i+1}: {''.join(row)}" for i, row in enumerate(allowed))
        + "\nPrecedence: " + ", ".join(f"{a}<{b}" for a, b in precedence)
        + "\nRival pairs: " + ", ".join("".join(pair) for pair in rivals)
        + "\nTrained: " + "".join(sorted(trained))
        + "\nJunior: " + "".join(sorted(junior))
        + "\nTeams (A-I in order, 0/1): " + "".join(str(teams[p]) for p in people)
        + "\nCount all valid schedules and the alphabetically earliest nine-letter "
        "schedule. Answer with fields count and first."
    )
    return _make(2, seed, "Staffing with interacting positions, teams and orders",
                 prompt, {"count": count, "first": first},
                 complexity={"candidates": math.factorial(9), "states": solve.cache_info().currsize,
                             "constraints": 7})


def _r03(seed: int) -> dict:
    rng = _rng(seed, 103)
    names = "ABCDEFGHIJKLM"
    witness = set(rng.sample("AB", 1) + rng.sample("CDEFG", 3) + rng.sample("HIJKLM", 2))
    members = sorted(names.index(p) for p in witness)
    forced = {tuple(sorted((members[i], members[i + 1]))) for i in range(len(members) - 1)}
    candidates = [(a, b) for a in range(13) for b in range(a + 1, 13)
                  if names[a] in witness or names[b] in witness]
    edges = sorted(forced | set(rng.sample([e for e in candidates if e not in forced], 20)))
    weights = [rng.randint(2, 16) for _ in names]
    feasible = []
    considered = 0
    for bits in range(1 << 13):
        if (bits & 3).bit_count() != 1 or (bits & (63 << 7)).bit_count() > 4:
            continue
        if (bits & (31 << 2)).bit_count() < 2:
            continue
        if any(not (bits >> a & 1 or bits >> b & 1) for a, b in edges):
            continue
        considered += 1
        selected = [i for i in range(13) if bits >> i & 1]
        reached = {selected[0]}
        while True:
            grown = reached | {b for a, b in edges if a in reached and b in selected}
            grown |= {a for a, b in edges if b in reached and a in selected}
            if grown == reached:
                break
            reached = grown
        if len(reached) == len(selected):
            feasible.append((sum(weights[i] for i in selected), len(selected),
                             "".join(names[i] for i in selected)))
    assert feasible
    cheapest = min(feasible)
    prompt = (
        "Choose sensors on some vertices A-M of an undirected graph. Every "
        "listed edge must have at least ONE sensor endpoint. Sensors must ALSO "
        "form a CONNECTED induced subgraph, using only listed edges between "
        "selected sensor vertices. Exactly one of A/B may have a sensor; at most "
        "four of H-M may; at least two of C-G must. Cost for each vertex A-M: "
        + ", ".join(map(str, weights)) + ". Edges:\n"
        + ", ".join(names[a] + names[b] for a, b in edges)
        + "\nMinimize total sensor cost; break ties by FEWEST sensors, then "
        "alphabetically ordered sensor string. Return ONLY that letter string."
    )
    return _make(3, seed, "Connected weighted vertex cover with quotas", prompt,
                 cheapest[2], complexity={"subsets": 1 << 13, "arcs": len(edges),
                                         "coverage_feasible": considered,
                                         "connectivity_required": True})


def _r04(seed: int) -> dict:
    rng = _rng(seed, 104)
    times = rng.sample(range(2, 32), 7)
    trained = {0, 2, 4}
    friction = rng.randint(2, 5)
    repeat_penalty = rng.randint(1, 4)
    initial = ((1 << 7) - 1, 0, 0, 0)
    frontier = [(0, initial)]
    distance = {initial: 0}
    answer = None
    while frontier:
        cost, state = heapq.heappop(frontier)
        if distance[state] != cost:
            continue
        mask, side, returns, visited = state
        if mask == 0 and side == 1:
            answer = cost
            break
        choices = [i for i in range(7) if bool(mask & (1 << i)) == (side == 0)]
        for size in (1, 2):
            for group in combinations(choices, size):
                if not trained.intersection(group) or (0 in group and 3 in group):
                    continue
                nr = returns + (side == 1)
                if nr > 6:
                    continue
                newmask = mask
                for person in group:
                    newmask ^= 1 << person
                extra = sum(bool(visited & (1 << i)) for i in group) * repeat_penalty
                nc = cost + max(times[i] for i in group) + friction * (side == 1) + extra
                target = (newmask, 1 - side, nr,
                          visited | sum(1 << i for i in group))
                if nc < distance.get(target, 10 ** 18):
                    distance[target] = nc
                    heapq.heappush(frontier, (nc, target))
    assert answer is not None
    prompt = (
        "Seven people A-G and one flashlight begin on the LEFT of a bridge. "
        "Move one or two people per trip with the flashlight, ending all on "
        "the RIGHT. Every trip MUST contain at least one trained person from "
        "A,C,E. People A and D may NEVER cross together. Base trip duration "
        "is the SLOWEST person's time. Every right-to-left trip adds "
        f"{friction} minutes. In addition, EACH participant who has already "
        "crossed this bridge at least ONCE in any earlier trip incurs an "
        f"additional {repeat_penalty} minutes ON THIS TRIP; sum this penalty "
        "over participants. At most SIX right-to-left trips. Individual base "
        "times A-G: " + ", ".join(map(str, times))
        + ". Find the minimum total elapsed minutes."
    )
    return _make(4, seed, "Bridge crossing with lifetime traveler fatigue", prompt,
                 answer, complexity={"hikers": 7, "history_mask": 1 << 7,
                                     "relaxed_states": len(distance), "constraints": 5})


def _r05(seed: int) -> dict:
    rng = _rng(seed, 105)
    while True:
        witness = str(rng.randint(1_000_000_000, 9_999_999_999))
        if (witness.count("7") == 2
                and all(a != b for a, b in zip(witness, witness[1:]))
                and ((int(witness[-1]) % 2 == 0) != (witness[-1] in "05"))):
            break
    residue = int(witness) % 77
    digit_sum = sum(map(int, witness)) % 5
    alternating = sum((-1) ** i * int(d) for i, d in enumerate(witness)) % 3

    @lru_cache(None)
    def count(pos: int, mod: int, digitsum: int, alt: int,
              sevens: int, prev: int) -> int:
        if pos == 10:
            return int(mod == residue and digitsum == digit_sum
                       and alt == alternating and sevens == 2)
        total = 0
        for digit in range(1 if pos == 0 else 0, 10):
            if digit == prev or sevens + (digit == 7) > 2:
                continue
            if pos == 9 and ((digit % 2 == 0) == (digit in (0, 5))):
                continue
            total += count(pos + 1, (10 * mod + digit) % 77,
                           (digitsum + digit) % 5,
                           (alt + (digit if pos % 2 == 0 else -digit)) % 3,
                           sevens + (digit == 7), digit)
        return total

    total = count(0, 0, 0, 0, 0, -1)
    assert total >= 1
    prefix, state = "", (0, 0, 0, 0, 0, -1)
    for pos in range(10):
        _, mod, ds, alt, sevens, prev = state
        for digit in range(1 if pos == 0 else 0, 10):
            if digit == prev or sevens + (digit == 7) > 2:
                continue
            if pos == 9 and ((digit % 2 == 0) == (digit in (0, 5))):
                continue
            next_state = (pos + 1, (10 * mod + digit) % 77, (ds + digit) % 5,
                          (alt + (digit if pos % 2 == 0 else -digit)) % 3,
                          sevens + (digit == 7), digit)
            if count(*next_state):
                prefix += str(digit)
                state = next_state
                break
        else:
            raise AssertionError("Lost digit-DP witness")
    prompt = (
        "Among all TEN-DIGIT decimal integers (first digit not zero), count "
        "those meeting ALL constraints: x mod 7 = "
        f"{residue % 7}; x mod 11 = {residue % 11}; sum of its ten digits "
        f"mod 5 = {digit_sum}; alternating digit sum (d1-d2+d3-d4+...-d10) "
        f"mod 3 = {alternating}; exactly TWO digits equal 7; no equal adjacent "
        "digits; and EXACTLY ONE of 'x is even' and 'x is divisible by 5' "
        "holds. Report the exact count and smallest qualifying integer, "
        "with fields count and smallest."
    )
    return _make(5, seed, "Ten-digit automaton with CRT and alternating checks",
                 prompt, {"count": total, "smallest": int(prefix)},
                 complexity={"candidate_integers": 9_000_000_000,
                             "digit_dp_states": count.cache_info().currsize,
                             "constraints": 7})


def _v3_causal(exogenous: dict[str, int], interventions: dict[str, int]) -> dict[str, int]:
    value = dict(exogenous)
    equations = (
        ("A", lambda s: s["U"] ^ s["V"]),
        ("B", lambda s: (s["A"] & s["W"]) ^ s["T"]),
        ("C", lambda s: s["B"] ^ s["V"] ^ s["S"]),
        ("D", lambda s: (s["C"] | (1 - s["U"])) & (s["W"] ^ s["T"])),
        ("E", lambda s: s["D"] ^ s["A"] ^ s["T"]),
        ("F", lambda s: (s["E"] & s["C"]) | (s["B"] & (1 - s["W"]))),
        ("G", lambda s: s["F"] ^ s["D"] ^ s["V"]),
        ("H", lambda s: (s["G"] & s["E"]) ^ s["B"]),
        ("I", lambda s: (s["H"] | s["S"]) ^ s["C"]),
        ("J", lambda s: (s["I"] & s["G"]) ^ (s["E"] & s["T"])),
        ("K", lambda s: s["J"] ^ s["I"] ^ s["U"]),
    )
    value.update(interventions)
    for name, calculate in equations:
        if name not in interventions:
            value[name] = calculate(value)
    return value


def _r06(seed: int) -> dict:
    rng = _rng(seed, 106)
    planted_exo = {key: rng.randint(0, 1) for key in "UVWTS"}
    factual = _v3_causal(planted_exo, {})
    observed_keys = rng.sample(list("CDEGHI"), 3)
    observations = {key: factual[key] for key in observed_keys}
    compatible = []
    for exo in product((0, 1), repeat=5):
        exogenous = dict(zip("UVWTS", exo))
        base = _v3_causal(exogenous, {})
        if all(base[k] == v for k, v in observations.items()):
            compatible.append((base, exogenous))
    assert compatible
    do1 = {"B": rng.randrange(2), "F": rng.randrange(2)}
    do2 = {"A": rng.randrange(2), "D": rng.randrange(2)}
    do3 = {"C": rng.randrange(2), "E": rng.randrange(2)}
    count_j = count_k = changes = 0
    for original, exo in compatible:
        w1 = _v3_causal(exo, do1)
        w2 = _v3_causal(exo, do2)
        w3 = _v3_causal(exo, do3)
        count_j += w1["J"]
        count_k += w2["K"]
        changes += (w1["J"] != original["J"]) and w3["K"] == 1
    def as_fraction(a: int) -> str:
        p = Fraction(a, len(compatible))
        return f"{p.numerator}/{p.denominator}"
    outcome = {"worlds": len(compatible), "p_j_do_bf": as_fraction(count_j),
               "p_k_do_ad": as_fraction(count_k), "joint_switchers": changes}
    prompt = (
        "Structural CAUSAL model with UNKNOWN exogenous binary bits U,V,W,T,S, "
        "all 32 configurations equiprobable. Every variable is binary; XOR, "
        "AND, OR, NOT have standard Boolean meaning. Compute variables A-K "
        "in the listed acyclic order:\n"
        "A=U XOR V; B=(A AND W) XOR T; C=B XOR V XOR S; "
        "D=(C OR NOT U) AND (W XOR T); E=D XOR A XOR T; "
        "F=(E AND C) OR (B AND NOT W); G=F XOR D XOR V; "
        "H=(G AND E) XOR B; I=(H OR S) XOR C; "
        "J=(I AND G) XOR (E AND T); K=J XOR I XOR U.\n"
        "Factual observations: "
        + ", ".join(f"{k}={v}" for k, v in sorted(observations.items()))
        + ". Condition the uniform distribution on all exogenous configurations "
        "consistent with EVERY factual observation. For each compatible "
        "configuration, independently evaluate interventions by REPLACING "
        "exactly the named equations and recalculating downstream variables: "
        + "do(B=" + str(do1["B"]) + ",F=" + str(do1["F"]) + "), "
        + "do(A=" + str(do2["A"]) + ",D=" + str(do2["D"]) + "), "
        + "do(C=" + str(do3["C"]) + ",E=" + str(do3["E"]) + "). "
        "Report worlds=number of compatible factual exogenous configurations; "
        "p_j_do_bf=conditional probability of J=1 under the FIRST intervention; "
        "p_k_do_ad=conditional probability of K=1 under SECOND intervention; "
        "joint_switchers=number of compatible configurations where J changes "
        "from its FACTUAL value under FIRST intervention AND K=1 under THIRD "
        "intervention. Probability fields MUST be reduced strings p/q (even /1). "
        "Answer with fields worlds, p_j_do_bf, p_k_do_ad, joint_switchers."
    )
    return _make(6, seed, "Abductive counterfactual probabilities across worlds",
                 prompt, outcome, complexity={"exogenous_worlds": 32, "structural_equations": 11,
                                              "interventions": 3, "filtered_worlds": len(compatible)})


def _v3_truth(kind: int, ids: tuple[int, ...], bits: tuple[int, ...]) -> bool:
    if kind < 5:
        return _truth_value(kind, ids, bits)
    if kind == 5:
        return sum(bits[i] for i in ids) >= 4
    return sum(bits[i] for i in ids) == 3


def _r07(seed: int) -> dict:
    rng = _rng(seed, 107)
    names = "PQRSTUVWXYZ"
    planted = tuple(rng.randint(0, 1) for _ in names)
    rules = []
    for i in range(len(names)):
        kind = rng.randrange(7)
        ids = tuple(rng.sample(range(len(names)), 4 if kind < 5 else 6))
        negate = _v3_truth(kind, ids, planted) != bool(planted[i])
        rules.append((kind, ids, negate))
    valid = []
    for bits in product((0, 1), repeat=len(names)):
        if all((_v3_truth(kind, ids, bits) != negate) == bool(bits[i])
               for i, (kind, ids, negate) in enumerate(rules)):
            valid.append("".join(map(str, bits)))
    assert valid
    sentences = []
    for i, (kind, ids, neg) in enumerate(rules):
        if kind < 5:
            statement = _truth_text(kind, [names[j] for j in ids])
        elif kind == 5:
            statement = "at least FOUR of " + ",".join(names[j] for j in ids) + " are knights"
        else:
            statement = "exactly THREE of " + ",".join(names[j] for j in ids) + " are knights"
        sentences.append(f"{names[i]} says: {'NOT (' if neg else '('}{statement})")
    prompt = (
        "Eleven people P,Q,R,S,T,U,V,W,X,Y,Z are knights (truthful) or knaves "
        "(liars). Every statement below must have the same Boolean truth value "
        "as its SPEAKER'S knight status, including when a statement refers "
        "to its own speaker. All logical atoms concern being a knight; "
        "XOR=exactly one true, IFF=equal truth values, IMPLIES=(NOT A) OR B. "
        "The outer NOT, if present, negates the WHOLE parenthesized statement:\n"
        + "\n".join(sentences)
        + "\nCount all simultaneously consistent eleven-bit knight assignments "
        "(P..Z order, 1=knight); find the lexicographically first, and MAXIMUM "
        "possible number of knights. Answer fields count, first, max_knights."
    )
    return _make(7, seed, "Self-referential knight logic with cardinal quantifiers",
                 prompt, {"count": len(valid), "first": min(valid),
                          "max_knights": max(v.count("1") for v in valid)},
                 complexity={"assignments": 1 << 11, "statements": 11,
                             "global_quantifiers": sum(k >= 5 for k, _, _ in rules)})


def _r08(seed: int) -> dict:
    rng = _rng(seed, 108)
    original = [rng.randrange(7) for _ in range(25)]
    board = original[:]
    rounds = rng.randint(27, 34)
    best_checksum, best_round = -1, -1
    for t in range(1, rounds + 1):
        old = board[:]
        global_even = int(sum(old) % 2 == 0)
        new = []
        for r in range(5):
            for c in range(5):
                def at(dr: int, dc: int) -> int:
                    return old[((r + dr) % 5) * 5 + ((c + dc) % 5)]
                if t % 3 == 1:
                    candidate = at(-1, 0) + 2 * at(0, 0) + at(0, 1) * at(1, 0)
                elif t % 3 == 2:
                    candidate = 2 * at(-1, -1) + at(1, 1) + at(0, -1) * at(0, 1)
                else:
                    candidate = at(-1, 1) * at(1, -1) + 3 * at(0, 0) + at(1, 0)
                shock = int(global_even and (r + 2 * c + t) % 4 == 0)
                new.append((candidate + shock + (t % 7)) % 7)
        board = new
        checksum = sum((i + 1) * v for i, v in enumerate(board))
        if checksum > best_checksum:
            best_checksum, best_round = checksum, t
    prompt = (
        "A 5x5 TOROIDAL board (rows/columns 0..4, all indexes wrap mod 5) "
        "contains digits 0..6. All 25 cells update SIMULTANEOUSLY each round "
        "from OLD values. Define old[r,c] with toroidal indexing. t starts at "
        "ONE. If t mod 3=1: candidate=old[r-1,c]+2*old[r,c]+old[r,c+1]*old[r+1,c]. "
        "If t mod 3=2: candidate=2*old[r-1,c-1]+old[r+1,c+1]+"
        "old[r,c-1]*old[r,c+1]. If t mod 3=0: candidate="
        "old[r-1,c+1]*old[r+1,c-1]+3*old[r,c]+old[r+1,c]. "
        "Define global_even=1 if SUM OF ALL OLD 25 cells is even, else 0. "
        "shock=1 iff global_even=1 AND (r+2*c+t) mod 4=0. "
        "new[r,c]=(candidate+shock+(t mod 7)) mod 7. Initial 25-digit "
        "row-major board: " + "".join(map(str, original))
        + f". Execute exactly {rounds} rounds. Report final=25-digit final "
        "board in row-major order; checksum=SUM((i+1)*final[i]) for 0-based "
        "i=0..24; peak_round=EARLIEST round (1..N) having the MAXIMUM "
        "weighted checksum among all rounds 1..N. Answer fields final, "
        "checksum, peak_round."
    )
    return _make(8, seed, "Toroidal automaton with global state feedback", prompt,
                 {"final": "".join(map(str, board)),
                  "checksum": sum((i + 1) * v for i, v in enumerate(board)),
                  "peak_round": best_round},
                 complexity={"cells": 25, "rounds": rounds, "updates": 25 * rounds,
                             "nonlocal_feedback": True})


def _r09(seed: int) -> dict:
    rng = _rng(seed, 109)
    nodes = "ABCDEFGHIJK"
    planted = (0, 2, 4, 6, 10)
    edges = {(a, b): (rng.randint(2, 8), int(i in (0, 2)),
                      int(i == 1), rng.randrange(2))
             for i, (a, b) in enumerate(zip(planted, planted[1:]))}
    for u in range(11):
        for v in range(11):
            if u == v or (u, v) in edges:
                continue
            if rng.random() < (.70 if u < v else .18):
                edges[u, v] = (rng.randint(1, 10), rng.randrange(2),
                               rng.randrange(2), rng.randrange(2))
    outgoing = {i: [] for i in range(11)}
    for (a, b), attrs in edges.items():
        outgoing[a].append((b, *attrs))
    winners = []
    explored = 0

    def visit(node: int, mask: int, path: str, cost: int,
              blue: int, amber: int, special: int, last_blue: int) -> None:
        nonlocal explored
        explored += 1
        if node == 10:
            if blue == 2 and amber >= 1 and special == 1:
                winners.append((cost, path))
            return
        if len(path) == 9:
            return
        for target, base, is_blue, is_amber, phase in outgoing[node]:
            if mask >> target & 1 or blue + is_blue > 2:
                continue
            new_special = special + (target in (2, 5))
            if new_special > 1:
                continue
            increment = base + 2 * (cost % 2 == phase) + 3 * (last_blue == is_blue == 1)
            visit(target, mask | (1 << target), path + nodes[target],
                  cost + increment, blue + is_blue, amber + is_amber,
                  new_special, is_blue)
    visit(0, 1, "A", 0, 0, 0, 0, 0)
    assert winners
    best_cost = min(cost for cost, path in winners)
    paths = sorted(path for cost, path in winners if cost == best_cost)
    prompt = (
        "Directed network A-K with potentially CYCLIC arcs. Find SIMPLE "
        "paths from A to K (no repeated vertex), at most EIGHT edges, exactly "
        "TWO blue arcs, at least ONE amber arc, and exactly ONE of C and F visited. "
        "For each edge, its actual cost = base + 2 if CURRENT accumulated "
        "cost BEFORE traversing it has parity equal to edge phase (0 even/1 odd), "
        "otherwise +0; additionally +3 if this edge and the IMMEDIATELY previous "
        "edge are BOTH blue. The first edge has no previous-blue surcharge. "
        "All arcs are listed as (base,blue,amber,phase):\n"
        + "\n".join(f"{nodes[a]}->{nodes[target]}: {w},{blue},{y},{p}"
                    for (a, target), (w, blue, y, p) in sorted(edges.items()))
        + "\nFind the MINIMUM cost, the number of paths at that minimum, "
        "and the lexicographically smallest minimum-cost path. Answer with "
        "fields cost, count and path."
    )
    return _make(9, seed, "Time-parity dependent cheapest simple paths", prompt,
                 {"cost": best_cost, "count": len(paths), "path": paths[0]},
                 complexity={"nodes": 11, "arcs": len(edges), "enumerated_prefixes": explored,
                             "history_constraints": 7})


def _r10(seed: int) -> dict:
    rng = _rng(seed, 110)
    codes = ["".join(p) for p in permutations("012345678", 6)]
    secret = rng.choice(codes)
    guesses = rng.sample([code for code in codes if code != secret], 8)

    def feedback(guess: str, code: str) -> tuple[int, int]:
        exact = sum(a == b for a, b in zip(guess, code))
        return exact, len(set(guess) & set(code)) - exact

    corrupt = (rng.randrange(4), rng.randrange(4, 8))
    rows = [(guess, *feedback(guess, secret)) for guess in guesses]
    for i in corrupt:
        other = rng.choice(codes)
        while feedback(guesses[i], other) == feedback(guesses[i], secret):
            other = rng.choice(codes)
        rows[i] = (guesses[i], *feedback(guesses[i], other))
    valid = []
    for code in codes:
        mismatches = [i for i, (guess, exact, misplaced) in enumerate(rows)
                      if feedback(guess, code) != (exact, misplaced)]
        if len(mismatches) == 2 and sum(i < 4 for i in mismatches) == 1:
            valid.append(code)
    assert secret in valid
    prompt = (
        "Secret code is a SIX-character arrangement of six distinct digits "
        "from 0..8 (leading 0 permitted). For each guess, exact=digits in "
        "correct positions; misplaced=other shared digits, excluding exact. "
        "Of eight feedback rows, EXACTLY TWO are corrupted: exactly ONE "
        "from rows 1..4 and exactly ONE from rows 5..8. Every corrupted row "
        "reports an incorrect but individually POSSIBLE feedback pair. "
        "The identity of corrupt rows is unknown:\n"
        + "\n".join(f"Row {i+1}: {g} exact={a} misplaced={b}"
                    for i, (g, a, b) in enumerate(rows))
        + "\nCount ALL six-character codes satisfying the row corruption "
        "condition, and return the alphabetically earliest code, including "
        "leading zero. Answer fields count and first."
    )
    return _make(10, seed, "Double-corrupted Mastermind with partitioned adversary",
                 prompt, {"count": len(valid), "first": min(valid)},
                 complexity={"candidate_codes": len(codes), "clues": 8,
                             "corrupted_clues": 2})


def _r11(seed: int) -> dict:
    rng = _rng(seed, 111)
    moves = {
        "P": (1, 0, 2, 1), "Q": (0, 1, 1, 2),
        "R": (2, 1, 0, 1), "S": (1, 2, 1, 0),
        "T": (2, 0, 1, 3),
    }
    start = tuple(rng.randrange(7) for _ in range(4))

    def apply(state: tuple[int, ...], action: str) -> tuple[int, ...]:
        return tuple((v + dv) % 7 for v, dv in zip(state, moves[action]))

    mandatory = "PRT"
    for attempt in range(300):
        planted_actions = list(mandatory) + [rng.choice("PQRST") for _ in range(7)]
        rng.shuffle(planted_actions)
        if any(a == b for a, b in zip(planted_actions, planted_actions[1:])):
            continue
        visited = {start}
        state = start
        for action in planted_actions:
            state = apply(state, action)
            visited.add(state)
        if state != start:
            break
    else:
        raise RuntimeError("Could not construct lock witness")
    target = state
    forbidden = set()
    while len(forbidden) < 45:
        state = tuple(rng.randrange(7) for _ in range(4))
        if state not in visited:
            forbidden.add(state)
    queue = deque([(start, "", 0, "")])
    seen = {(start, "", 0)}
    best = None
    while queue:
        state, last, used, sequence = queue.popleft()
        if state == target and used == 7:
            best = sequence
            break
        for action in "PQRST":
            if last == action:
                continue
            nxt = apply(state, action)
            newused = used | (1 << mandatory.index(action)) if action in mandatory else used
            identity = (nxt, action, newused)
            if nxt not in forbidden and identity not in seen:
                seen.add(identity)
                queue.append((nxt, action, newused, sequence + action))
    assert best is not None
    prompt = (
        "A modular lock has FOUR digits in 0..6. Buttons add vectors MODULO 7: "
        + ", ".join(f"{a}={vector}" for a, vector in moves.items())
        + ". A button may NOT be pressed twice consecutively. Every valid "
        "sequence must press EACH of P, R and T AT LEAST ONCE, in any order. "
        "You may not enter a forbidden state, including temporarily. "
        f"Start={start}; target={target}. Forbidden states:\n"
        + "\n".join("(" + ",".join(map(str, state)) + ")" for state in sorted(forbidden))
        + "\nFind the MINIMUM presses among valid sequences reaching target, "
        "then choose the lexicographically earliest press string among minimum "
        "solutions under P<Q<R<S<T. Answer fields presses and sequence."
    )
    return _make(11, seed, "Shortest modular lock sequence with obligations", prompt,
                 {"presses": len(best), "sequence": best},
                 complexity={"dial_states": 7 ** 4, "memory_states": 6 * 8,
                             "forbidden": len(forbidden), "search_states": len(seen)})


def _r12(seed: int) -> dict:
    rng = _rng(seed, 112)
    n, pick = 22, 8
    planted = rng.choice([row for row in combinations(range(1, n + 1), pick)
                          if all(b - a > 1 for a, b in zip(row, row[1:]))])
    weights = [rng.randint(2, 34) for _ in range(n)]
    profits = [rng.randint(8, 59) for _ in range(n)]
    red = set(rng.sample(planted, 3)) | set(rng.sample(
        [i for i in range(1, n + 1) if i not in planted], 5))
    special = set(rng.sample(planted, 2)) | set(rng.sample(
        [i for i in range(1, n + 1) if i not in planted], 5))
    allowed_conflicts = [pair for pair in combinations(range(1, n + 1), 2)
                         if not set(pair).issubset(planted)]
    conflicts = sorted(rng.sample(allowed_conflicts, 7))
    synergies = {pair: rng.randint(-20, 29)
                 for pair in rng.sample(list(combinations(range(1, n + 1), 2)), 12)}
    weight_target = sum(weights[i - 1] for i in planted)
    best = None
    candidates = 0
    for row in combinations(range(1, n + 1), pick):
        if any(b == a + 1 for a, b in zip(row, row[1:])):
            continue
        if len(red.intersection(row)) != 3 or len(special.intersection(row)) < 2:
            continue
        if any(a in row and b in row for a, b in conflicts):
            continue
        if sum(weights[i - 1] for i in row) != weight_target:
            continue
        candidates += 1
        outcome = sum(profits[i - 1] for i in row)
        outcome += sum(bonus for (a, b), bonus in synergies.items()
                       if a in row and b in row)
        objective = (-outcome, row)
        if best is None or objective < best:
            best = objective
    assert best is not None
    prompt = (
        "Choose EXACTLY EIGHT of 22 numbered bins 1..22. No two selected "
        "bin IDs are consecutive. Their weights must sum to EXACTLY "
        f"{weight_target}. Exactly THREE selected bins must be RED "
        f"{sorted(red)}; at least TWO must be SPECIAL {sorted(special)}. "
        "At most one member of each incompatible pair may be chosen: "
        + ", ".join(f"({a},{b})" for a, b in conflicts)
        + ". Weight by bin 1..22: " + ", ".join(map(str, weights))
        + ". Base profit by bin 1..22: " + ", ".join(map(str, profits))
        + ". PAIR synergies (applied only if BOTH bins of the pair selected; "
        "negative values are penalties): "
        + ", ".join(f"({a},{b}):{bonus:+d}" for (a, b), bonus in sorted(synergies.items()))
        + ". Maximize TOTAL profit (base sum plus every applicable pair synergy), "
        "then choose the lexicographically earliest ascending list of bin IDs. "
        "Answer fields profit (integer), bins (eight-integer array)."
    )
    return _make(12, seed, "Synergistic exact knapsack with interacting quotas", prompt,
                 {"profit": -best[0], "bins": list(best[1])},
                 complexity={"candidate_subsets": math.comb(n, pick),
                             "exact_feasible": candidates, "pair_synergies": len(synergies),
                             "constraints": 7})


def _v3_irv(ballots: list[tuple[int, str]], members: str, excluded: str = "") -> tuple[str, str, int]:
    active = set(members) - set(excluded)
    eliminated = []
    last_margin = 0
    round_index = 0
    while len(active) > 1:
        round_index += 1
        counts = {c: 0 for c in active}
        for weight, ranking in ballots:
            first = next((c for c in ranking if c in active), None)
            if first:
                counts[first] += weight
        if len(active) == 2:
            last_margin = abs(next(iter(counts.values())) - list(counts.values())[1])
        min_votes = min(counts.values())
        losers = [c for c, value in counts.items() if value == min_votes]
        last = max(losers) if round_index % 2 else min(losers)
        eliminated.append(last)
        active.remove(last)
    winner = next(iter(active))
    if len(eliminated) >= 1:
        # Signed margin in the final two-candidate round.
        final_opponent = eliminated[-1]
        final_counts = {c: 0 for c in (winner, final_opponent)}
        for weight, ranking in ballots:
            selected = next((c for c in ranking if c in final_counts), None)
            if selected:
                final_counts[selected] += weight
        last_margin = final_counts[winner] - final_counts[final_opponent]
    return winner, "".join(eliminated), last_margin


def _r13(seed: int) -> dict:
    rng = _rng(seed, 113)
    members = "ABCDEFGH"
    ballots = [(rng.randint(1, 18),
                "".join(rng.sample(members, rng.randint(4, 8))))
               for _ in range(23)]
    excluded = rng.choice(members)
    winner, elimination, margin = _v3_irv(ballots, members)
    other_win, other_elim, _ = _v3_irv(ballots, members, excluded)
    prompt = (
        "EIGHT-candidate instant-runoff election A-H with weighted PARTIAL "
        "ballots. Each ballot votes for its highest-ranked still-active "
        "candidate. If NONE of its listed candidates remain, the ballot is "
        "EXHAUSTED and contributes no vote in that or later rounds. "
        "Eliminate EXACTLY one candidate per round regardless of majority. "
        "If tied for last, eliminate alphabetically LAST on odd rounds and "
        "alphabetically FIRST on even rounds (number rounds from 1). "
        "Run a normal election until one candidate remains. Then run an "
        f"INDEPENDENT counterfactual election with {excluded} disqualified "
        "before round 1, keeping ballots unchanged and restarting round "
        "numbering at 1. In a two-candidate round, final_margin is the normal "
        "WINNER'S allocated votes minus the final opponent's allocated votes, "
        "excluding exhausted ballots. Ballots (weight, descending partial ranking):\n"
        + "\n".join(f"{weight}: {rank}" for weight, rank in ballots)
        + "\nAnswer fields winner (normal winner), eliminated (normal seven-letter "
        "elimination order), final_margin (SIGNED integer), alternative_winner "
        "(disqualification election winner), alternative_eliminated "
        "(six-letter elimination order)."
    )
    return _make(13, seed, "Exhausting instant-runoff under candidate removal",
                 prompt, {"winner": winner, "eliminated": elimination,
                          "final_margin": margin, "alternative_winner": other_win,
                          "alternative_eliminated": other_elim},
                 complexity={"candidates": 8, "ballot_groups": len(ballots),
                             "simulated_rounds": 7 + 6, "counterfactual_elections": 1})


def _v3_sensor(counts: tuple[int, ...], observations: str) -> tuple[Fraction, Fraction]:
    colors = "RBG"
    # (remaining counts, most recent sensor mode) -> probability mass
    states = {(counts, 0): Fraction(2, 3), (counts, 1): Fraction(1, 3)}
    for step, obs in enumerate(observations):
        updated = {}
        for (remaining, mode), mass in states.items():
            for color in range(3):
                if remaining[color] == 0:
                    continue
                draw = Fraction(remaining[color], sum(remaining))
                if mode == 0:
                    emission = Fraction(3, 4) if colors[color] == obs else Fraction(1, 8)
                else:
                    emission = Fraction(1, 2) if colors[color] == obs else Fraction(1, 4)
                newremaining = tuple(v - int(i == color) for i, v in enumerate(remaining))
                for newmode in (0, 1):
                    mode_change = (Fraction(int(newmode == mode))
                                   if step == len(observations) - 1 else
                                   Fraction(3, 4) if newmode == mode else Fraction(1, 4))
                    key = newremaining, newmode
                    updated[key] = updated.get(key, Fraction(0)) + mass * draw * emission * mode_change
        states = updated
    return (sum(states.values(), Fraction(0)),
            sum(prob for (_, mode), prob in states.items() if mode == 1))


def _r14(seed: int) -> dict:
    rng = _rng(seed, 114)
    bags = [tuple(rng.randint(4, 11) for _ in range(3)) for _ in range(3)]
    priors = [rng.randint(1, 8) for _ in range(3)]
    observed = "".join(rng.choice("RBG") for _ in range(6))
    evidences = [_v3_sensor(counts, observed) for counts in bags]
    evidence = sum((p * values[0] for p, values in zip(priors, evidences)), Fraction(0))
    posterior_y = priors[1] * evidences[1][0] / evidence
    final_bad = sum((p * values[1] for p, values in zip(priors, evidences)),
                    Fraction(0)) / evidence
    def frac(v: Fraction) -> str:
        return f"{v.numerator}/{v.denominator}"
    prompt = (
        "Choose one of bags X,Y,Z with prior weights X:Y:Z="
        + ":".join(map(str, priors)) + ". Bags contain counts (RED,BLUE,GREEN): "
        + "; ".join(f"{name}={values}" for name, values in zip("XYZ", bags))
        + ". Draw SIX objects WITHOUT replacement. A sensor reports a color "
        "after each draw. The sensor has a HIDDEN two-state mode: GOOD or BAD. "
        "Before the first observation, P(GOOD)=2/3 and P(BAD)=1/3. In GOOD mode "
        "it reports the true color with probability 3/4, either wrong color "
        "with probability 1/8. In BAD mode it reports the true color with "
        "probability 1/2, either wrong color with probability 1/4. After "
        "EVERY report before the next draw, the mode stays the same with "
        "probability 3/4 and flips with probability 1/4; transitions do "
        "not depend on the bag or colors. The mode used for the SIXTH "
        "report is the FINAL mode. Observed sensor reports in order: "
        + ",".join(observed)
        + ". Compute two posterior probabilities given ALL six reports: "
        "P(bag Y) and P(final mode BAD). Sum over ALL unobserved draws, "
        "sensor modes and bags exactly. Return fully reduced fraction "
        "strings p/q (including /1), as fields bag_y and final_bad."
    )
    return _make(14, seed, "Exact hidden-Markov Bayes with inventory depletion", prompt,
                 {"bag_y": frac(posterior_y), "final_bad": frac(final_bad)},
                 complexity={"bags": 3, "observations": 6, "hidden_modes": 2,
                             "latent_paths_naive": 6 ** 6, "exact_fraction": True})


def _r15(seed: int) -> dict:
    rng = _rng(seed, 115)
    names = "ABCDEFGHIJKLMN"
    planted = set(rng.sample(names, 4))
    groups = []
    seen_groups = set()
    while len(groups) < 23:
        row = "".join(sorted(rng.sample(names, rng.randint(2, 6))))
        if row not in seen_groups:
            seen_groups.add(row)
            groups.append(row)
    flipped = rng.randrange(len(groups))
    rows = []
    for i, group in enumerate(groups):
        passes = planted.isdisjoint(group)
        if i == flipped:
            passes = not passes
        rows.append((group, passes))
    valid = []
    considered = 0
    for bits in range(1 << len(names)):
        considered += 1
        wrong = []
        for i, (group, passes) in enumerate(rows):
            predicted_pass = not any(bits >> names.index(p) & 1 for p in group)
            if predicted_pass != passes:
                wrong.append(i + 1)
                if len(wrong) > 1:
                    break
        if len(wrong) == 1:
            valid.append((bits.bit_count(), "".join(names[i] for i in range(14)
                                                     if bits >> i & 1), wrong[0]))
    assert valid
    shortest = min(v[0] for v in valid)
    optimum = sorted(v for v in valid if v[0] == shortest)
    prompt = (
        "A fourteen-module system A-N has UNKNOWN defective modules. A "
        "test of a given module subset should FAIL iff AT LEAST ONE of its "
        "modules is defective, and should PASS iff ALL are healthy. EXACTLY "
        "ONE of the following 23 recorded test OUTCOMES is WRONG (either a "
        "false pass or false failure). All other outcomes are correct. "
        "The false test identity is unknown and must be inferred from the "
        "chosen defective set. Every module can independently be defective. "
        "Recorded tests:\n"
        + "\n".join(f"{i+1}: {'PASS' if passed else 'FAIL'} {group}"
                    for i, (group, passed) in enumerate(rows))
        + "\nFind the minimum number of defective modules compatible with "
        "EXACTLY one wrong test, count all distinct MINIMUM-cardinality "
        "defective sets consistent with exactly one wrong test, and find the "
        "lexicographically earliest such alphabetical module string. Also "
        "report the 1-based number of the wrong test for THAT earliest "
        "module string. Answer fields size, count, modules and wrong_test."
    )
    return _make(15, seed, "Fault diagnosis with one unknown adversarial sensor",
                 prompt, {"size": shortest, "count": len(optimum),
                          "modules": optimum[0][1], "wrong_test": optimum[0][2]},
                 complexity={"modules": 14, "tests": len(rows), "candidate_fault_sets": considered,
                             "adversarial_test_errors": 1})


def _r16(seed: int) -> dict:
    rng = _rng(seed, 116)
    vertices, colors = "ABCDEFGHIJK", "0123"
    planted = list("00111222333")
    rng.shuffle(planted)
    possible = [(a, b) for a in range(11) for b in range(a + 1, 11)
                if planted[a] != planted[b]]
    edges = sorted(rng.sample(possible, 21))
    edge_set = set(edges)
    distant_candidates = [pair for pair in possible if pair not in edge_set]
    distant = sorted(rng.sample(distant_candidates, 4))
    forbidden = [rng.choice([c for c in colors if c != planted[i]]) for i in range(11)]
    checksum = sum((i + 1) * int(c) for i, c in enumerate(planted)) % 7
    constraints = {i: [] for i in range(11)}
    for a, b in edges + distant:
        constraints[b].append(a)
    quotas = {"0": 2, "1": 3, "2": 3, "3": 3}
    visited, matches = 0, []
    counts = {c: 0 for c in colors}
    assignment = [""] * 11

    def search(position: int, weighted: int) -> None:
        nonlocal visited
        visited += 1
        if position == 11:
            if weighted % 7 == checksum and counts == quotas:
                matches.append("".join(assignment))
            return
        for c in colors:
            if c == forbidden[position] or counts[c] == quotas[c]:
                continue
            if any(assignment[neighbor] == c for neighbor in constraints[position]):
                continue
            counts[c] += 1
            assignment[position] = c
            search(position + 1, weighted + (position + 1) * int(c))
            counts[c] -= 1
            assignment[position] = ""

    search(0, 0)
    assert matches
    prompt = (
        "Color eleven vertices A-K with digits 0,1,2,3, satisfying ALL "
        "constraints. Every undirected GRAPH edge requires different colors "
        "at endpoints. Every additional DISTANCE-2 PAIR also requires "
        "different colors (even though it is NOT a graph edge). Each "
        "vertex has a forbidden color. The global multiplicities are "
        "EXACTLY: digit0 twice, digit1 three times, digit2 three times, "
        "digit3 three times. Finally, weighted color checksum "
        "SUM((i+1)*color[i]) mod 7 (vertex A is i=0) must equal "
        f"{checksum}. Graph edges: "
        + ", ".join(vertices[a] + vertices[b] for a, b in edges)
        + "\nAdditional unequal-color pairs: "
        + ", ".join(vertices[a] + vertices[b] for a, b in distant)
        + "\nForbidden colors A-K: " + " ".join(forbidden)
        + "\nCount every complete coloring satisfying all constraints and "
        "find the lexicographically first eleven-digit color string A-K. "
        "Answer fields count and first."
    )
    return _make(16, seed, "List coloring with global counts and modular checks",
                 prompt, {"count": len(matches), "first": min(matches)},
                 complexity={"vertices": 11, "naive_assignments": 4 ** 11,
                             "search_nodes": visited, "edges": len(edges),
                             "distant_exclusions": len(distant)})


def _r17(seed: int) -> dict:
    rng = _rng(seed, 117)
    jobs = []
    for index in range(10):
        duration = rng.randint(2, 6)
        release = rng.randint(0, 14)
        deadline = rng.randint(33, 57)
        jobs.append((f"J{index + 1:02d}", release, duration, deadline,
                     rng.randint(9, 48), rng.choice("ABC"),
                     rng.randint(3, 9)))
    setup = rng.randint(2, 5)
    energy_cap = rng.randint(31, 40)
    conflicts = sorted(rng.sample(list(combinations(range(10), 2)), 5))
    prerequisites = sorted(rng.sample(list(combinations(range(10), 2)), 4))
    blackouts = ((12, 16), (26, 29))
    conflicts_by_index = {
        i: sum(1 << (b if a == i else a) for a, b in conflicts if i in (a, b))
        for i in range(10)
    }
    parents = {
        i: sum(1 << a for a, b in prerequisites if b == i)
        for i in range(10)
    }
    best = (0, 0, ())
    explored = 0
    dominated: dict[tuple[int, int, int, int], tuple[int, tuple[str, ...]]] = {}

    def search(elapsed: int, last: int, used: int, energy: int,
               reward: int, order: tuple[str, ...]) -> None:
        nonlocal best, explored
        explored += 1
        candidate = (reward, elapsed, order)
        if (-candidate[0], candidate[1], candidate[2]) < (
                -best[0], best[1], best[2]):
            best = candidate
        key = (used, last, elapsed, energy)
        old = dominated.get(key)
        if old is not None and (reward < old[0] or (reward == old[0] and order >= old[1])):
            return
        dominated[key] = reward, order
        for i, (name, release, duration, deadline, value, mode, consumption) in enumerate(jobs):
            if used >> i & 1 or energy + consumption > energy_cap:
                continue
            if conflicts_by_index[i] & used or parents[i] & ~used:
                continue
            begin = max(elapsed + (setup if last >= 0 and jobs[last][5] != mode else 0),
                        release)
            while True:
                overlap = next(((a, b) for a, b in blackouts
                                if begin < b and begin + duration > a), None)
                if overlap is None:
                    break
                begin = overlap[1]
            finish = begin + duration
            if finish <= deadline:
                search(finish, i, used | (1 << i), energy + consumption,
                       reward + value, order + (name,))
    search(0, -1, 0, 0, 0, ())
    assert best[0] > 0
    prompt = (
        "Schedule any subset of TEN optional jobs on ONE nonpreemptive "
        "machine, one job at a time. Each job has release, duration, deadline, "
        "reward, mode A/B/C, and energy consumption. A job completes by its "
        "deadline to earn reward; all executed jobs MUST finish by deadlines. "
        f"Total energy used may NOT exceed {energy_cap}. Switching mode between "
        f"consecutive executed jobs adds {setup} setup time AFTER the previous "
        "job, before next can start. The first job has no setup. Waiting "
        "may overlap setup. Two BLACKOUT intervals [12,16), [26,29) prevent "
        "any processing during their half-open ranges; setup and waiting "
        "may take place in blackouts. Job execution may never overlap a blackout. "
        "For each prerequisite A->B, selecting job B requires ALSO selecting "
        "job A and completing it BEFORE B. Conflict pairs cannot both execute. "
        "Use earliest possible starts for a chosen job order. "
        "Conflicts: " + ", ".join(f"(J{a+1:02d},J{b+1:02d})" for a, b in conflicts)
        + "\nPrerequisites: " + ", ".join(f"J{a+1:02d}->J{b+1:02d}"
                                       for a, b in prerequisites)
        + "\nJobs (ID: release, duration, deadline, reward, mode, energy):\n"
        + "\n".join(f"{name}: {release}, {dur}, {dl}, {value}, {mode}, {energy}"
                    for name, release, dur, dl, value, mode, energy in jobs)
        + "\nMAXIMIZE total reward; ties by EARLIEST final completion time, "
        "then lexicographically earliest array of chosen job ID strings. "
        "Empty schedule has reward and time 0. Return fields reward, "
        "finish_time and order."
    )
    return _make(17, seed, "Resource-budgeted scheduling with forbidden intervals",
                 prompt, {"reward": best[0], "finish_time": best[1],
                          "order": list(best[2])}, max_tokens=2200,
                 complexity={"jobs": len(jobs), "conflicts": len(conflicts),
                             "prerequisites": len(prerequisites), "energy_cap": energy_cap,
                             "blackouts": len(blackouts), "search_nodes": explored})


def _r18(seed: int) -> dict:
    rng = _rng(seed, 118)
    n = 14
    planted = tuple(rng.randrange(2) for _ in range(n))
    rows, seen = [], set()
    while len(rows) < 15:
        indices = tuple(sorted(rng.sample(range(n), rng.randint(4, 8))))
        if indices in seen:
            continue
        seen.add(indices)
        rows.append((indices, sum(planted[i] for i in indices) % 2))
    cardinalities = []
    for _ in range(7):
        indices = tuple(sorted(rng.sample(range(n), rng.randint(4, 7))))
        cardinalities.append((indices, sum(planted[i] for i in indices)))
    implications = []
    for _ in range(5):
        a, b = rng.sample(range(n), 2)
        # Choose a logically guaranteed relation for the planted assignment.
        if planted[a] and not planted[b]:
            a, b = b, a
        implications.append((a, b))
    solutions = []
    for bits in product((0, 1), repeat=n):
        if any(sum(bits[i] for i in ids) % 2 != parity for ids, parity in rows):
            continue
        if any(sum(bits[i] for i in ids) != exact for ids, exact in cardinalities):
            continue
        if any(bits[a] and not bits[b] for a, b in implications):
            continue
        solutions.append("".join(map(str, bits)))
    assert solutions
    prompt = (
        "Fourteen independent binary variables x1..x14 must satisfy ALL "
        "fifteen XOR parity equations (XOR is sum modulo 2), all seven "
        "exact-cardinality clauses (number of 1-bits), and all five logical "
        "implications (A=>B means if A=1 then B MUST=1). Parity equations:\n"
        + "\n".join(" XOR ".join(f"x{i+1}" for i in indices) + f" = {parity}"
                    for indices, parity in rows)
        + "\nExact cardinalities:\n"
        + "\n".join(f"exactly {target} of "
                    + ",".join(f"x{i+1}" for i in ids) + " are 1"
                    for ids, target in cardinalities)
        + "\nImplications:\n"
        + "\n".join(f"x{a+1} => x{b+1}" for a, b in implications)
        + "\nCount all satisfying 14-bit assignments (x1..x14 in order), "
        "find their lexicographically first bit string and maximum number "
        "of 1s among all solutions. Answer fields count, first, max_ones."
    )
    return _make(18, seed, "XOR-SAT with cardinalities and implications", prompt,
                 {"count": len(solutions), "first": min(solutions),
                  "max_ones": max(bits.count("1") for bits in solutions)},
                 complexity={"binary_assignments": 1 << n, "xor_equations": len(rows),
                             "cardinalities": len(cardinalities),
                             "implications": len(implications)})


def _r19(seed: int) -> dict:
    rng = _rng(seed, 119)
    tasks = "ABCDEFGHIJKL"
    planted = tuple(rng.sample(tasks, len(tasks)))
    precedence = sorted(set((planted[a], planted[b])
                            for a, b in rng.sample(list(combinations(range(12), 2)), 13)))
    rivals = sorted(set(frozenset((planted[a], planted[b]))
                        for a, b in rng.sample([(i, j) for i in range(12)
                                                for j in range(i + 2, 12)], 4)),
                    key=lambda pair: tuple(sorted(pair)))
    qualified = set(rng.sample(tasks, 4)) | {planted[3], planted[8]}
    group = set(rng.sample(planted[:6], 3)) | set(rng.sample(planted[6:], 3))
    anchor = (planted[4], planted[5])
    prereq = {t: sum(1 << tasks.index(a) for a, b in precedence if b == t)
              for t in tasks}
    groupmask = sum(1 << tasks.index(t) for t in group)

    @lru_cache(None)
    def solve(mask: int, last: int) -> tuple[int, str]:
        position = mask.bit_count()
        if position == 12:
            return 1, ""
        if position == 6 and (mask & groupmask).bit_count() != 3:
            return 0, ""
        count, best = 0, None
        for i, name in enumerate(tasks):
            if mask >> i & 1 or prereq[name] & ~mask:
                continue
            if last >= 0 and frozenset((tasks[last], name)) in rivals:
                continue
            if position in (3, 8) and name not in qualified:
                continue
            if name in anchor:
                other = anchor[0] if name == anchor[1] else anchor[1]
                if mask & (1 << tasks.index(other)) and (last < 0 or tasks[last] != other):
                    continue
            elif last >= 0 and tasks[last] in anchor:
                other = anchor[0] if tasks[last] == anchor[1] else anchor[1]
                if not mask & (1 << tasks.index(other)):
                    continue
            amount, suffix = solve(mask | (1 << i), i)
            if amount:
                count += amount
                option = name + suffix
                best = option if best is None else min(best, option)
        return count, best or ""

    count, first = solve(0, -1)
    assert count >= 1
    prompt = (
        "Twelve distinct tasks A-L must be executed exactly once in a "
        "TOTAL ORDER. Precedence A<B requires A anywhere before B, including "
        "transitive consequences. Unordered RIVAL pairs may NOT be adjacent. "
        "Tasks in positions 4 and 9 (1-based) must be QUALIFIED. Exactly "
        "THREE of the tasks in positions 1..6 must be from a given GROUP. "
        "The two ANCHOR tasks must occur in CONSECUTIVE positions in EITHER "
        "order. Precedence: " + ", ".join(f"{a}<{b}" for a, b in precedence)
        + "\nRivals: " + ", ".join("".join(sorted(pair)) for pair in rivals)
        + "\nQualified: " + "".join(sorted(qualified))
        + "\nGroup: " + "".join(sorted(group))
        + "\nAnchors: " + "".join(sorted(anchor))
        + "\nCount every valid 12-letter order and find the alphabetically "
        "earliest complete order. Answer fields count and first."
    )
    return _make(19, seed, "Linear extensions with anchored adjacency and quotas",
                 prompt, {"count": count, "first": first},
                 complexity={"tasks": 12, "precedence": len(precedence),
                             "rivals": len(rivals), "dp_states": solve.cache_info().currsize,
                             "conditional_constraints": 5})


def _r20(seed: int) -> dict:
    rng = _rng(seed, 120)
    prime = 19
    def cobra(a: int, b: int) -> int:
        return (3 * a + 2 * b + 5 + a * b) % prime
    def mica(a: int, b: int) -> int:
        return (a + 4 * b + 2 * a * b + 7) % prime
    def nova(a: int, b: int) -> int:
        return (2 * a + b * b + 3) % prime
    while True:
        witness = tuple(rng.randrange(prime) for _ in range(4))
        if witness[0] != witness[1]:
            break
    x, y, z, w = witness
    k1, k2, k3 = (rng.randrange(prime) for _ in range(3))
    targets = (
        cobra(mica(x, k1), nova(y, z)),
        mica(nova(z, k2), cobra(w, x)),
        nova(cobra(x, z), mica(y, w)),
        cobra(mica(w, k3), nova(x, y)),
    )
    checksum = (x + 2 * y + 3 * z + 4 * w) % 7
    solutions = []
    for candidate in product(range(prime), repeat=4):
        a, b, c, d = candidate
        if (a != b and (a + 2 * b + 3 * c + 4 * d) % 7 == checksum
                and cobra(mica(a, k1), nova(b, c)) == targets[0]
                and mica(nova(c, k2), cobra(d, a)) == targets[1]
                and nova(cobra(a, c), mica(b, d)) == targets[2]
                and cobra(mica(d, k3), nova(a, b)) == targets[3]):
            solutions.append(candidate)
    assert witness in solutions
    prompt = (
        "Solve four COUPLED nonlinear modular equations over residues 0..18. "
        "Every binary operator reduces its result mod 19: "
        "COBRA(a,b)=(3a+2b+5+ab) mod19; "
        "MICA(a,b)=(a+4b+2ab+7) mod19; "
        "NOVA(a,b)=(2a+b*b+3) mod19. These operators are NOT associative; "
        "evaluate nested parentheses in their exact given order. "
        "Unknowns x,y,z,w are independently in 0..18, with x!=y. "
        f"Additionally, (x+2y+3z+4w) mod7 = {checksum}. "
        "Simultaneously solve ALL four equations:\n"
        f"COBRA(MICA(x,{k1}),NOVA(y,z)) = {targets[0]}\n"
        f"MICA(NOVA(z,{k2}),COBRA(w,x)) = {targets[1]}\n"
        f"NOVA(COBRA(x,z),MICA(y,w)) = {targets[2]}\n"
        f"COBRA(MICA(w,{k3}),NOVA(x,y)) = {targets[3]}\n"
        "Count ALL ordered quadruples satisfying every condition. Report "
        "count and lexicographically smallest [x,y,z,w] integer array "
        "with fields count and first."
    )
    return _make(20, seed, "Four nonlinear equations with checksum over finite rings",
                 prompt, {"count": len(solutions), "first": list(min(solutions))},
                 complexity={"candidate_quadruples": prime ** 4,
                             "equations": 4, "auxiliary_constraints": 2})


_BUILDERS = (_r01, _r02, _r03, _r04, _r05, _r06, _r07, _r08, _r09, _r10,
             _r11, _r12, _r13, _r14, _r15, _r16, _r17, _r18, _r19, _r20)


def generate(seed: int) -> list[dict]:
    """Return exactly twenty R01-R20 cases, reproducible for the given seed."""
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    return [builder(seed) for builder in _BUILDERS]


def reference(case: dict) -> str:
    """Return a fully correct model response using the private computed oracle."""
    if case.get("category") != _CATEGORY or "_answer" not in case:
        raise ValueError("case is not a generated reasoning case")
    return json.dumps({"answer": case["_answer"]}, ensure_ascii=True,
                      separators=(",", ":"), sort_keys=True)


def _equal(a: Any, b: Any) -> bool:
    """Exact JSON type equality (booleans must not compare equal to integers)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    return a == b


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject ambiguous keys at every JSON object nesting level."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite(value: str) -> None:
    """JSON has no NaN, Infinity, or -Infinity number literals."""
    raise ValueError(f"Nonfinite JSON number: {value}")


def _finite_float(value: str) -> float:
    """Reject exponent overflow rather than accepting Python's infinity."""
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Nonfinite JSON floating-point number")
    return result


def grade(case: dict, response: str) -> dict:
    """Deterministically grade JSON answer content with no external judge."""
    if case.get("category") != _CATEGORY or "_answer" not in case:
        return {"score": 0.0, "status": "benchmark_error",
                "details": "Invalid or incomplete reasoning case"}
    if not isinstance(response, str):
        return {"score": 0.0, "status": "invalid", "details": "Response is not text"}
    raw = response.strip()
    try:
        parsed = json.loads(
            raw,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_nonfinite,
            parse_float=_finite_float,
        )
    except (ValueError, TypeError, RecursionError):
        return {"score": 0.0, "status": "invalid",
                "details": "Expected one valid JSON object"}
    if not isinstance(parsed, dict) or set(parsed) != {"answer"}:
        return {"score": 0.0, "status": "invalid",
                "details": "JSON must contain exactly one key: answer"}
    expected = case["_answer"]
    actual = parsed["answer"]
    if isinstance(expected, dict) and isinstance(actual, dict):
        # The answer schema is defined by the oracle. Missing required keys
        # retain field-level partial credit, but additional keys are invalid:
        # they are not part of the requested response contract.
        if set(actual) - set(expected):
            return {"score": 0.0, "status": "invalid",
                    "details": "Answer contains unexpected fields"}
        matched = sum(k in actual and _equal(actual[k], v)
                      for k, v in expected.items())
        score = matched / len(expected)
        details = f"{matched}/{len(expected)} answer fields correct"
    else:
        score = float(_equal(actual, expected))
        details = "Exact answer" if score == 1.0 else "Incorrect answer"
    return {"score": float(score), "status": "graded", "details": details}
