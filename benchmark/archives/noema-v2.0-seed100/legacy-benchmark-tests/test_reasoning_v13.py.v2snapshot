"""NOEMA reasoning v1.3: independent public-prompt oracles and anti-shortcut tests.

The verification solvers below reconstruct instances ONLY from public English
prompts. They never read the private _answer or invoke generator solver helpers.
All work is deterministic, CPU-only and trusted; no provider or sandbox calls.
"""
from __future__ import annotations

from collections import defaultdict, deque
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
import ast
import heapq
import json
import re

import pytest

from benchmark import reasoning
from backend.core.catalog import public_case, grade_case

LETTERS = "ABCDEFGHIJKL"


def _match(text: str, pattern: str, flags: int = 0) -> re.Match[str]:
    found = re.search(pattern, text, flags)
    assert found is not None, (pattern, text[:400])
    return found


def _r01(case):
    text = case["prompt"]
    budget = int(_match(text, r"at most (\d+), use EXACTLY").group(1))
    edges = defaultdict(list)
    for u, v, price, red, toll in re.findall(
            r"^([A-I])->([A-I]): base=(\d+), red=(\d+), toll=(\d+)$", text, re.M):
        edges[u].append((v, int(price) + int(toll), int(red)))
    assert len(edges) >= 5
    states = {("A", 0, False, 0): 1}
    for u in "ABCDEFGHI":
        for (current, red, via, cost), ways in list(states.items()):
            if current != u or u == "I":
                continue
            for v, expense, additional in edges[u]:
                key = (v, red + additional, via or v in {"D", "E"}, cost + expense)
                if key[1] <= 2 and key[3] <= budget:
                    states[key] = states.get(key, 0) + ways
    return sum(ways for (u, red, via, cost), ways in states.items()
               if u == "I" and red == 2 and via and cost <= budget)


def _r02(case):
    text = case["prompt"]
    allowed = re.findall(r"^Shift \d+: ([A-G]+)$", text, re.M)
    assert len(allowed) == 7
    precedence = re.findall(r"([A-G]) before ([A-G])", text)
    pairs = _match(text, r"Rival pairs .*?: ([A-G]{2}(?:, [A-G]{2})+)\n").group(1)
    rivals = [tuple(pair) for pair in pairs.split(", ")]
    trained = set(_match(text, r"trained set is ([A-G]+)").group(1))
    valid = []
    for perm in permutations("ABCDEFG"):
        pos = {p: i for i, p in enumerate(perm)}
        if (all(perm[i] in allowed[i] for i in range(7))
                and all(pos[a] < pos[b] for a, b in precedence)
                and all(abs(pos[a] - pos[b]) > 1 for a, b in rivals)
                and perm[2] in trained and perm[5] in trained):
            valid.append("".join(perm))
    assert valid
    return {"count": len(valid), "first": min(valid)}


def _r03(case):
    text = case["prompt"]
    weights = [int(x) for x in _match(
        text, r"installation costs \(A\.\.J\): ([\d, ]+)\. Minimize").group(1).split(", ")]
    arcs = _match(text, r"Edges:\n([A-J, ]+)\nAnswer").group(1).split(", ")
    assert len(weights) == 10 and len(arcs) == 20
    options = []
    for bits in range(1 << 10):
        group = "".join(chr(ord("A")+i) for i in range(10) if bits >> i & 1)
        if len(set(group) & set("AB")) != 1 or len(set(group) & set("EFGHIJ")) > 3:
            continue
        if all(pair[0] in group or pair[1] in group for pair in arcs):
            options.append((sum(weights[ord(x)-ord("A")] for x in group), len(group), group))
    return min(options)[2]


def _r04(case):
    text = case["prompt"]
    penalty = int(_match(text, r"ADDITIONAL penalty of (\d+) minutes").group(1))
    values = tuple(map(int, _match(text, r"Hiker times A-F: ([\d, ]+)\.").group(1).split(", ")))
    assert len(values) == 6
    start = (63, 0, 0)
    queue = [(0, start)]
    shortest = {start: 0}
    while queue:
        cost, state = heapq.heappop(queue)
        if cost != shortest[state]:
            continue
        mask, side, back = state
        if mask == 0 and side == 1:
            return cost
        positions = [i for i in range(6) if bool(mask & (1 << i)) == (side == 0)]
        for size in (1, 2):
            for group in combinations(positions, size):
                if 0 in group and 3 in group:
                    continue
                returns = back + (side == 1)
                if returns > 5:
                    continue
                nxt_mask = mask
                for i in group:
                    nxt_mask ^= 1 << i
                new = nxt_mask, 1-side, returns
                price = cost + max(values[i] for i in group) + (penalty if side else 0)
                if price < shortest.get(new, 10**10):
                    shortest[new] = price
                    heapq.heappush(queue, (price, new))
    raise AssertionError("No bridge solution")


def _r05(case):
    text = case["prompt"]
    upper = int(_match(text, r"range 0\.\.(\d+)").group(1))
    a, b, c = map(int, _match(
        text, r"x mod 7 = (\d+); x mod 11 = (\d+); sum of base-10 digits mod 5 = (\d+)").groups())
    values = []
    for n in range(upper+1):
        digits = str(n)
        if (n % 7 == a and n % 11 == b
                and sum(int(d) for d in digits) % 5 == c
                and all(digits[i] != digits[i+1] for i in range(len(digits)-1))
                and ((n % 2 == 0) ^ (n % 5 == 0))):
            values.append(n)
    assert values
    return {"count": len(values), "smallest": min(values)}


def _r06(case):
    text = case["prompt"]
    exo = {k:int(v) for k,v in re.findall(r"\b([UVWT])=(\d)", text)}
    assert set(exo) == set("UVWT")
    b,f=map(int,_match(text,r"do\(B=(\d),F=(\d)\)").groups())
    a,d=map(int,_match(text,r"do\(A=(\d),D=(\d)\)").groups())
    c=int(_match(text,r"do\(C=(\d)\)").group(1))
    def calc(intervention):
        s=dict(exo)
        equations = [
          ("A",lambda p: p["U"] ^ p["V"]),
          ("B",lambda p: (p["A"] & p["W"]) ^ p["T"]),
          ("C",lambda p: p["B"] ^ p["V"] ^ p["U"]),
          ("D",lambda p: (p["C"] | (1-p["U"])) & (p["W"] ^ p["T"])),
          ("E",lambda p: p["D"] ^ p["A"] ^ p["T"]),
          ("F",lambda p: (p["E"] & p["C"]) | (p["B"] & (1-p["W"]))),
          ("G",lambda p: p["F"] ^ p["D"] ^ p["V"]),
          ("H",lambda p: (p["G"] & p["E"]) ^ p["B"])
        ]
        for name,formula in equations:
            s[name]=intervention[name] if name in intervention else formula(s)
        return "".join(map(str,(s["E"],s["G"],s["H"])))
    return {"factual":calc({}),"do_b_f":calc({"B":b,"F":f}),
            "do_a_d":calc({"A":a,"D":d}),"do_c":calc({"C":c})}


def _r07(case):
    text=case["prompt"]
    statements=re.findall(r"^([P-V]) says: (.+)$",text,re.M)
    assert len(statements)==7
    def value(expression,bits):
        negated=expression.startswith("NOT ")
        if negated:expression=expression[4:]
        patterns=[
          r"\(\(([P-V]) XOR ([P-V])\) AND \(([P-V]) OR NOT ([P-V])\)\)",
          r"\(\(([P-V]) AND NOT ([P-V])\) OR \(([P-V]) XOR ([P-V])\)\)",
          r"\(exactly two of ([P-V]),([P-V]),([P-V]),([P-V]) are knights\)",
          r"\(\(([P-V]) IMPLIES ([P-V])\) AND \(([P-V]) XOR ([P-V])\)\)",
          r"\(\(([P-V]) IFF ([P-V])\) XOR \(([P-V]) AND NOT ([P-V])\)\)",
        ]
        chosen=[(i,re.fullmatch(pattern,expression)) for i,pattern in enumerate(patterns)]
        matches=[(i,m) for i,m in chosen if m is not None]
        assert len(matches)==1,expression
        kind,match=matches[0]
        a,b,c,d=[bool(bits[ord(v)-ord("P")]) for v in match.groups()]
        logic=(
            (a!=b) and (c or not d),
            (a and not b) or (c!=d),
            sum([a,b,c,d])==2,
            ((not a) or b) and (c!=d),
            (a==b)!=(c and not d)
        )[kind]
        return not logic if negated else logic
    solutions=[]
    for choices in product([0,1],repeat=7):
        if all(value(statement,choices)==bool(choices[i])
               for i,(_,statement) in enumerate(statements)):
            solutions.append("".join(map(str,choices)))
    assert solutions
    return {"count":len(solutions),"first":min(solutions),
            "max_knights":max(row.count("1") for row in solutions)}


def _r08(case):
    text=case["prompt"]
    old=[int(x) for x in _match(text,r"Initial 15-digit ring: (\d{15})").group(1)]
    rounds=int(_match(text,r"After exactly (\d+) rounds").group(1))
    for t in range(1,rounds+1):
        fresh=[]
        for i in range(15):
            if t%2==1:
                val=old[(i-1)%15]+2*old[i]+old[(i+1)%15]+(i%3)
            else:
                val=2*old[(i-2)%15]+old[i]*old[(i+1)%15]+3*old[(i+2)%15]+(t%5)
            fresh.append((val+int(i%4==t%4))%5)
        old=fresh
    return {"ring":"".join(map(str,old)),
            "checksum":sum((i+1)*old[i] for i in range(15)),
            "unequal_neighbors":sum(old[i]!=old[(i+1)%15] for i in range(15))}


def _r09(case):
    edges=defaultdict(list)
    for u,v,c,b in re.findall(r"^([A-I])->([A-I]) cost=(\d+) blue=(\d)$",case["prompt"],re.M):
        edges[u].append((v,int(c),int(b)))
    solutions=[]
    def walk(path,cost,blue):
        u=path[-1]
        if u=="I":
            if blue==2 and ("D" in path or "E" in path):
                solutions.append((cost,path))
            return
        if len(path)>7:
            return
        for v,price,marked in edges[u]:
            if v not in path and blue+marked<=2:
                walk(path+v,cost+price,blue+marked)
    walk("A",0,0)
    minimum=min(price for price,path in solutions)
    choices=sorted(path for price,path in solutions if price==minimum)
    return {"cost":minimum,"count":len(choices),"path":choices[0]}


def _r10(case):
    clues=[(guess,int(e),int(m)) for guess,e,m in
           re.findall(r"^(\d{5}): exact=(\d+), misplaced=(\d+)$",case["prompt"],re.M)]
    assert len(clues)==6
    matches=[]
    for digits in permutations("012345678",5):
        code="".join(digits)
        correct=0
        for guess,exact,misplaced in clues:
            e=sum(x==y for x,y in zip(guess,code))
            m=len(set(guess).intersection(code))-e
            correct+=(e==exact and m==misplaced)
        if correct==5:
            matches.append(code)
    assert matches
    return {"count":len(matches),"first":min(matches)}



def _r11(case):
    text=case["prompt"]
    start=ast.literal_eval(_match(text,r"Start: (\([^)]+\))").group(1))
    target=ast.literal_eval(_match(text,r"Target: (\([^)]+\))").group(1))
    forbidden={ast.literal_eval(row) for row in re.findall(
        r"^\(\d,\d,\d,\d\)$",text,re.M)}
    buttons={"P":(1,0,2,1),"Q":(0,1,1,2),"R":(2,1,0,1),"S":(1,2,1,0)}
    queue=deque([(start,"","")])
    visited={(start,"")}
    while queue:
        state,last,path=queue.popleft()
        if state==target:
            return {"presses":len(path),"sequence":path}
        for button in "PQRS":
            if button==last:
                continue
            next_state=tuple((state[i]+buttons[button][i])%5 for i in range(4))
            key=(next_state,button)
            if next_state not in forbidden and key not in visited:
                visited.add(key)
                queue.append((next_state,button,path+button))
    raise AssertionError("No valid path in public lock puzzle")


def _r12(case):
    text=case["prompt"]
    target=int(_match(text,r"must sum to EXACTLY (\d+)").group(1))
    red=set(ast.literal_eval(_match(text,r"RED group (\[[^\]]+\])").group(1)))
    special=set(ast.literal_eval(_match(text,r"special group (\[[^\]]+\])").group(1)))
    conflicts=[tuple(map(int,p)) for p in re.findall(
        r"\((\d+),(\d+)\)",_match(
            text,r"forbidden pair .*?: (.+?)\. Weights").group(1))]
    weights=list(map(int,_match(text,r"Weights for bins 1\.\.13: ([\d, ]+)\. Profits").group(1).split(", ")))
    profits=list(map(int,_match(text,r"Profits for bins 1\.\.13: ([\d, ]+)\. Maximize").group(1).split(", ")))
    assert len(weights)==len(profits)==13
    valid=[]
    for ids in combinations(range(1,14),5):
        chosen=set(ids)
        if (sum(i in red for i in ids)==2 and bool(chosen&special)
                and all(b-a>1 for a,b in zip(ids,ids[1:]))
                and all(not set(pair)<=chosen for pair in conflicts)
                and sum(weights[i-1] for i in ids)==target):
            valid.append((sum(profits[i-1] for i in ids),ids))
    best_profit=max(x[0] for x in valid)
    return {"profit":best_profit,
            "bins":list(min(ids for profit,ids in valid if profit==best_profit))}


def _r13(case):
    ballots=[(int(w),order) for w,order in re.findall(
        r"^(\d+) voters: ([A-F]{6})$",case["prompt"],re.M)]
    assert len(ballots)==14
    remaining=set("ABCDEF")
    eliminated=[]
    last_round=None
    for rnd in range(1,6):
        tally={c:0 for c in remaining}
        for weight,order in ballots:
            tally[next(c for c in order if c in remaining)]+=weight
        if len(remaining)==2:
            last_round=tally.copy()
        bottom=min(tally.values())
        tied=sorted(c for c in tally if tally[c]==bottom)
        loser=tied[-1] if rnd%2 else tied[0]
        eliminated.append(loser)
        remaining.remove(loser)
    winner=next(iter(remaining))
    assert last_round is not None
    loser=next(c for c in last_round if c!=winner)
    return {"winner":winner,"eliminated":"".join(eliminated),
            "final_margin":last_round[winner]-last_round[loser]}


def _r14(case):
    text=case["prompt"]
    priors=[int(s) for s in _match(text,r"X:Y:Z = (\d+):(\d+):(\d+)").groups()]
    bags=[tuple(map(int,_match(text,rf"{name}=\((\d+), (\d+), (\d+)\)").groups()))
          for name in "XYZ"]
    observations="RBGR"
    colors="RBG"

    @lru_cache(None)
    def likelihood(remaining,step):
        if step==4:
            return Fraction(1)
        total=sum(remaining)
        probability=Fraction(0)
        for i in range(3):
            if remaining[i]==0:
                continue
            rem=list(remaining)
            rem[i]-=1
            observed=Fraction(3,4) if colors[i]==observations[step] else Fraction(1,8)
            probability+=Fraction(remaining[i],total)*observed*likelihood(tuple(rem),step+1)
        return probability

    evidence=[priors[i]*likelihood(bags[i],0) for i in range(3)]
    posterior=evidence[1]/sum(evidence)
    return f"{posterior.numerator}/{posterior.denominator}"


def _r15(case):
    text=case["prompt"]
    fails=[set(v) for v in re.findall(r"^FAILED \d+: ([A-J]+)$",text,re.M)]
    passes=[set(v) for v in re.findall(r"^PASSED \d+: ([A-J]+)$",text,re.M)]
    assert len(fails)==12 and len(passes)==3
    never_bad=set().union(*passes)
    available=[name for name in "ABCDEFGHIJ" if name not in never_bad]
    valid=[]
    for size in range(len(available)+1):
        for xs in combinations(available,size):
            if all(not set(xs).isdisjoint(row) for row in fails):
                valid.append("".join(xs))
        if valid:
            break
    assert valid
    return {"size":len(valid[0]),"count":len(valid),"modules":min(valid)}


def _r16(case):
    text=case["prompt"]
    edges=re.findall(r"[A-I]{2}",_match(
        text,r"Edges \(no other edges exist\): (.*?)\nForbidden digit",re.S).group(1))
    forbidden=_match(text,r"Forbidden digit for vertices A-I in order: ([0-3 ]+)").group(1).split()
    assert len(edges)==18 and len(forbidden)==9
    solutions=[]
    for colors in product("0123",repeat=9):
        if colors.count("0")!=2 or colors.count("1")!=3:
            continue
        if any(colors[i]==forbidden[i] for i in range(9)):
            continue
        if all(colors[ord(a)-65]!=colors[ord(b)-65] for a,b in edges):
            solutions.append("".join(colors))
    return {"count":len(solutions),"first":min(solutions)}


def _r17(case):
    text=case["prompt"]
    setup=int(_match(text,r"requires (\d+) time units of setup").group(1))
    pairs=_match(text,r"Conflicting ID pairs: (.*?)\nJobs",re.S).group(1)
    exclusions=[tuple(int(x)-1 for x in p) for p in re.findall(r"\(J(\d+),J(\d+)\)",pairs)]
    jobs={}
    for name,release,duration,deadline,reward,mode in re.findall(
            r"^(J\d): (\d+), (\d+), (\d+), (\d+), ([AB])$",text,re.M):
        jobs[int(name[1:])-1]=(int(release),int(duration),int(deadline),int(reward),mode)
    assert len(jobs)==8
    # Iterative shortest-time subset DP, independent of the generator's DFS.
    # For any (selected subset, last job), an earlier finish dominates later.
    states={(0,-1):(0,())}
    for mask in range(1<<8):
        for last in range(-1,8):
            key=mask,last
            if key not in states:
                continue
            now,order=states[key]
            for nxt in range(8):
                if mask & (1<<nxt):
                    continue
                if any(nxt in pair and (mask & (1 << (pair[0] if pair[1]==nxt else pair[1])))
                       for pair in exclusions):
                    continue
                release,duration,deadline,_,mode=jobs[nxt]
                switch=setup if last>=0 and jobs[last][4]!=mode else 0
                finish=max(now+switch,release)+duration
                if finish>deadline:
                    continue
                dst=mask|(1<<nxt),nxt
                candidate=finish,order+(f"J{nxt+1}",)
                if dst not in states or candidate<states[dst]:
                    states[dst]=candidate
    best=None
    for (mask,last),(finish,order) in states.items():
        reward=sum(jobs[i][3] for i in range(8) if mask>>i&1)
        candidate=(-reward,finish,order)
        if best is None or candidate<best:
            best=candidate
    assert best
    return {"reward":-best[0],"finish_time":best[1],"order":list(best[2])}


def _r18(case):
    text=case["prompt"]
    xor_lines=re.findall(r"^(x\d+(?: XOR x\d+)* = [01])$",text,re.M)
    clauses=re.findall(r"^exactly (\d+) of (x\d+(?:, x\d+){3}) equal 1$",text,re.M)
    assert len(xor_lines)==9 and len(clauses)==4
    parity=[]
    for line in xor_lines:
        vars_part,rhs=line.split(" = ")
        parity.append(([int(x[1:])-1 for x in vars_part.split(" XOR ")],int(rhs)))
    cardinality=[
        ([int(var[1:])-1 for var in names.split(", ")],int(number))
        for number,names in clauses
    ]
    answers=[]
    for values in product(range(2),repeat=9):
        if all((sum(values[i] for i in ids)%2==rhs) for ids,rhs in parity) and all(
                sum(values[i] for i in ids)==rhs for ids,rhs in cardinality):
            answers.append("".join(map(str,values)))
    assert answers
    return {"count":len(answers),"first":min(answers),
            "max_ones":max(row.count("1") for row in answers)}


def _r19(case):
    text=case["prompt"]
    pairs=_match(text,r"Precedence edges: (.*?)\nRival pairs:",re.S).group(1)
    precedences=[tuple(p.split("<")) for p in pairs.split(", ")]
    rivals=_match(text,r"Rival pairs: ([A-I, ]+)\n").group(1).split(", ")
    qualified=set(_match(text,r"Qualified group: ([A-I]+)").group(1))
    assert len(precedences)==14 and len(rivals)==3
    # Iterative subset DP, distinct from the generator's recursive DFS.
    # Dynamic state: chosen bitmask, last task -> (number of orders, minimum prefix).
    prefix={name:sum(1<<(ord(a)-65) for a,b in precedences if b==name)
            for name in "ABCDEFGHI"}
    forbidden={frozenset(pair) for pair in rivals}
    states={(0,""): (1,"")}
    for mask in range(1<<9):
        current=[(last,amount,first) for (used,last),(amount,first) in states.items()
                 if used==mask]
        for last,amount,first in current:
            for i,name in enumerate("ABCDEFGHI"):
                if mask & (1<<i):
                    continue
                if prefix[name] & mask != prefix[name]:
                    continue
                if mask.bit_count()==3 and name not in qualified:
                    continue
                if last and frozenset((last,name)) in forbidden:
                    continue
                target=mask|(1<<i),name
                if target in states:
                    c,old=states[target]
                    states[target]=(c+amount,min(old,first+name))
                else:
                    states[target]=(amount,first+name)
    terminal=[(v[0],v[1]) for (mask,_),v in states.items() if mask==511]
    assert terminal
    return {"count":sum(c for c,s in terminal),
            "first":min(s for c,s in terminal)}


def _r20(case):
    text=case["prompt"]
    k1,z1=map(int,_match(text,r"COBRA\(MICA\(x,(\d+)\),NOVA\(y,z\)\) = (\d+)").groups())
    k2,z2=map(int,_match(text,r"MICA\(NOVA\(z,(\d+)\),COBRA\(y,x\)\) = (\d+)").groups())
    k3,z3=map(int,_match(text,r"NOVA\(COBRA\(x,z\),MICA\(y,(\d+)\)\) = (\d+)").groups())
    def a(x,y):return (3*x+2*y+5+x*y)%13
    def b(x,y):return (x+4*y+2*x*y+7)%13
    def c(x,y):return (2*x+y*y+3)%13
    matches=[
        (x,y,z) for x in range(13) for y in range(13) for z in range(13)
        if a(b(x,k1),c(y,z))==z1
        and b(c(z,k2),a(y,x))==z2
        and c(a(x,z),b(y,k3))==z3
    ]
    assert matches
    return {"count":len(matches),"first":list(min(matches))}


SOLVERS={f"R{i:02d}":globals()[f"_r{i:02d}"] for i in range(1,21)}


@pytest.mark.parametrize("seed",[100,2026,-17])
def test_every_public_prompt_has_independent_exact_answer(seed):
    cases=reasoning.generate(seed)
    assert len(cases)==20
    for case in cases:
        observed=SOLVERS[case["id"]](case)
        assert observed==case["_answer"],(seed,case["id"],observed,case["_answer"])
        assert reasoning.grade(case,reasoning.reference(case))["score"]==1.0


@pytest.mark.parametrize("seed",[0,1,100,777,2026])
def test_public_contract_and_no_private_oracle_leak(seed):
    cases=reasoning.generate(seed)
    assert [c["id"] for c in cases]==[f"R{i:02d}" for i in range(1,21)]
    assert sum(isinstance(c["_answer"],dict) for c in cases)==16
    for case in cases:
        assert case["version"]=="1.3"
        assert case["metadata"]["output_format"]=="json"
        assert case["_complexity"]
        public=public_case(case)
        assert all(not k.startswith("_") for k in public)
        assert "_answer" not in public and "_complexity" not in public
        assert "Return only valid JSON" in public["prompt"]
        assert reasoning.reference(case) not in public["prompt"]
        assert set(json.loads(reasoning.reference(case)))=={"answer"}
        assert grade_case(case,reasoning.reference(case))["score"]==1
        assert reasoning.grade(case,'{"answer":"__CONSTANT_GUESS__"}')["score"]<1


def _mutate(value):
    if isinstance(value,dict):
        modified=dict(value)
        key=next(iter(modified))
        modified[key]=_mutate(modified[key])
        return modified
    if isinstance(value,list):
        return [_mutate(value[0]),*value[1:]]
    if type(value)==int:
        return value+1
    if isinstance(value,str):
        return value+"Z"
    raise AssertionError(type(value))


@pytest.mark.parametrize("seed",[3,17,100,2026])
def test_one_corrupted_field_never_receives_full_credit(seed):
    for case in reasoning.generate(seed):
        mutated=_mutate(case["_answer"])
        wrong=json.dumps({"answer":mutated})
        result=reasoning.grade(case,wrong)
        assert result["status"]=="graded"
        assert 0<=result["score"]<1,(seed,case["id"],result)
        assert reasoning.grade(case,'{"answer":{"unexpected":"field"}}')["score"]<1


def test_holdout_anti_constant_shortcut_and_determinism():
    seen={f"R{i:02d}":set() for i in range(1,21)}
    for seed in [*range(1000,1040),-31,314159]:
        a=reasoning.generate(seed)
        b=reasoning.generate(seed)
        assert a==b
        for case in a:
            seen[case["id"]].add(reasoning.reference(case))
            assert reasoning.grade(case,reasoning.reference(case))["score"]==1
    assert all(len(values)>=5 for values in seen.values()), {
        k:len(v) for k,v in seen.items()
    }


def test_interacting_constraints_not_just_wordier_prompts():
    case={c["id"]:c for c in reasoning.generate(100)}
    work={key:val["_complexity"] for key,val in case.items()}
    assert work["R02"]["candidates"]>=5000
    assert work["R04"]["state_bound"]>=700
    assert work["R06"]["worlds"]>=4 and work["R06"]["equations"]>=8
    assert work["R08"]["updates"]>=180
    assert work["R10"]["candidate_codes"]>=15000
    assert work["R11"]["dial_states"]*work["R11"]["memory_states"]>=3000
    assert work["R14"]["latent_sequences"]==81
    assert work["R16"]["naive_assignments"]>=250000
    assert work["R18"]["binary_assignments"]>=512
    assert work["R19"]["tasks"]>=9
    assert work["R20"]["candidate_triples"]>=2000
    # Hidden complexity counters are never part of the public test contract.
    assert all("_complexity" not in public_case(c) for c in case.values())


