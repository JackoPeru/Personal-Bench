"""Interacting programs whose later inputs depend on earlier exact outputs."""

import inspect

from benchmark import programming as standard
from benchmark.v52 import programming as domain
from benchmark.v53.common import compact, seeded


def _signal(value):
    if value is None:
        return 2
    if isinstance(value, int):
        return value % 1009
    if isinstance(value, str):
        return sum(map(ord, value)) % 1009
    if isinstance(value, dict):
        value = [[key, value[key]] for key in sorted(value)]
    return sum(i * _signal(item) for i, item in enumerate(value, 1)) % 1009


def _dossier(dossier, solve, variant, computed=None):
    from copy import deepcopy

    paths, base = dossier["fields"], dossier["base"]

    def get(path):
        value = base
        for key in path:
            value = value[key]
        return value

    def output(values):
        key = tuple(values)
        if key not in computed:
            instance = deepcopy(base)
            for path, value in zip(paths, values):
                leaf = instance
                for field in path[:-1]:
                    leaf = leaf[field]
                leaf[path[-1]] = value
            result = solve(instance, variant)
            computed[key] = result, _signal(result)
        return computed[key]

    if computed is None:
        computed = {}
    versions = {0: [get(path) for path in paths]}
    committed = {0: []}
    for ident, left, right, ancestor, high, edits in sorted(dossier["versions"]):
        merged = list(versions[left])
        if right is not None:
            base_values = versions[ancestor]
            left_rank = (output(versions[left])[1] * (-1 if high else 1), left)
            right_rank = (output(versions[right])[1] * (-1 if high else 1), right)
            for field, (a, b, root) in enumerate(zip(versions[left], versions[right], base_values)):
                if a == root or (b != root and right_rank < left_rank):
                    merged[field] = b
        score = output(merged)[1] if any(rule is not None for _, _, rule in edits) else None
        applied = []
        for field, value, predicate in edits:
            if predicate is None or score % predicate[0] == predicate[1]:
                merged[field] = value
                applied.append(field)
        versions[ident] = merged
        committed[ident] = sorted(applied)
    return [[ident, committed[ident], output(versions[ident])[0]] for ident in dossier["queries"]]


_RULES = """Return complete Python source defining solve(data: str) -> str.
Use the standard library only. Input is {"dossiers":[...]}. The DOMAIN
contract below explains how to evaluate a single version of the data.
Evaluate it on the resulting ordinary domain instance whenever needed.

Each dossier supplies base, fields, versions and queries. fields lists
distinct JSON paths to editable integer leaves of base. Use each path
entry as a dict key or a zero-based list index as appropriate. All other
data remains exactly as in base. Version 0 uses base and has no committed
edits. Process versions by increasing numeric ID, regardless of input order.
Each row is [id,left,right,ancestor,prefer_high,edits]. All referenced IDs
are earlier. If right is null, start from left. Otherwise merge left and
right field by field against ancestor. If one side equals the ancestor,
take the other. If both sides changed to different values, prefer the
parent with larger domain-output signal when prefer_high is true, or
smaller signal when false. Break that tie by smaller parent ID.
Identical values are retained. The ancestor and parents are immutable.

Signal on the parsed domain output: null -> 2, integer -> integer mod
1009, string -> Unicode code point sum mod 1009, array -> weighted sum
of its item signals with one-based indices as weights, modulo 1009.
For an object, apply the array rule to the array of [key,value] pairs
sorted by key. No domain output uses boolean values.

Each local edit is [field_index,new_integer,predicate]. A null predicate
always passes. Otherwise it is [divisor,remainder] and passes iff the
signal of the MERGED pre-edit domain output modulo divisor equals remainder.
Apply all passing edits simultaneously, even edits that assign an
unchanged integer. No field receives two edits at the same version.
Re-evaluate the domain contract on the finished version for its output.
Return the array of dossier results. Each dossier result is an array
in its queries order, with rows [version_id,sorted_committed_edit_indices,
parsed_domain_output]. Indices in the second item are field_index values
of passing local edits. No parent edits appear there."""


# Editable positions retain all domain-specific ranges and shape constraints.
_EDITABLE = (
    ("placements", 1, -8, 15),
    ("slots", 4, -5, 9),
    ("roads", 2, 2, 11),
    ("fees", None, 1, 11),
    ("rectangles", 8, -5, 9),
    ("split", None, -5, 7),
    ("prices", None, 1, 8),
    ("cards", 1, -8, 16),
    ("arcs", 4, 1, 12),
    ("events", 3, -6, 12),
)


def _paths(rng, base, group):
    field, col, low, high = _EDITABLE[group]
    indices = rng.sample(range(len(base[field])), min(5, len(base[field])))
    paths = [[field, index] if col is None else [field, index, col] for index in indices]
    return paths, list(range(low, high))


def _build(problem, rng, level, group, variant, example=False):
    base = problem.draw(rng, level)
    paths, bounds = _paths(rng, base, group)
    chosen = rng.sample(bounds, 5)
    field = len(paths) - 1
    versions = [
        [4, 0, None, 0, False, [[0, chosen[0], None], [1, chosen[1], None]]],
        [9, 0, None, 0, False, [[0, chosen[2], None], [2, chosen[3], None]]],
        [10, 4, 9, 0, bool(variant), []],
        [15, 4, None, 0, False, [[0, chosen[4], None], [field, chosen[2], None]]],
        [18, 15, 10, 4, not variant, []],
    ]
    dossier = {"base": base, "fields": paths, "versions": versions, "queries": [10, 18]}
    computed = {}
    preliminary = _dossier(dossier, problem.solve, variant, computed)
    guard = _signal(preliminary[0][2]) % 11
    versions[2][5] = [[field, chosen[3], [11, guard]], [0, chosen[1], [11, (guard + 1) % 11]]]
    versions[4][5] = [[1, chosen[4], [7, _signal(preliminary[1][2]) % 7]]]
    if example:
        dossier["queries"] = [10, 0]
    else:
        dossier["queries"] = rng.sample([0, 4, 9, 10, 15, 18], 6)
    rng.shuffle(versions)
    return dossier, computed


def generate(seed):
    tasks = []
    for group, problem in enumerate(domain._PROBLEMS):
        for variant in range(2):
            identifier = f"P{group*2+variant+1:02d}"
            rng = seeded(seed, identifier)

            def batch(level, random_source, example=False):
                dossier, computed = _build(problem, random_source, level, group, variant, example)
                encoded = compact({"dossiers": [dossier]})
                expected = compact([_dossier(dossier, problem.solve, variant, computed)])
                if max(len(encoded.encode()), len(expected.encode())) > 60000:
                    raise ValueError(f"{identifier} exceeds sandbox case bounds")
                return {"input": encoded, "expected": expected}

            sample = batch(0, seeded(0, identifier, "example"), True)
            # Reserve larger fixtures for engines with ample per-input headroom.
            levels = (1, 1, 2, 2, 2, 2, 3, 3) if group in (1, 2, 4, 5, 6, 7, 9) else (1, 1, 1, 2, 2, 2, 2, 2)
            tests = [batch(level, rng) for level in levels]
            title = f"Output-dependent versions: {problem.name}"
            prompt = (
                title
                + "\n\n"
                + _RULES
                + "\n\nDOMAIN\n"
                + problem.contract
                + "\n\n"
                + problem.variants[variant]
                + f"\n\nPublic input\n{sample['input']}\n\nPublic output\n{sample['expected']}"
            )
            tasks.append(
                {
                    "id": identifier,
                    "title": title,
                    "category": "programming",
                    "version": "5.3",
                    "seed": seed,
                    "difficulty": "expert",
                    "prompt": prompt,
                    "max_tokens": 22000,
                    "timeout": 900,
                    "metadata": {
                        "task_type": "full_frontier",
                        "family": problem.solve.__name__[1:],
                        "hidden_test_count": len(tests),
                        "queries_per_test": 6,
                        "needs_docker": True,
                    },
                    "_tests": tests,
                    "_group": group,
                    "_variant": variant,
                    "_memory_mb": 192,
                }
            )
    return tasks


def reference(case):
    solver = domain._PROBLEMS[case["_group"]].solve
    return (
        inspect.getsource(solver)
        + "\n\n"
        + inspect.getsource(_signal)
        + "\n\n"
        + inspect.getsource(_dossier)
        + "\n\nimport json\n\ndef solve(data: str) -> str:\n"
        + f"    return json.dumps([_dossier(row, {solver.__name__}, {case['_variant']}) "
        + "for row in json.loads(data)['dossiers']], separators=(',', ':'))\n"
    )


def grade(case, response):
    return standard.grade(case, response)
