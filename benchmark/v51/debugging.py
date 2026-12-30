"""Private regression groups selected against checked-in behavioral mutants."""

import json
import random

from benchmark import debugging as domain
from benchmark.v5 import debugging as journals


_SIGNAL_DESCRIPTION = ("signal is the sum of ALL integers in\n"
                       "the result recursively (object values and array entries, excluding booleans).")
_TYPED_SIGNAL = ("signal recursively sums contributions from integer values and text values.\n"
                 "Each integer contributes its signed value, each string contributes the sum of its Unicode code points, "
                 "true contributes 1, and false, null or any non-integer JSON number contributes 0. For arrays recurse over entries. "
                 "For objects recurse over values only, excluding property names.")
_JOURNAL = journals._JOURNAL.replace(_SIGNAL_DESCRIPTION, _TYPED_SIGNAL)


def _signal(value):
    if type(value) is int or type(value) is bool:
        return int(value)
    if type(value) is str:
        return sum(map(ord, value))
    if type(value) is dict:
        return sum(_signal(entry) for entry in value.values())
    if type(value) is list:
        return sum(_signal(entry) for entry in value)
    return 0


def _entry(raw):
    namespace = {}
    # Only the benchmark-authored mutants are compiled here. Submissions still
    # run exclusively via the normal sandbox grader.
    exec(compile(raw, "<trusted-debugging-mutant>", "exec"), namespace)
    return namespace["solve"]


def _key(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _coverage(encoded, expected, mutants):
    mask = 0
    for i, candidate in enumerate(mutants):
        try:
            different = _key(json.loads(candidate(encoded))) != expected
        except Exception:
            different = True
        if different:
            mask |= 1 << i
    return mask


def _adapt(base, seed):
    identifier = base["id"]
    rng = random.Random(f"NOEMA/v5.1/{identifier}/differential/{seed}")
    mutants = [_entry(source) for source in base["_negative_mutants"]]
    all_mutants = (1 << len(mutants)) - 1
    bank = []
    seen = set()

    def evaluate(record):
        return domain._oracle(identifier, record)

    def add(journal, truth):
        key = _key({"tests": [journal]})
        if key in seen:
            return
        seen.add(key)
        bank.append((journal, truth, _coverage(key, _key([truth]), mutants)))

    for journal, truth in zip(base["_hidden_tests"], base["_hidden_expected"]):
        add(journal, truth)

    group_masks, hidden, expected = [], [], []
    attempt = 0
    for group_size in (5, 5, 5, 5, 3):
        group = []
        covered = 0
        while len(group) < group_size:
            needed = all_mutants ^ covered
            best = max(bank, key=lambda row: (row[2] & needed).bit_count(), default=None)
            # If no candidate adds coverage, draw additional counterexamples
            # before filling the remaining slot. Preserve deterministic work.
            for _ in range(10):
                if best is not None and (not needed or best[2] & needed):
                    break
                records = [domain._random_test(identifier, rng, slot + attempt) for slot in range(4)]
                attempt += 4
                journal = journals._make_journal(records, [evaluate(record) for record in records], rng, signal=_signal)
                add(journal, journals._journal(journal, evaluate, signal=_signal))
                best = max(bank, key=lambda row: (row[2] & needed).bit_count(), default=None)
            bank.remove(best)
            group.append(best[0])
            expected.append(best[1])
            covered |= best[2]
        if len(_key({"tests": group}).encode()) >= 60000:
            raise ValueError(f"{identifier} differential fixture exceeds capacity")
        hidden.extend(group)
        group_masks.append(covered)
    return {**base, "version": "5.1", "_hidden_tests": hidden, "_hidden_expected": expected,
            "_mutation_group_masks": group_masks,
            "metadata": {**base["metadata"], "private_suite": "differential_regression_groups"}}


def generate(seed):
    if _JOURNAL == journals._JOURNAL:
        raise ValueError("Missing typed signal contract")
    return [_adapt(case, seed) for case in journals.generate(seed, signal=_signal, journal_contract=_JOURNAL)]


reference = journals.reference


def grade(case, response):
    return journals.grade(case, response)
