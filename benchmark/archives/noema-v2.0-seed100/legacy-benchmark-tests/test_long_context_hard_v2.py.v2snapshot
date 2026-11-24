"""Adversarial, PUBLIC-ONLY audit of NOEMA long-context integrity v1.4.

No model inference, Docker or execution of generated code. This verifier uses
the archive text only; it does not call the private _verified_records/_solve or
inspect _facts/_params to reconstruct expected answers. Legacy per-task
business semantics are independently implemented in the contract test helper.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re

import pytest

from backend.core.catalog import public_case
from benchmark import long_context as lc
from benchmark.tests.test_long_context_contract import _visible_answer


_AUX = {"RECORD_DOCKET", "DOCKET_SIGNER", "SIGNER_EVENT", "RECORD_EVENT"}
_OFFICIAL_SHA = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
_TOKENIZER = (
    Path(__file__).resolve().parents[2] /
    ".validation" / "acceptance-recovery" / "tokenizer-qwen38" / "tokenizer.json"
)


def _parse_records(prompt: str) -> list[dict[str, str]]:
    parsed = []
    for line in prompt.splitlines():
        if not line.startswith("Entry "):
            continue
        fields = line.split(" | ")
        assert len(fields) >= 3
        record = {"kind": fields[1]}
        for field in fields[2:]:
            name, value = field.split("=", 1)
            assert name not in record
            record[name] = value
        parsed.append(record)
    return parsed


def _latest(records: list[dict[str, str]], *, key: str, field: str,
            cutoff: int) -> dict[str, str]:
    """Build a temporal index independently of the generator's implementation."""
    accepted = {}
    for item in records:
        when = int(item["day"])
        if when > cutoff:
            continue
        actor = item[key]
        if actor not in accepted or when > int(accepted[actor]["day"]):
            accepted[actor] = item
    return {actor: item[field] for actor, item in accepted.items()}


def authenticated_public_rows(prompt: str, *,
                              omit: str = "",
                              ignore_future: bool = False) -> list[dict[str, str]]:
    """Two separate index joins + two separately latest-as-of decisions."""
    rows = _parse_records(prompt)
    value = re.search(r"INTEGRITY RULE \(proof cutoff day (\d+)\)", prompt)
    assert value is not None
    cutoff = int(value.group(1))
    if ignore_future:
        cutoff = 1_000_000
    record_to_docket = {
        item["record"]: item["docket"]
        for item in rows if item["kind"] == "RECORD_DOCKET"
    }
    docket_to_signer = {
        item["docket"]: item["signer"]
        for item in rows if item["kind"] == "DOCKET_SIGNER"
    }
    signer_state = _latest(
        [item for item in rows if item["kind"] == "SIGNER_EVENT"],
        key="signer", field="state", cutoff=cutoff,
    )
    record_decision = _latest(
        [item for item in rows if item["kind"] == "RECORD_EVENT"],
        key="record", field="decision", cutoff=cutoff,
    )
    admissible = []
    for row in rows:
        if row["kind"] in _AUX or "record" not in row:
            continue
        record = row["record"]
        docket = record_to_docket.get(record)
        signer = docket_to_signer.get(docket)
        trusted = signer_state.get(signer) == "trusted"
        accepted = record_decision.get(record) == "accept"
        if (trusted or omit == "signer") and (accepted or omit == "record"):
            admissible.append({
                field: value for field, value in row.items()
                if field != "record"
            })
    return admissible


def public_business_document(prompt: str, verified: list[dict[str, str]]) -> str:
    """Render only verified factual rows, preserving the original task question."""
    header = prompt.split("BEGIN ARCHIVE\n", 1)[0]
    # The historical business solver deliberately knows nothing about the
    # integrity challenge. Remove only the added rule from the question.
    start = header.index(" INTEGRITY RULE (")
    end = header.index("\nAnswer with ONLY", start)
    header = header[:start] + header[end:] + "BEGIN ARCHIVE\n"
    rows = [
        "Entry %05d | %s | %s\n" % (
            index, row["kind"],
            " | ".join(field + "=" + value for field, value in row.items()
                       if field != "kind"),
        )
        for index, row in enumerate(verified, 1)
    ]
    return header + "".join(rows) + "END ARCHIVE\n"


def independent_answer(prompt: str):
    """Resolve admissibility from PUBLIC evidence, then business logic."""
    document = public_business_document(
        prompt, authenticated_public_rows(prompt),
    )
    return _visible_answer(document)


@pytest.mark.parametrize(
    "seed", (0, 1, 2, 3, 10, 42, 100, 2026, 9013, 14459, 99999),
)
def test_all_fifteen_public_dossiers_independently_reconstruct(seed: int):
    cases = lc.generate(seed)
    assert len(cases) == 15
    for case in cases:
        visible = public_case(case)
        assert visible["version"] == "1.4"
        assert not any(name.startswith("_") for name in visible)
        assert "record=REC" in visible["prompt"]
        assert all(tag in visible["prompt"] for tag in _AUX)
        verified = authenticated_public_rows(visible["prompt"])
        assert verified
        expected = json.loads(lc.reference(case))["answer"]
        found = independent_answer(visible["prompt"])
        assert found == expected, (seed, case["id"], expected, found)
        graded = lc.grade(case, json.dumps({"answer": found}))
        assert (graded["status"], graded["score"]) == ("graded", 1.0)
        assert lc.grade(case, "not JSON")["status"] == "invalid"


def test_both_temporal_chains_are_logically_necessary_and_competing():
    """Skipping either chain admits a contradictory competing business fact."""
    for seed in range(12):
        for case in lc.generate(seed):
            prompt = case["prompt"]
            both = authenticated_public_rows(prompt)
            no_signer = authenticated_public_rows(prompt, omit="signer")
            no_record = authenticated_public_rows(prompt, omit="record")
            assert len(both) >= 4, (seed, case["id"])
            assert len(no_signer) > len(both), (seed, case["id"], "signer")
            assert len(no_record) > len(both), (seed, case["id"], "record")
            assert len(no_signer) != len(_parse_records(prompt))
            assert {x["kind"] for x in both}.issubset(
                {x["kind"] for x in no_signer}
            )
            certified_raw = [
                r for r in _parse_records(prompt)
                if r["kind"] not in _AUX and "record" in r
            ]
            assert len(certified_raw) > len(both)
            links = {r["record"] for r in _parse_records(prompt)
                     if r["kind"] == "RECORD_DOCKET"}
            assert len(links) >= len(both)
            assert sum(row["record"] in links for row in certified_raw) >= len(both)


def test_close_match_counterevidence_and_future_corrections():
    values = Counter()
    for seed in range(12):
        for case in lc.generate(seed):
            rows = _parse_records(case["prompt"])
            valid = authenticated_public_rows(case["prompt"])
            assert valid
            cutoff = int(re.search(
                r"INTEGRITY RULE \(proof cutoff day (\d+)\)", case["prompt"]
            ).group(1))
            candidate_rows = [
                r for r in rows if r["kind"] not in _AUX and "record" in r
            ]
            # For each verified row, a contradictory candidate exists with
            # every non-answer-bearing field identical.
            for actual in valid:
                actual_kind = actual["kind"]
                protected = lc._ANSWER_FIELDS[actual_kind]
                if actual_kind == "CONFIG_EVENT" and actual.get("config") == "NONE":
                    protected = "day"
                assert any(
                    item["kind"] == actual_kind and item.get(protected) != actual[protected]
                    and all(
                        item.get(key) == value
                        for key, value in actual.items() if key != protected
                    )
                    for item in candidate_rows
                ), (seed, case["id"], actual_kind)
            for kind in ("SIGNER_EVENT", "RECORD_EVENT"):
                events = [r for r in rows if r["kind"] == kind]
                values[(kind, "before")] += sum(int(r["day"]) <= cutoff for r in events)
                values[(kind, "after")] += sum(int(r["day"]) > cutoff for r in events)
    for kind in ("SIGNER_EVENT", "RECORD_EVENT"):
        assert values[(kind, "before")] > 50
        assert values[(kind, "after")] > 50


def test_simple_proof_shortcuts_do_not_solve_hard_dossiers():
    """Actual output attacks: skip signer, skip review, ignore proof cutoff."""
    wins = Counter()
    attempts = 0
    for seed in range(25):
        for case in lc.generate(seed):
            question = case["prompt"]
            target = json.loads(lc.reference(case))["answer"]
            attempts += 1
            for variant in ("signer", "record", "ignore_future"):
                try:
                    rows = authenticated_public_rows(
                        question,
                        omit=variant if variant != "ignore_future" else "",
                        ignore_future=variant == "ignore_future",
                    )
                    guessed = _visible_answer(public_business_document(question, rows))
                except (AssertionError, IndexError, KeyError, ValueError):
                    # Duplicate or disconnected facts leave the naive method
                    # unable to determine a unique answer: scored failure.
                    guessed = None
                wins[variant] += guessed == target
    # The baselines are fully deterministic and public-prompt-only.
    assert attempts == 375
    assert all(wins[name] < attempts * 0.4 for name in
               ("signer", "record", "ignore_future")), wins


def test_l05_negative_certificate_requires_disproving_positive_decoys():
    # "INSUFFICIENT_DATA" is no longer a trivial absence search. Both
    # accepted and insufficient scenarios contain signed-looking certificates
    # for the queried gate; two must be rejected by DIFFERENT proof chains.
    outcomes = Counter()
    for seed in range(40):
        case = lc.generate(seed)[4]
        prompt = case["prompt"]
        verified = authenticated_public_rows(prompt)
        project = re.search(r"For project (PROJECT\d+)", prompt).group(1)
        plan = next(r["plan"] for r in verified
                    if r["kind"] == "PROJECT_PLAN" and r["project"] == project)
        gate = next(r["gate"] for r in verified
                    if r["kind"] == "PLAN_GATE" and r["plan"] == plan)
        unverified_sufficient = [
            r for r in _parse_records(prompt)
            if r["kind"] == "CERTIFICATE" and r["gate"] == gate
            and r["signed"] == "yes"
        ]
        actual_sufficient = [
            r for r in verified
            if r["kind"] == "CERTIFICATE" and r["gate"] == gate
            and r["signed"] == "yes"
        ]
        assert len(unverified_sufficient) >= 2
        assert len(actual_sufficient) in (0, 1)
        expected = json.loads(lc.reference(case))["answer"]
        outcomes["insufficient" if expected == "INSUFFICIENT_DATA"
                 else "sufficient"] += 1
        assert independent_answer(prompt) == expected
    assert outcomes["sufficient"] >= 5
    assert outcomes["insufficient"] >= 5


@pytest.mark.parametrize("seed", (0, 42, 100, 2026))
def test_nominal_tiers_stay_stable_with_optional_official_base_tokenizer(seed: int):
    if not _TOKENIZER.is_file():
        pytest.skip("Official reference tokenizer unavailable (no downloads performed)")
    lib = pytest.importorskip("tokenizers")
    assert sha256(_TOKENIZER.read_bytes()).hexdigest() == _OFFICIAL_SHA
    tokenizer = lib.Tokenizer.from_file(str(_TOKENIZER))
    for case in lc.generate(seed):
        visible = public_case(case)
        target = visible["metadata"]["target_tokens"]
        count = len(tokenizer.encode(visible["prompt"], add_special_tokens=False).ids)
        assert 0.9 * target <= count <= 1.1 * target, (
            seed, case["id"], target, count
        )


def test_seed_determinism_and_reference_shape_preservation():
    for seed in (0, 42, 100, 2026):
        first = lc.generate(seed)
        second = lc.generate(seed)
        assert [public_case(c) for c in first] == [public_case(c) for c in second]
        for case in first:
            i = case["_index"]
            original = lc._make_task(i, random.Random(
                "NOEMA:L%02d:seed:%d" % (i, seed)
            ))
            baseline = lc._solve(i, original[1], original[2])
            now = json.loads(lc.reference(case))["answer"]
            assert type(baseline) is type(now)
            assert baseline == now
            assert case["metadata"]["document_chars"] == len(case["prompt"])
            assert case["metadata"]["archive_entries"] >= len(case["_facts"])
