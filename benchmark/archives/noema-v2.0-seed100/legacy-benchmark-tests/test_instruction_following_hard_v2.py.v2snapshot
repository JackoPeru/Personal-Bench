"""Independent public-input checks and negative/metamorphic cases for I01-I05 v2."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timedelta
import json
import math
import unittest

from benchmark import instruction_following as ins


SEEDS = (0, 1, 2, 7, 13, 31, 63, 100, 101, 263, 999, 20261118, 2**32)


def input_from_prompt(case: dict) -> dict:
    before, rest = case["prompt"].split("INPUT_JSON_START\n", 1)
    payload, after = rest.split("\nINPUT_JSON_END", 1)
    assert before and after and "_oracle" not in payload
    return json.loads(payload)


def independent_i01(source: dict) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in source["rows"]:
        key = "".join(c.upper() for c in row["sku"] if c not in " -")
        groups[key].append(row)
    items = []
    for sku, group in groups.items():
        posted = [row for row in group if row["status"] == "posted"]
        units = sum(
            int(row["qty"]) * (1 if row["direction"] == "in" else -1)
            for row in posted
        )
        if units <= 0:
            continue
        last = max(posted, key=lambda row: row["seq"])
        items.append({
            "sku": sku, "balance": units, "posted_rows": len(posted),
            "category": last["category"].strip().lower(),
        })
    items = sorted(items, key=lambda item: (-item["balance"], item["sku"]))
    return {
        "items": items,
        "excluded_count": len(groups) - len(items),
        "total_balance": sum(item["balance"] for item in items),
    }


def independent_i02(source: dict) -> dict:
    indexes = {line["id"]: line for line in source["lines"]}
    cancelled = sorted({
        c["target"] for c in source["cancellations"]
        if c["state"] == "posted" and c["target"] in indexes
    })
    sums = defaultdict(lambda: {"net": 0, "lines": 0, "fees": 0})
    ignored = 0
    for line in source["lines"]:
        if line["state"] == "draft" or line["id"] in cancelled:
            ignored += 1
            continue
        key = line["category"].lower().replace(" ", "").strip()
        raw = line["qty"] * line["unit_cents"] - line["rebate_cents"]
        charge = line["kind"] == "charge"
        fee = math.ceil(raw * 3 / 100) if charge and line["region"] == "foreign" else 0
        sums[key]["net"] += raw + fee if charge else -raw
        sums[key]["lines"] += 1
        sums[key]["fees"] += fee
    groups = [{
        "category": key, "net_cents": value["net"],
        "line_count": value["lines"], "fee_cents": value["fees"],
    } for key, value in sums.items()]
    groups.sort(key=lambda line: (-line["net_cents"], line["category"]))
    return {
        "groups": groups, "net_total_cents": sum(x["net_cents"] for x in groups),
        "ignored_count": ignored, "cancelled_ids": cancelled,
    }


def independent_i03(source: dict) -> dict:
    grouped = defaultdict(list)
    for row in source["contacts"]:
        grouped[row["id"]].append(row)
    kept = []
    dropped = []
    for identifier in sorted(grouped):
        row = sorted(grouped[identifier], key=lambda x: x["revision"])[-1]
        if not (row["consent"] and row["enabled"] and not row["blocked"]):
            dropped.append(identifier)
            continue
        name, domain = row["email"].strip().lower().split("@", 1)
        name = name.partition("+")[0]
        numbers = "".join(filter(str.isdigit, row["phone"]))
        kept.append({
            "id": identifier, "email_masked": name[:1] + "****" + name[-1:] + "@" + domain,
            "phone_masked": "***-***-" + numbers[-4:],
            "region": row["region"].strip().upper(),
        })
    kept.sort(key=lambda x: (x["region"], x["id"]))
    regions = Counter(x["region"] for x in kept)
    return {
        "contacts": kept, "dropped_ids": dropped,
        "regions": [
            {"region": name, "count": count}
            for name, count in sorted(regions.items(), key=lambda x: (-x[1], x[0]))
        ],
    }


def independent_i04(source: dict) -> dict:
    weekdays = ["lun", "mar", "mer", "gio", "ven", "sab", "dom"]
    result = []
    counts = defaultdict(lambda: {"starts": 0, "minutes": 0})
    for row in source["events"]:
        if row["cancelled"]:
            continue
        local = datetime.strptime(row["utc"], "%Y-%m-%dT%H:%MZ")
        local += timedelta(minutes=row["offset_minutes"])
        finish = local + timedelta(minutes=row["duration_minutes"])
        day = local.date().isoformat()
        counts[day]["starts"] += 1
        # Independent minute-by-minute oracle, separate from the interval splitter.
        for minute in range(row["duration_minutes"]):
            at = local + timedelta(minutes=minute)
            counts[at.date().isoformat()]["minutes"] += 1
        shift = "weekend" if local.weekday() in (5, 6) else (
            "night" if local.hour in (22, 23, 0, 1, 2, 3, 4, 5) else "day"
        )
        result.append({
            "id": row["id"], "start": local.strftime("%Y-%m-%d %H:%M"),
            "end": finish.strftime("%Y-%m-%d %H:%M"),
            "weekday": weekdays[local.weekday()], "shift": shift,
        })
    result.sort(key=lambda x: (x["start"], x["id"]))
    return {
        "events": result,
        "days": [{"date": day, **counts[day]} for day in sorted(counts)],
        "cancelled_count": sum(1 for row in source["events"] if row["cancelled"]),
    }


def independent_i05(source: dict) -> dict:
    entries = defaultdict(list)
    for row in source["changes"]:
        entries[row["key"].replace(" ", "").upper()].append(row)
    scores = []
    state_counts = Counter()
    grade_counts = {"pass": 0, "review": 0, "fail": 0}
    for key in sorted(entries):
        history = sorted(entries[key], key=lambda x: x["revision"])
        number = 0
        for change in history:
            if change["op"] == "set":
                number = change["value"]
            else:
                number += change["value"]
        final = history[-1]
        state_counts[final["state"]] += 1
        if final["state"] != "live":
            continue
        score = sorted((0, number, 100))[1]
        if final["locked"]:
            label = "review"
        elif score >= source["threshold"]:
            label = "pass"
        elif score >= source["threshold"] - source["margin"]:
            label = "review"
        else:
            label = "fail"
        grade_counts[label] += 1
        scores.append({
            "key": key, "score": score,
            "revision": final["revision"], "grade": label,
        })
    order = {"pass": 0, "review": 1, "fail": 2}
    scores.sort(key=lambda item: (order[item["grade"]], -item["score"], item["key"]))
    return {
        "records": scores, "active_count": state_counts["live"],
        "hold_count": state_counts["hold"], "void_count": state_counts["void"],
        "score_total": sum(x["score"] for x in scores),
        "grade_counts": grade_counts,
    }


INDEPENDENT = {
    "I01": independent_i01, "I02": independent_i02,
    "I03": independent_i03, "I04": independent_i04,
    "I05": independent_i05,
}


class InstructionHardV2(unittest.TestCase):
    def test_public_input_independently_recomputes_oracle(self):
        seen = {key: set() for key in INDEPENDENT}
        for seed in SEEDS:
            first = ins.generate(seed)
            self.assertEqual(first, ins.generate(seed))
            self.assertEqual([c["id"] for c in first], list(INDEPENDENT))
            for case in first:
                with self.subTest(seed=seed, test=case["id"]):
                    self.assertEqual(case["version"], "2.0")
                    self.assertEqual(case["metadata"]["response_format"], "strict_json")
                    public = input_from_prompt(case)
                    answer = INDEPENDENT[case["id"]](public)
                    self.assertEqual(answer, json.loads(ins.reference(case)))
                    self.assertEqual(ins.grade(case, json.dumps(answer))["score"], 1.0)
                    seen[case["id"]].add(json.dumps(answer, sort_keys=True))
                    self.assertNotIn(ins.reference(case), case["prompt"])
        self.assertTrue(all(len(values) >= 8 for values in seen.values()))

    def test_branch_coverage_and_length_budget(self):
        excluded_by_seed = set()
        cancelled_by_seed = set()
        dropped_by_seed = set()
        state_by_seed = set()
        grades_by_seed = set()
        for seed in SEEDS:
            batch = {c["id"]: c for c in ins.generate(seed)}
            i1 = input_from_prompt(batch["I01"])
            self.assertEqual(len(i1["rows"]), 27)
            self.assertTrue(any(x["status"] == "draft" for x in i1["rows"]) or
                            any(x["status"] == "void" for x in i1["rows"]))
            self.assertGreaterEqual(batch["I01"]["_oracle"]["excluded_count"], 2)
            included = {x["sku"] for x in batch["I01"]["_oracle"]["items"]}
            excluded_by_seed.add(tuple(sorted(set(f"K{i:02d}X" for i in range(1, 10)) - included)))
            self.assertGreaterEqual(len(input_from_prompt(batch["I02"])["cancellations"]), 7)
            self.assertEqual(len(batch["I02"]["_oracle"]["cancelled_ids"]), 4)
            lines = {row["id"]: row for row in input_from_prompt(batch["I02"])["lines"]}
            self.assertEqual(
                sum(lines[target]["state"] == "draft"
                    for target in batch["I02"]["_oracle"]["cancelled_ids"]), 1,
            )
            cancelled_by_seed.add(tuple(batch["I02"]["_oracle"]["cancelled_ids"]))
            self.assertEqual(len(batch["I03"]["_oracle"]["dropped_ids"]), 3)
            dropped_by_seed.add(tuple(batch["I03"]["_oracle"]["dropped_ids"]))
            state_by_seed.add(tuple(sorted(x["id"] for x in input_from_prompt(batch["I04"])["events"]
                                           if x["cancelled"])))
            start_dates = {e["start"][:10] for e in batch["I04"]["_oracle"]["events"]}
            day_dates = {d["date"] for d in batch["I04"]["_oracle"]["days"]}
            self.assertGreater(len(day_dates), 1)
            self.assertTrue(day_dates >= start_dates)
            self.assertTrue(any(d["starts"] == 0 and d["minutes"] > 0
                                for d in batch["I04"]["_oracle"]["days"]) or
                            any(d["minutes"] > 270 for d in batch["I04"]["_oracle"]["days"]))
            fifth = batch["I05"]["_oracle"]
            self.assertEqual(sum(fifth["grade_counts"].values()), 6)
            self.assertTrue(all(count > 0 for count in fifth["grade_counts"].values()))
            grades_by_seed.add(tuple(fifth["grade_counts"].values()))
            self.assertEqual((fifth["void_count"], fifth["hold_count"]), (1, 1))
            for c in batch.values():
                self.assertLessEqual(len(ins.reference(c)), c["max_tokens"] * 4)
        self.assertGreaterEqual(len(excluded_by_seed), 4)
        self.assertGreaterEqual(len(cancelled_by_seed), 4)
        self.assertGreaterEqual(len(dropped_by_seed), 4)
        self.assertGreaterEqual(len(state_by_seed), 4)
        self.assertGreaterEqual(len(grades_by_seed), 2)

    def test_mutations_change_computed_answer_for_each_case(self):
        for seed in (0, 7, 100, 263, 999, 20261118):
            for case in ins.generate(seed):
                original = input_from_prompt(case)
                changed = deepcopy(original)
                cid = case["id"]
                if cid == "I01":
                    chosen = case["_oracle"]["items"][0]["sku"]
                    row = next(x for x in changed["rows"] if
                               "".join(c.upper() for c in x["sku"] if c not in " -") == chosen
                               and x["status"] == "posted")
                    row["status"] = "draft"
                elif cid == "I02":
                    selected = case["_oracle"]["cancelled_ids"][0]
                    next(x for x in changed["cancellations"]
                         if x["target"] == selected)["state"] = "draft"
                elif cid == "I03":
                    retained = case["_oracle"]["contacts"][0]["id"]
                    row = next(x for x in changed["contacts"] if x["id"] == retained
                               and x["revision"] == 2)
                    row["blocked"] = True
                elif cid == "I04":
                    next(x for x in changed["events"] if not x["cancelled"])["duration_minutes"] += 1
                else:
                    chosen = next(x["key"] for x in case["_oracle"]["records"]
                                  if x["grade"] == "pass")
                    row = next(x for x in changed["changes"]
                               if x["key"].replace(" ", "").upper() == chosen
                               and x["revision"] == 4)
                    row["locked"] = True
                old = INDEPENDENT[cid](original)
                new = INDEPENDENT[cid](changed)
                with self.subTest(seed=seed, case=cid):
                    self.assertNotEqual(old, new)
                    self.assertEqual(old, case["_oracle"])
                    self.assertLess(ins.grade(case, json.dumps(new))["score"], 1.0)

    def test_ignored_inputs_are_metamorphically_invariant(self):
        for seed in (0, 7, 100, 263, 999, 20261118):
            for case in ins.generate(seed):
                payload = input_from_prompt(case)
                changed = deepcopy(payload)
                cid = case["id"]
                if cid == "I01":
                    ignored = next(row for row in changed["rows"]
                                   if row["status"] != "posted")
                    ignored["category"] = "NON USARE"
                    ignored["qty"] = "99999"
                    ignored["seq"] = 999999
                elif cid == "I02":
                    ignored = next(c for c in changed["cancellations"] if c["state"] == "draft")
                    ignored["target"] = "L99"
                elif cid == "I03":
                    ignored = next(row for row in changed["contacts"] if row["revision"] == 1)
                    ignored["consent"] = not ignored["consent"]
                    ignored["blocked"] = not ignored["blocked"]
                    ignored["enabled"] = not ignored["enabled"]
                elif cid == "I04":
                    ignored = next(row for row in changed["events"] if row["cancelled"])
                    ignored["duration_minutes"] += 800
                    ignored["offset_minutes"] += 120
                else:
                    ignored = next(row for row in changed["changes"] if row["revision"] == 1)
                    ignored["state"] = "void" if ignored["state"] != "void" else "live"
                    ignored["locked"] = not ignored["locked"]
                with self.subTest(seed=seed, case=cid):
                    self.assertEqual(INDEPENDENT[cid](payload), INDEPENDENT[cid](changed))
                    self.assertEqual(INDEPENDENT[cid](changed), case["_oracle"])

    def test_shortcuts_and_incorrect_json_never_score_full(self):
        zeros = {"items": [], "groups": [], "contacts": [], "events": [], "records": []}
        old_references = {c["id"]: ins.reference(c) for c in ins.generate(0)}
        for seed in (1, 7, 100, 263, 20261118):
            for case in ins.generate(seed):
                cid = case["id"]
                reference = json.loads(ins.reference(case))
                wrong = deepcopy(reference)
                first_key = next(iter(wrong))
                wrong[first_key] = None
                for response in (
                    json.dumps(wrong),
                    json.dumps({**reference, "explanation": "wrong"}),
                    json.dumps(zeros),
                    old_references[cid],
                    "{}",
                ):
                    with self.subTest(seed=seed, case=cid):
                        self.assertLess(ins.grade(case, response)["score"], 1.0)
                self.assertEqual(ins.grade(case, '{"a":1,"a":2}')["status"], "invalid")
                self.assertEqual(ins.grade(case, '{"value":NaN}')["status"], "invalid")
                markdown = chr(96) * 3 + "json\n" + ins.reference(case) + "\n" + chr(96) * 3
                self.assertEqual(ins.grade(case, markdown)["status"], "invalid")

    def test_deep_order_type_and_completeness_constraints(self):
        for case in ins.generate(100):
            correct = json.loads(ins.reference(case))
            array_name = {
                "I01": "items", "I02": "groups", "I03": "contacts",
                "I04": "events", "I05": "records",
            }[case["id"]]
            array = correct[array_name]
            self.assertGreater(len(array), 1)
            reordered = deepcopy(correct)
            reordered[array_name] = list(reversed(reordered[array_name]))
            self.assertLess(ins.grade(case, json.dumps(reordered))["score"], 1.0)
            changed_type = deepcopy(correct)
            for key, value in changed_type.items():
                if type(value) is int:
                    changed_type[key] = True
                    break
            else:
                changed_type[array_name][0] = {}
            self.assertLess(ins.grade(case, json.dumps(changed_type))["score"], 1.0)
            lost_row = deepcopy(correct)
            lost_row[array_name].pop()
            self.assertLess(ins.grade(case, json.dumps(lost_row))["score"], 1.0)


if __name__ == "__main__":
    unittest.main()
