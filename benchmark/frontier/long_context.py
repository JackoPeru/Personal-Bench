"""Joint archive reconciliation with cutoff-specific records and repair planning."""

from itertools import combinations
import json
import random

from benchmark import reasoning as schema
from benchmark.long_context import _SIZES


def _accounts(records, scope, cutoff, opening):
    rows = [r for r in records if r["scope"] == scope]
    states = {}
    for row in rows:
        if row["kind"] == "review" and row["day"] <= cutoff:
            identity = row["receipt"]
            if identity not in states or (row["day"], row["seq"]) > (states[identity]["day"], states[identity]["seq"]):
                states[identity] = row
    grants = {}
    for row in rows:
        if row["kind"] == "grant":
            grants.setdefault(row["issuer"], []).append(row)
    winners = {}
    for row in rows:
        if row["kind"] != "entry" or row["day"] > cutoff:
            continue
        last_grant = max((grant for grant in grants.get(row["issuer"], []) if grant["day"] <= row["day"]),
                         key=lambda r: (r["day"], r["seq"]), default=None)
        review = states.get(row["receipt"])
        if last_grant is None or last_grant["status"] != "active" or review is None or review["status"] != "accept":
            continue
        entry = row["entry"]
        rank = (last_grant["authority"], row["revision"], row["day"], row["receipt"])
        if entry not in winners or rank > winners[entry][0]:
            winners[entry] = rank, row
    balances = dict(opening)
    for _, row in winners.values():
        balances[row["source"]] -= row["amount"]
        balances[row["target"]] += row["amount"]
    return balances, {k: row["receipt"] for k, (_, row) in winners.items()}


def _repair(snapshots, candidates, floors):
    valid = []
    for a, b in combinations(candidates, 2):
        if a["lane"] == b["lane"]:
            continue
        regions = []
        for balances in snapshots:
            copy = dict(balances)
            for move in (a, b):
                copy[move["source"]] -= move["amount"]
                copy[move["target"]] += move["amount"]
            regions.append(copy)
        gaps = [max(0, floors[key] - value) for state in regions for key, value in state.items()]
        ids = sorted((a["id"], b["id"]))
        valid.append((max(gaps), sum(gaps), a["fee"] + b["fee"], ids))
    severity, total, price, selected = min(valid)
    return {"moves": selected, "objective": [severity, total, price]}


_RULES = """Reconcile the exact named scope at TWO cutoffs. The archive is
unordered. Other scopes reuse the same receipt, entry and issuer names.
Ignore them throughout. Within the named scope:

- A receipt is admissible at a cutoff only if its latest review at or before
  that cutoff is accept, using largest (day,seq). No review means inadmissible.
- An entry record is usable only if its day <= cutoff, its receipt is admissible,
  and the issuer's latest grant on or BEFORE THE ENTRY DAY is active.
  Grants also order by (day,seq). Later grants do not rewrite old authority.
- Group usable records by entry ID. Keep the largest (grant authority,
  entry revision, entry day, receipt ID). Use lexicographic receipt ID on ties.
  Remove every other record. All amounts are integer units.
- Start at opening on each cutoff. Apply the winning source-to-target moves.
  Return the full balances and the entry-to-winning-receipt mapping.

Apply the same two candidate repairs to both reconstructed snapshots,
starting from a separate copy of each. Choose two different moves from
repairs with different lane labels. A move subtracts its amount from source
and adds it to target. Fees rank repairs and do not enter the balance.
For every account in both repaired snapshots calculate max(0, floor−balance).
Minimize the largest of these gaps, then their sum, then total repairs fees,
then the lexicographically smallest sorted pair of move IDs. Return exactly
{"answer":{"before":{"balances":{},"winners":{}},"after":{"balances":{},"winners":{}},
"repair":{"moves":[...],"objective":[largest_gap,total_gap,fees]}}}.
The first and second cutoffs define before and after. Archive position
and line order carry no evidence."""


def generate(seed):
    rng = random.Random(f"NOEMA/v5.2/L11/{seed}")
    scope = f"SC{rng.randrange(100,999)}"
    scopes = [scope] + [f"DEMO{n:02d}" for n in range(12)]
    accounts = list("ABCDE")
    opening = {key: rng.randrange(28, 54) for key in accounts}
    floors = {key: rng.randrange(2, 11) for key in accounts}
    cutoffs = [22, 44]
    records = []
    relevant = []

    for issuer in range(6):
        label = f"ISS{issuer}"
        relevant.extend([
            {"kind": "grant", "issuer": label, "day": 0, "seq": 0,
             "status": "active", "authority": rng.randrange(1, 7)},
            {"kind": "grant", "issuer": label, "day": rng.randrange(12, 21), "seq": 1,
             "status": rng.choice(("active", "active", "withdrawn")), "authority": rng.randrange(1, 7)},
            {"kind": "grant", "issuer": label, "day": rng.randrange(24, 33), "seq": 2,
             "status": "active", "authority": rng.randrange(2, 9)},
        ])
    n_entries = 15
    for i in range(n_entries):
        for rev in range(1, 5):
            receipt = f"REC{rng.randrange(1000,9999)}-{i}-{rev}"
            source, target = rng.sample(accounts, 2)
            day = 5 + 9 * (rev-1) + rng.randrange(8)
            relevant.append({"kind": "entry", "entry": f"E{i:02d}", "receipt": receipt, "day": day,
                             "issuer": f"ISS{rng.randrange(6)}", "revision": rev,
                             "source": source, "target": target, "amount": rng.randrange(2, 17)})
            relevant.extend([
                {"kind": "review", "receipt": receipt, "day": day+1, "seq": 0, "status": "accept"},
                {"kind": "review", "receipt": receipt, "day": day+rng.randrange(2, 9), "seq": 1,
                 "status": rng.choice(("accept", "reject", "accept"))},
                {"kind": "review", "receipt": receipt, "day": day+rng.randrange(9, 20), "seq": 2,
                 "status": rng.choice(("accept", "reject"))},
            ])
    relevant = [{**row, "scope": scope} for row in relevant]
    repairs = []
    for i in range(11):
        src, dst = rng.sample(accounts, 2)
        repairs.append({"id": f"M{i:02d}", "lane": i % 3, "source": src, "target": dst,
                        "amount": rng.randrange(3, 18), "fee": rng.randrange(0, 14)})
    for row in relevant:
        records.append(row)
        for decoy in rng.sample(scopes[1:], 2):
            altered = {**row, "scope": decoy}
            if row["kind"] == "entry":
                altered["amount"] += rng.randrange(2, 11)
                altered["revision"] += rng.randrange(0, 6)
            elif row["kind"] == "review":
                altered["status"] = rng.choice(("reject", "accept"))
            else:
                altered["authority"] += rng.randrange(1, 10)
            records.append(altered)
    rng.shuffle(records)
    snapshots = [_accounts(relevant, scope, cutoff, opening) for cutoff in cutoffs]
    assert snapshots == [_accounts(records, scope, cutoff, opening) for cutoff in cutoffs]
    answer = {key: {"balances": values, "winners": sources}
              for key, (values, sources) in zip(("before", "after"), snapshots)}
    answer["repair"] = _repair([balances for balances, _ in snapshots], repairs, floors)
    header = {"scope": scope, "cutoffs": cutoffs, "opening": opening, "floors": floors, "repairs": repairs}
    prompt = (_RULES + "\n\nHeader (JSON)\n" + json.dumps(header, separators=(",", ":"))
              + "\n\nBEGIN ARCHIVE (one JSON object per line)\n"
              + "\n".join(json.dumps(row, separators=(",", ":")) for row in records)
              + "\nEND ARCHIVE\n")
    return [{"id": "L11", "title": "Cross-scope ledger and joint repair",
             "category": "long_context", "version": "5.2-pilot2", "seed": seed, "difficulty": "expert",
             "prompt": prompt, "max_tokens": 13000, "timeout": 600,
             "metadata": {"task_type": "private_frontier_pilot", "family": "two_cutoff_reconciliation",
                          "target_tokens": _SIZES[10], "document_chars": len(prompt),
                          "archive_entries": len(records)}, "_answer": answer}]


def reference(case):
    return schema.reference({**case, "category": "reasoning"})


def grade(case, response):
    return schema.grade({**case, "category": "reasoning"}, response)
