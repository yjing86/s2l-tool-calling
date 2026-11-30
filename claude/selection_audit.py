"""Audit the selected training subsets themselves (no training needed).

Check 1 - diversity/coverage of each subset:
  distinct reference functions, function-frequency entropy, max repeats of one
  function, share of reserved test requests whose function appears in the
  subset, mean pairwise word-Jaccard of user requests (lower = more varied).
Check 2 - are the selected reference answers faithful to the user's words?
  share of reference string argument values found verbatim (case-insensitive)
  in the user message, and share of examples where all such values are found.
Then relate subset properties to the trained models' test behaviour across the
30 subsets (3 methods x 5 seeds x 2 budgets).

Run from the repository root: python3 claude/selection_audit.py
"""
import itertools
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "local/runpod/repo/local"
HOLD = R / "followup/round2/holdout-evaluation/predictions"
SEEDS = (42, 43, 44, 45, 46)
WORD = re.compile(r"[a-z0-9']+")


def subset_path(budget, m, s):
    if budget == "10%":
        return ROOT / f"local/followup/round3/selection/{s}/{m}.jsonl"
    if s <= 44:
        return R / f"course-run/selection/{s}/{m}.jsonl"
    return ROOT / f"local/followup/round2/selection/{s}/{m}.jsonl"


def pred_path(budget, m, s):
    if budget == "10%":
        return ROOT / f"local/followup/round3/output/predictions/s{s}-{m}10/predictions.jsonl"
    return HOLD / f"s{s}-{m}/predictions.jsonl"


def gold(row):
    return [x for x in row["messages"] if x["role"] == "assistant"][-1]["tool_calls"][0]["function"]


def user_text(row):
    return " ".join(x["content"] for x in row["messages"] if x["role"] == "user").lower()


def grounding(row, args):
    text = user_text(row)
    vals = [v for v in args.values() if isinstance(v, str) and v.strip()]
    return [v.lower() in text for v in vals]


pool = {r["id"]: r for r in map(json.loads, (ROOT / "local/prepared/train.jsonl").open())}
test = [json.loads(l) for l in (ROOT / "local/followup/holdout-v2/test.jsonl").open()]
test_funcs = [gold(r)["name"] for r in test]
words = {i: set(WORD.findall(user_text(r))) for i, r in pool.items()}
rng = np.random.default_rng(0)


def describe(ids):
    rows = [pool[i] for i in ids]
    funcs = Counter(gold(r)["name"] for r in rows)
    n = len(rows)
    ent = -sum(c / n * math.log2(c / n) for c in funcs.values())
    covered = set(funcs)
    g = [grounding(r, gold(r)["arguments"]) for r in rows]
    flat = [x for gi in g for x in gi]
    pairs = [tuple(rng.choice(ids, 2, replace=False)) for _ in range(3000)]
    jac = np.mean([len(words[a] & words[b]) / max(1, len(words[a] | words[b])) for a, b in pairs])
    return {
        "n": n,
        "distinct_functions": len(funcs),
        "function_entropy_bits": ent,
        "max_repeats_one_function": max(funcs.values()),
        "test_requests_function_covered_pct": 100 * np.mean([f in covered for f in test_funcs]),
        "mean_pairwise_word_jaccard": jac,
        "gold_strings_grounded_pct": 100 * np.mean(flat),
        "examples_fully_grounded_pct": 100 * np.mean([all(gi) for gi in g if gi]),
        "mean_arguments": np.mean([len(gold(r)["arguments"]) for r in rows]),
    }


def model_behaviour(path):
    rows = [json.loads(l) for l in path.open()]
    by_id = {r["id"]: r for r in test}
    grounded = []
    for r in rows:
        calls = r.get("parsed") or []
        if len(calls) == 1:
            grounded += grounding(by_id[r["id"]], calls[0]["arguments"])
    return {"model_complete_call_pct": 100 * np.mean([r["correct"] for r in rows]),
            "model_strings_grounded_pct": 100 * np.mean(grounded)}


records = []
for budget in ("25%", "10%"):
    for m in "ABC":
        for s in SEEDS:
            ids = [json.loads(l)["id"] for l in subset_path(budget, m, s).open()]
            assert len(set(ids)) == len(ids) and set(ids) <= set(pool)
            rec = {"budget": budget, "method": m, "seed": s, **describe(ids),
                   **model_behaviour(pred_path(budget, m, s))}
            records.append(rec)

# Random-subset reference distribution from the pool itself (per budget size).
all_ids = list(pool)
pool_desc = describe(all_ids)

keys = [k for k in records[0] if k not in ("budget", "method", "seed")]
print("Means over 5 seeds (min..max). Pool-wide reference in brackets where meaningful.\n")
for budget in ("25%", "10%"):
    print(f"=== budget {budget} ===")
    print(f"{'property':38} " + " ".join(f"{m:>22}" for m in "ABC"))
    for k in keys:
        cells = []
        for m in "ABC":
            v = np.array([r[k] for r in records if r["budget"] == budget and r["method"] == m])
            cells.append(f"{v.mean():9.2f} ({v.min():.2f}..{v.max():.2f})")
        print(f"{k:38} " + " ".join(f"{c:>22}" for c in cells))
    print()
print("Whole 4,000-example pool:",
      {k: round(float(v), 2) for k, v in pool_desc.items() if k in ("gold_strings_grounded_pct", "examples_fully_grounded_pct", "mean_pairwise_word_jaccard")})

# Paired seed-level differences for the two checks.
print("\nPer-seed differences (C-B, C-A, B-A), mean and count of seeds > 0:")
for budget in ("25%", "10%"):
    for k in ("distinct_functions", "test_requests_function_covered_pct", "function_entropy_bits",
              "gold_strings_grounded_pct", "examples_fully_grounded_pct"):
        get = lambda m: np.array([r[k] for r in records if r["budget"] == budget and r["method"] == m])
        out = []
        for a, b in (("C", "B"), ("C", "A"), ("B", "A")):
            d = get(a) - get(b)
            out.append(f"{a}-{b} {d.mean():+7.2f} ({int((d > 0).sum())}/5)")
        print(f"  {budget} {k:38} " + "   ".join(out))

# Link subset properties to model behaviour across all 30 subsets, and within budget.
print("\nPearson r across subsets (all 30 / within 25% / within 10%):")
pairs = [("gold_strings_grounded_pct", "model_strings_grounded_pct"),
         ("gold_strings_grounded_pct", "model_complete_call_pct"),
         ("test_requests_function_covered_pct", "model_complete_call_pct"),
         ("distinct_functions", "model_complete_call_pct")]
for x, y in pairs:
    rs = []
    for sel in (lambda r: True, lambda r: r["budget"] == "25%", lambda r: r["budget"] == "10%"):
        xs = np.array([r[x] for r in records if sel(r)])
        ys = np.array([r[y] for r in records if sel(r)])
        rs.append(np.corrcoef(xs, ys)[0, 1])
    print(f"  {x:36} -> {y:28} " + " / ".join(f"{v:+.2f}" for v in rs))

Path(__file__).with_name("selection_audit.json").write_text(json.dumps(
    {"records": records, "pool": pool_desc}, indent=1, default=float))
