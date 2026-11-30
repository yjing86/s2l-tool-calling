"""Exploratory sub-metrics on the round-2 reserved 1,500 requests (post hoc).

The metric list below was fixed before any of these numbers were computed.
All metrics and strata are reported, whichever method wins. P values are
two-sided paired bootstrap over requests (the same resample for every seed),
Holm-corrected across every comparison in the table.

Run from the repository root: python3 claude/exploratory_metrics.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "local/runpod/repo/local/followup/round2/holdout-evaluation/predictions"
TEST = ROOT / "local/followup/holdout-v2/test.jsonl"
SEEDS = (42, 43, 44, 45, 46)
METHODS = ("A", "B", "C")
COMPARISONS = (("C", "B"), ("C", "A"), ("B", "A"))
B_BOOT = 4000

tests = {r["id"]: r for r in map(json.loads, TEST.open())}
ids = sorted(tests)


def gold_call(row):
    return [m for m in row["messages"] if m["role"] == "assistant"][-1]["tool_calls"][0]["function"]


def is_nested(v):
    return isinstance(v, (list, dict))


# Request-level descriptors (from the reference call and prompt only).
desc = {}
for i in ids:
    g = gold_call(tests[i])
    args = g["arguments"]
    desc[i] = {
        "n_args": len(args),
        "nested": any(is_nested(v) for v in args.values()),
        "n_tools": len(tests[i]["tools"]),
        "arg_chars": len(json.dumps(args)),
        "gold_keys": set(args),
    }


def score(row, d):
    reason = row["reason"]
    tool_ok = reason in ("correct", "argument")
    errs = row.get("argument_errors", []) if tool_ok else []
    top = {}
    for kind, path in errs:
        if path:
            top.setdefault(path[0], set()).add(kind)
    gold = d["gold_keys"]
    # A top-level key error is missing if the key is in the reference, extra otherwise.
    missing = sum(1 for kind, path in errs if kind == "key" and len(path) == 1 and path[0] in gold)
    extra = sum(1 for kind, path in errs if kind == "key" and len(path) == 1 and path[0] not in gold)
    value_ok = [k for k in gold if k not in top] if tool_ok else []
    return {
        "complete_call": float(row["correct"]),
        "valid_format": float(reason != "parse"),
        "single_call": float(reason not in ("parse", "count")),
        "correct_tool": float(tool_ok),
        "args_correct_given_tool": float(row["correct"]) if tool_ok else np.nan,
        "key_set_exact": float(tool_ok and missing == 0 and extra == 0),
        "arg_partial_credit": (len(value_ok) / len(gold) if gold else float(tool_ok)),
        "no_missing_key": float(tool_ok and missing == 0),
        "no_extra_key": float(tool_ok and extra == 0),
        "no_type_error": float(tool_ok and not any(k == "type" for k, _ in errs)),
    }


METRICS = list(score({"reason": "parse", "correct": False}, desc[ids[0]]))

# STRATA on complete-call accuracy, defined from the reference/prompt only.
# Every request offers the same number of tools, so no tool-count strata.
assert len({desc[i]["n_tools"] for i in ids}) == 1
q_chars = np.quantile([desc[i]["arg_chars"] for i in ids], [1 / 3, 2 / 3])
STRATA = {
    "args=0-1": lambda d: d["n_args"] <= 1,
    "args=2": lambda d: d["n_args"] == 2,
    "args=3": lambda d: d["n_args"] == 3,
    "args>=4": lambda d: d["n_args"] >= 4,
    "nested args": lambda d: d["nested"],
    "flat args": lambda d: not d["nested"],
    "short args": lambda d: d["arg_chars"] <= q_chars[0],
    "mid args": lambda d: q_chars[0] < d["arg_chars"] <= q_chars[1],
    "long args": lambda d: d["arg_chars"] > q_chars[1],
}

# values[method][metric] -> array (seeds, requests)
values = {m: {k: np.full((len(SEEDS), len(ids)), np.nan) for k in METRICS} for m in METHODS}
for m in METHODS:
    for s_i, s in enumerate(SEEDS):
        rows = {r["id"]: r for r in map(json.loads, (PRED / f"s{s}-{m}" / "predictions.jsonl").open())}
        assert set(rows) == set(ids)
        for j, i in enumerate(ids):
            for k, v in score(rows[i], desc[i]).items():
                values[m][k][s_i, j] = v

rng = np.random.default_rng(0)
boot_idx = rng.integers(0, len(ids), size=(B_BOOT, len(ids)))


def compare(x, y, mask=None):
    """Mean over seeds of per-seed (x - y), in percentage points, with bootstrap CI and p."""
    cols = np.arange(len(ids)) if mask is None else np.flatnonzero(mask)
    def stat(c):
        dx = np.nanmean(x[:, c], axis=1) - np.nanmean(y[:, c], axis=1)
        return 100 * dx.mean(), 100 * dx
    est, per_seed = stat(cols)
    sub = cols[rng.integers(0, len(cols), size=(B_BOOT, len(cols)))]
    boots = np.array([stat(b)[0] for b in sub])
    p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return est, lo, hi, p, per_seed


rows = []
for k in METRICS:
    for a, b in COMPARISONS:
        est, lo, hi, p, ps = compare(values[a][k], values[b][k])
        rows.append(("metric", k, f"{a}-{b}", est, lo, hi, p, ps,
                     {m: 100 * np.nanmean(values[m][k]) for m in METHODS}, len(ids)))
for name, f in STRATA.items():
    mask = np.array([f(desc[i]) for i in ids])
    for a, b in COMPARISONS:
        est, lo, hi, p, ps = compare(values[a]["complete_call"], values[b]["complete_call"], mask)
        rows.append(("stratum", name, f"{a}-{b}", est, lo, hi, p, ps,
                     {m: 100 * np.nanmean(values[m]["complete_call"][:, mask]) for m in METHODS},
                     int(mask.sum())))

# Holm correction over every comparison reported.
order = np.argsort([r[6] for r in rows])
holm = np.empty(len(rows))
running = 0.0
for rank, idx in enumerate(order):
    running = max(running, min(1.0, (len(rows) - rank) * rows[idx][6]))
    holm[idx] = running

# Seed noise reference: spread of A across seeds.
seed_sd = {k: 100 * np.nanmean(values["A"][k], axis=1).std(ddof=1) for k in METRICS}

out = []
for r, h in zip(rows, holm):
    kind, name, comp, est, lo, hi, p, ps, means, n = r
    out.append({"kind": kind, "name": name, "comparison": comp, "n_requests": n,
                "means_pct": {m: round(v, 2) for m, v in means.items()},
                "diff_pp": round(est, 2), "ci95": [round(lo, 2), round(hi, 2)],
                "p_raw": round(p, 4), "p_holm": round(float(h), 4),
                "per_seed_pp": [round(float(x), 2) for x in ps],
                "seeds_positive": int((ps > 0).sum())})
Path(__file__).with_name("exploratory_metrics.json").write_text(json.dumps(
    {"comparisons": len(rows), "bootstrap": B_BOOT, "seed_sd_A_pp": {k: round(v, 2) for k, v in seed_sd.items()},
     "results": out}, indent=1))

print(f"{len(rows)} comparisons; Holm-corrected. Seed SD of A (pp): "
      + ", ".join(f"{k}={v:.2f}" for k, v in seed_sd.items()))
print(f"{'kind':8} {'name':24} {'cmp':4} {'n':>5} {'A':>6} {'B':>6} {'C':>6} {'diff':>6} {'CI95':>15} {'p':>6} {'pHolm':>6} +seeds")
for o in out:
    m = o["means_pct"]
    print(f"{o['kind']:8} {o['name']:24} {o['comparison']:4} {o['n_requests']:5} {m['A']:6.2f} {m['B']:6.2f} {m['C']:6.2f} "
          f"{o['diff_pp']:+6.2f} [{o['ci95'][0]:+6.2f},{o['ci95'][1]:+6.2f}] {o['p_raw']:6.3f} {o['p_holm']:6.3f} {o['seeds_positive']}/5")
