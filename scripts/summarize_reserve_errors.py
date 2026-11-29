"""Error-type breakdown of existing reserved-test predictions (1,500 requests, seeds 42-46)."""
import json, math, statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R2 = ROOT / "local/runpod/repo/local/followup/round2/holdout-evaluation/predictions"
R3 = ROOT / "local/followup/round3/output/predictions"
SEEDS = [42, 43, 44, 45, 46]
T4 = 2.7764451051977987  # t(0.975, df=4)

def path(method, seed):
    if method == "Full":
        return R2 / "full-s42-step125/predictions.jsonl" if seed == 42 else R3 / f"s{seed}-full25/predictions.jsonl"
    return R2 / f"s{seed}-{method}/predictions.jsonl"

def classify(r):
    """Set of error types present in one prediction."""
    out = set()
    if r["correct"]:
        return out
    if r["reason"] in ("parse", "count"):
        out.add("parse_or_count")
    elif r["reason"] == "function":
        out.add("function")
    pred = {}
    for c in r.get("parsed") or []:
        pred.update(c.get("arguments") or {})
    for kind, keypath in r.get("argument_errors") or []:
        if kind == "value":
            out.add("wrong_value")
        elif kind == "type":
            out.add("type")
        elif kind == "key":
            top = keypath[0] if keypath else None
            out.add("extra_key" if top in pred else "missing_key")
    return out

CATS = ["wrong_value", "missing_key", "extra_key", "type", "function", "parse_or_count"]
data = {}
for m in ["A", "B", "C", "Full"]:
    for s in SEEDS:
        rows = [json.loads(l) for l in open(path(m, s))]
        assert len(rows) == 1500
        rows.sort(key=lambda r: r["id"])
        data[m, s] = rows

def counts(m, s):
    c = {k: 0 for k in CATS}
    c["correct"] = sum(r["correct"] for r in data[m, s])
    for r in data[m, s]:
        for k in classify(r):
            c[k] += 1
    return c

table = {m: {s: counts(m, s) for s in SEEDS} for m in ["A", "B", "C", "Full"]}

def contrast(left, right, cat):
    d = [table[left][s][cat] - table[right][s][cat] for s in SEEDS]
    m = st.mean(d); sd = st.stdev(d); h = T4 * sd / math.sqrt(5)
    return {"per_seed": d, "mean": m, "ci95": [m - h, m + h]}

res = {"totals": {m: {k: sum(table[m][s][k] for s in SEEDS) for k in ["correct"] + CATS} for m in table},
       "per_seed": table,
       "contrasts": {f"{l}-{r}": {c: contrast(l, r, c) for c in ["correct"] + CATS}
                     for l, r in [("B", "A"), ("C", "A"), ("C", "B"), ("Full", "A")]}}
# Of requests whose error is a wrong value, how often does at least one value appear verbatim in the request? (descriptive)
out = ROOT / "results/followup/reserve-error-types.json"
out.write_text(json.dumps(res, indent=1))
print("totals over 5 seeds x 1,500 requests (requests with >=1 error of each type):")
for m, v in res["totals"].items():
    print(f"  {m:5s}", v)
for name, c in res["contrasts"].items():
    print(name, {k: (round(z['mean'], 1), [round(x, 1) for x in z['ci95']]) for k, z in c.items()})
