"""Error-type breakdown of existing reserved-test predictions (1,500 requests, seeds 42-46)."""
import json
import math
import statistics as st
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
    for kind, keypath in r.get("argument_errors") or []:
        if kind == "value":
            out.add("wrong_value")
        elif kind == "type":
            out.add("type")
        elif kind == "key":
            # The scorer emits a key difference only after matching one function
            # call and reaching an object present in both argument trees.
            parent = r["parsed"][0]["arguments"]
            for part in keypath[:-1]:
                parent = parent[part]
            out.add("extra_key" if keypath[-1] in parent else "missing_key")
    return out

CATS = ["wrong_value", "missing_key", "extra_key", "type", "function", "parse_or_count"]
METHODS = ["A", "B", "C", "Full"]


def counts(rows):
    result = {key: 0 for key in CATS}
    result["correct"] = sum(row["correct"] for row in rows)
    for row in rows:
        for category in classify(row):
            result[category] += 1
    return result


def contrast(table, left, right, category):
    differences = [table[left][seed][category] - table[right][seed][category] for seed in SEEDS]
    mean = st.mean(differences)
    half_width = T4 * st.stdev(differences) / math.sqrt(len(SEEDS))
    return {"per_seed": differences, "mean": mean, "ci95": [mean - half_width, mean + half_width]}


def main(output=ROOT / "results/followup/reserve-error-types.json"):
    table = {}
    reserved_ids = None
    for method in METHODS:
        table[method] = {}
        for seed in SEEDS:
            source = path(method, seed)
            with source.open() as stream:
                rows = [json.loads(line) for line in stream]
            ids = {row["id"] for row in rows}
            if len(rows) != 1500 or len(ids) != 1500:
                raise ValueError(f"Expected 1,500 unique reserved requests in {source}")
            if reserved_ids is None:
                reserved_ids = ids
            elif ids != reserved_ids:
                raise ValueError(f"Reserved request IDs do not match in {source}")
            table[method][seed] = counts(rows)

    categories = ["correct", *CATS]
    totals = {method: {key: sum(run[key] for run in table[method].values()) for key in categories}
              for method in METHODS}
    contrasts = {f"{left}-{right}": {key: contrast(table, left, right, key) for key in categories}
                 for left, right in [("B", "A"), ("C", "A"), ("C", "B"), ("Full", "A")]}
    output.write_text(json.dumps({"totals": totals, "per_seed": table, "contrasts": contrasts}, indent=1))
    print("Totals over five seeds and 1,500 requests (a request can have multiple error types):")
    for method, values in totals.items():
        print(f"  {method:5s}", values)
    for name, values in contrasts.items():
        print(name, {key: (round(row["mean"], 1), [round(x, 1) for x in row["ci95"]])
                     for key, row in values.items()})


if __name__ == "__main__":
    main()
