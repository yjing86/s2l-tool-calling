"""Second exploratory pass: less common metrics, discover-then-replicate.

Protocol (fixed before computing):
  * Every metric below is computed for A, B, C on three panels.
  * discovery  = round-2 reserved 1,500 requests, 25% budget, seeds 42-46.
    C-B and C-A are tested for every metric; Holm correction over all of them.
  * validation = independently selected and trained 10%-budget models, same
    1,500 requests, seeds 42-46. A discovery finding counts only if it is
    Holm-significant in discovery AND the same sign with p < 0.05 here.
  * legacy     = the same 25% models on the earlier 2,000-request test set
    (not independent training; reported for context).
Everything is printed, whichever method wins.

Run from the repository root: python3 claude/niche_metrics.py
"""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "local/runpod/repo/local"
HOLD = R / "followup/round2/holdout-evaluation/predictions"
SEEDS = (42, 43, 44, 45, 46)
DATE = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}")
B_BOOT = 3000


def find(base, prefix):
    hits = [p for p in base.iterdir() if p.is_dir() and (p.name == prefix or p.name.startswith(prefix + "-step"))]
    assert len(hits) == 1, (base, prefix, hits)
    return hits[0] / "predictions.jsonl"


PANELS = {
    "discovery": dict(test=ROOT / "local/followup/holdout-v2/test.jsonl",
                      model=lambda m, s: HOLD / f"s{s}-{m}" / "predictions.jsonl",
                      base=HOLD / "base/predictions.jsonl",
                      full=HOLD / "full-s42-step500/predictions.jsonl"),
    "validation": dict(test=ROOT / "local/followup/holdout-v2/test.jsonl",
                       model=lambda m, s: ROOT / f"local/followup/round3/output/predictions/s{s}-{m}10/predictions.jsonl",
                       base=HOLD / "base/predictions.jsonl",
                       full=HOLD / "full-s42-step500/predictions.jsonl"),
    "legacy": dict(test=ROOT / "local/prepared/test.jsonl",
                   model=lambda m, s: find(R / ("course-run/evaluation/test" if s <= 44 else "followup/round2/evaluation/test"), f"s{s}-{m}"),
                   base=find(R / "course-run/evaluation/test", "base"),
                   full=find(R / "full-reference/evaluation/test", "full-s42-step500")),
}

train_functions = set()
for line in (ROOT / "local/prepared/train.jsonl").open():
    row = json.loads(line)
    for m in row["messages"]:
        for c in m.get("tool_calls") or []:
            train_functions.add(c["function"]["name"])


def load(path):
    return {r["id"]: r for r in map(json.loads, Path(path).open())}


def gold(row):
    return [m for m in row["messages"] if m["role"] == "assistant"][-1]["tool_calls"][0]["function"]


def type_ok(value, kind):
    return {"string": isinstance(value, str),
            "integer": isinstance(value, int) and not isinstance(value, bool),
            "number": isinstance(value, (int, float)) and not isinstance(value, bool),
            "boolean": isinstance(value, bool),
            "array": isinstance(value, list),
            "object": isinstance(value, dict)}.get(kind, True)


def kind_of(v):
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "num"
    if isinstance(v, str):
        return "str"
    return "compound"


NAN = float("nan")


def metrics(row, test, base_ok, full_ok):
    g = gold(test)
    tools = {t["function"]["name"]: t["function"]["parameters"] for t in test["tools"]}
    user = " ".join(m["content"] for m in test["messages"] if m["role"] == "user").lower()
    calls = row.get("parsed") or []
    call = calls[0] if len(calls) == 1 else None
    schema = tools.get(call["name"]) if call else None
    out = {"complete_call": float(row["correct"]),
           "shorter_output(-tokens)": -float(row["output_tokens"])}
    if call and schema:
        props, args = schema.get("properties", {}), call["arguments"]
        known = set(args) <= set(props)
        req = set(schema.get("required", [])) <= set(args)
        enums = [k for k in args if k in props and "enum" in props[k]]
        enum_ok = all(args[k] in props[k]["enum"] for k in enums)
        types = all(type_ok(v, props[k].get("type")) for k, v in args.items() if k in props)
        out["schema_valid_call"] = float(known and req and enum_ok and types)
        out["no_key_outside_schema"] = float(known)
        out["required_keys_present"] = float(req)
        out["enum_values_valid"] = float(enum_ok) if enums else NAN
        strings = [v for v in args.values() if isinstance(v, str) and v.strip()]
        out["string_values_grounded_in_prompt"] = (
            np.mean([v.lower() in user for v in strings]) if strings else NAN)
    else:
        for k in ("schema_valid_call", "no_key_outside_schema", "required_keys_present"):
            out[k] = 0.0
        out["enum_values_valid"] = NAN
        out["string_values_grounded_in_prompt"] = NAN
    # Per-value correctness by reference type (only when the tool is right).
    tool_ok = row["reason"] in ("correct", "argument")
    bad = {p[0] for _, p in row.get("argument_errors", []) if p} if tool_ok else set()
    gschema = tools[g["name"]].get("properties", {})
    groups = {"str": [], "num": [], "bool": [], "compound": [], "enum": [], "date": []}
    for k, v in g["arguments"].items():
        ok = float(tool_ok and k not in bad)
        groups[kind_of(v)].append(ok)
        if "enum" in gschema.get(k, {}):
            groups["enum"].append(ok)
        if isinstance(v, str) and DATE.match(v):
            groups["date"].append(ok)
    for k, vals in groups.items():
        out[f"value_acc_{k}"] = np.mean(vals) if vals else NAN
    out["learned_on_base_failures"] = float(row["correct"]) if not base_ok else NAN
    out["retained_on_base_successes"] = float(row["correct"]) if base_ok else NAN
    out["agrees_with_full_data_model"] = float(row["correct"] == full_ok)
    seen = g["name"] in train_functions
    out["complete_on_seen_function"] = float(row["correct"]) if seen else NAN
    out["complete_on_unseen_function"] = float(row["correct"]) if not seen else NAN
    return out


def build(panel):
    cfg = PANELS[panel]
    tests = load(cfg["test"])
    ids = sorted(tests)
    base, full = load(cfg["base"]), load(cfg["full"])
    names, vals = None, {}
    for m in "ABC":
        arr = None
        for si, s in enumerate(SEEDS):
            rows = load(cfg["model"](m, s))
            assert set(rows) == set(ids), (panel, m, s)
            per = [metrics(rows[i], tests[i], base[i]["correct"], full[i]["correct"]) for i in ids]
            names = list(per[0])
            if arr is None:
                arr = np.full((len(SEEDS), len(ids), len(names)), np.nan)
            arr[si] = [[p[n] for n in names] for p in per]
        vals[m] = arr
    # Seed stability: does a request get the same correctness verdict in all 5 seeds?
    for m in "ABC":
        cc = vals[m][:, :, names.index("complete_call")]
        stable = (cc.min(axis=0) == cc.max(axis=0)).astype(float)
        vals[m] = np.concatenate([vals[m], np.broadcast_to(stable, cc.shape)[:, :, None]], axis=2)
    names = names + ["same_verdict_all_5_seeds"]
    return ids, names, vals


def compare(x, y, rng):
    """x, y: seeds x requests (nan = not applicable). Mean over seeds of per-seed mean diffs."""
    def stat(cols):
        return np.nanmean(x[:, cols], axis=1) - np.nanmean(y[:, cols], axis=1)
    n = x.shape[1]
    per_seed = stat(np.arange(n))
    boots = np.array([np.nanmean(stat(rng.integers(0, n, n))) for _ in range(B_BOOT)])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    p = min(1.0, 2 * min(np.nanmean(boots <= 0), np.nanmean(boots >= 0)))
    return np.nanmean(per_seed), lo, hi, p, per_seed


def holm(ps):
    order, out, running = np.argsort(ps), np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


def scale(name):
    return 1.0 if name.startswith("shorter_output") else 100.0


results = {}
for panel in PANELS:
    rng = np.random.default_rng(7)
    ids, names, vals = build(panel)
    rows = []
    for k, name in enumerate(names):
        for a, b in (("C", "B"), ("C", "A")):
            est, lo, hi, p, ps = compare(vals[a][:, :, k], vals[b][:, :, k], rng)
            f = scale(name)
            n_app = int(np.isfinite(vals["C"][0, :, k]).sum())
            means = {m: f * np.nanmean(vals[m][:, :, k]) for m in "ABC"}
            rows.append(dict(metric=name, cmp=f"{a}-{b}", n=n_app, means=means, diff=f * est,
                             lo=f * lo, hi=f * hi, p=p, seeds_pos=int((ps > 0).sum())))
    for r, h in zip(rows, holm(np.array([r["p"] for r in rows]))):
        r["p_holm"] = h
    results[panel] = rows

print("Units: percentage points, except shorter_output in tokens (positive = C shorter).")
for panel, rows in results.items():
    print(f"\n=== {panel} ({len(rows)} comparisons, Holm within panel) ===")
    print(f"{'metric':36} {'cmp':4} {'n':>5} {'A':>7} {'B':>7} {'C':>7} {'diff':>7} {'CI95':>17} {'p':>6} {'holm':>6} +s")
    for r in rows:
        m = r["means"]
        print(f"{r['metric']:36} {r['cmp']:4} {r['n']:5} {m['A']:7.2f} {m['B']:7.2f} {m['C']:7.2f} {r['diff']:+7.2f} "
              f"[{r['lo']:+7.2f},{r['hi']:+7.2f}] {r['p']:6.3f} {r['p_holm']:6.3f} {r['seeds_pos']}/5")

print("\n=== Verdict: discovery Holm < 0.05 and validation same sign with p < 0.05 ===")
val = {(r["metric"], r["cmp"]): r for r in results["validation"]}
leg = {(r["metric"], r["cmp"]): r for r in results["legacy"]}
any_hit = False
for r in results["discovery"]:
    if r["p_holm"] < 0.05:
        v, l = val[(r["metric"], r["cmp"])], leg[(r["metric"], r["cmp"])]
        ok = np.sign(v["diff"]) == np.sign(r["diff"]) and v["p"] < 0.05
        any_hit |= ok and r["diff"] > 0
        print(f"{r['metric']:36} {r['cmp']}  discovery {r['diff']:+.2f} (holm {r['p_holm']:.3f})  "
              f"validation {v['diff']:+.2f} (p {v['p']:.3f})  legacy {l['diff']:+.2f} (p {l['p']:.3f})  "
              f"-> {'REPLICATED' if ok else 'not replicated'}")
print("Any replicated advantage for C:", any_hit)
Path(__file__).with_name("niche_metrics.json").write_text(json.dumps(results, indent=1, default=float))
