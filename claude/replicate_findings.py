"""Check the two Holm-significant exploratory findings on panels not used to find them.

Findings from exploratory_metrics.py (round-2 reserved 1,500 requests, 25% budget):
  no_extra_key   C-B = +1.48 pp   (C adds fewer unrequested argument keys)
  no_missing_key C-B = -0.91 pp   (C omits more reference argument keys)
Only these two, plus correct_tool and complete_call for context, are tested here.

Panels:
  legacy-2000 : same 25% models (seeds 42-46), the earlier 2,000-request test set
  budget-10   : independently selected and trained 10% models (seeds 42-46), same 1,500 requests
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "local/runpod/repo/local"
SEEDS = (42, 43, 44, 45, 46)


def find(base, prefix):
    hits = sorted(p for p in base.glob(prefix + "*") if p.is_dir())
    hits = [p for p in hits if p.name == prefix or p.name.startswith(prefix + "-step")]
    assert len(hits) == 1, (base, prefix, hits)
    return hits[0] / "predictions.jsonl"


def legacy(m, s):
    base = R / ("course-run/evaluation/test" if s <= 44 else "followup/round2/evaluation/test")
    return find(base, f"s{s}-{m}")


def budget10(m, s):
    return ROOT / f"local/followup/round3/output/predictions/s{s}-{m}10/predictions.jsonl"


PANELS = {
    "legacy-2000": (ROOT / "local/prepared/test.jsonl", legacy),
    "budget-10": (ROOT / "local/followup/holdout-v2/test.jsonl", budget10),
}
METRICS = ("complete_call", "correct_tool", "no_extra_key", "no_missing_key")


def gold_args(row):
    return [m for m in row["messages"] if m["role"] == "assistant"][-1]["tool_calls"][0]["function"]["arguments"]


def score(row, gold):
    tool_ok = row["reason"] in ("correct", "argument")
    errs = row.get("argument_errors", []) if tool_ok else []
    keys = [p for k, p in errs if k == "key" and len(p) == 1]
    missing = sum(p[0] in gold for p in keys)
    extra = len(keys) - missing
    return (float(row["correct"]), float(tool_ok), float(tool_ok and extra == 0), float(tool_ok and missing == 0))


rng = np.random.default_rng(1)
for panel, (test_path, locate) in PANELS.items():
    tests = {r["id"]: r for r in map(json.loads, test_path.open())}
    ids = sorted(tests)
    vals = {}
    for m in "ABC":
        arr = np.zeros((len(SEEDS), len(ids), len(METRICS)))
        for si, s in enumerate(SEEDS):
            rows = {r["id"]: r for r in map(json.loads, locate(m, s).open())}
            assert set(rows) == set(ids), (panel, m, s)
            for j, i in enumerate(ids):
                arr[si, j] = score(rows[i], set(gold_args(tests[i])))
        vals[m] = arr
    print(f"\n{panel}: {len(ids)} requests x {len(SEEDS)} seeds")
    boot = rng.integers(0, len(ids), size=(4000, len(ids)))
    for k, name in enumerate(METRICS):
        for a, b in (("C", "B"), ("C", "A")):
            d = vals[a][:, :, k] - vals[b][:, :, k]          # seeds x requests
            per_seed = 100 * d.mean(axis=1)
            boots = 100 * d[:, boot].mean(axis=2).mean(axis=0)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
            means = " ".join(f"{m}={100 * vals[m][:, :, k].mean():.2f}" for m in "ABC")
            print(f"  {name:15} {a}-{b} {per_seed.mean():+6.2f} [{lo:+.2f},{hi:+.2f}] p={p:.3f} "
                  f"seeds+={int((per_seed > 0).sum())}/5  ({means})")
