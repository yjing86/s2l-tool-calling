"""Why do B and C over-select noisy examples? Look inside the K-means clusters.

S2L draws the same quota from every cluster (round robin), so a small cluster
is taken whole. This script, for the seed-42 25% and 10% selections:
  * per cluster: size, number selected, selection rate, strict-noise rate,
    and mean per-token loss at the first and last proxy checkpoints;
  * how much of each method's excess noise (vs the pool rate) comes from
    clusters that were taken whole;
  * whether noisy examples have the 'stays high' trajectory shape.
Strict noise = a fabricated identifier value, or a date whose year is >= 2
years from the system date and not written by the user (dataset_noise_audit.py).

Run from the repository root: python3 claude/cluster_mechanism.py
"""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "local/runpod/repo/local/course-run/scores"
STEPS = (0, 10, 30, 80, 250)
ID_KEY = re.compile(r"(^|_)(id|ids|token|key|code|number|num|account|email|phone|password|url|uuid|sku|isbn)$")

pool = {r["id"]: r for r in map(json.loads, (ROOT / "local/prepared/train.jsonl").open())}


def gold(r):
    return [x for x in r["messages"] if x["role"] == "assistant"][-1]["tool_calls"][0]["function"]


def strict_noise(r):
    u = " ".join(m["content"] for m in r["messages"] if m["role"] == "user")
    s = " ".join(m["content"] for m in r["messages"] if m["role"] == "system")
    y = re.search(r"(\d{4})/", s)
    y = int(y.group(1)) if y else None
    for k, v in gold(r)["arguments"].items():
        if not isinstance(v, str) or not v.strip() or v.lower() in u.lower():
            continue
        d = re.match(r"^(\d{4})-\d{2}-\d{2}", v)
        if d and y and abs(int(d.group(1)) - y) >= 2 and d.group(1) not in u:
            return True
        if not d and ID_KEY.search(k.lower()):
            return True
    return False


noise = {i: strict_noise(r) for i, r in pool.items()}
pool_rate = 100 * np.mean(list(noise.values()))

# Per-token losses by field at each checkpoint.
loss = {f: {} for f in ("all", "function", "value")}
for step in STEPS:
    for row in map(json.loads, (SCORES / f"step-{step}.jsonl").open()):
        for f in loss:
            n = row[f + "_tokens"]
            loss[f].setdefault(row["id"], []).append(row[f + "_sum"] / n if n else np.nan)


def traj(ids, f):
    return np.array([loss[f][i] for i in ids])


print(f"Pool strict-noise rate: {pool_rate:.2f}% of {len(pool)}")
noisy_ids = [i for i in pool if noise[i]]
clean_ids = [i for i in pool if not noise[i]]
for f in ("all", "value"):
    a, b = np.nanmean(traj(noisy_ids, f), axis=0), np.nanmean(traj(clean_ids, f), axis=0)
    print(f"  mean {f:5} loss per token by step {STEPS}: noisy {np.round(a, 3).tolist()}  clean {np.round(b, 3).tolist()}"
          f"  -> remaining at step 250: noisy {a[-1] / a[0]:.0%} of step 0, clean {b[-1] / b[0]:.0%}")

for budget, path in (("25%", ROOT / "local/runpod/repo/local/course-run/selection/42/selection.json"),
                     ("10%", ROOT / "local/followup/round3/selection/42/selection.json")):
    rep = json.loads(path.read_text())
    print(f"\n===== seed 42, budget {budget} (size {rep['size']}) =====")
    for method in ("B", "C"):
        clusters = rep["clustering"][method]["clusters"]
        sel_total = sum(c["selected"] for c in clusters)
        excess_whole = excess_all = 0.0
        print(f"--- {method}: {len(clusters)} clusters, {sel_total} drawn from clusters ---")
        print(f"{'size':>5} {'drawn':>5} {'rate':>6} {'noise%':>7} {'all loss s0->s250':>20} {'value loss s0->s250':>21}")
        for c in sorted(clusters, key=lambda c: -c["size"]):
            ids = c["ids"]
            nr = 100 * np.mean([noise[i] for i in ids])
            ta, tv = np.nanmean(traj(ids, "all"), axis=0), np.nanmean(traj(ids, "value"), axis=0)
            expected_noisy = c["selected"] * nr / 100          # drawn uniformly within the cluster
            excess = expected_noisy - c["selected"] * pool_rate / 100
            excess_all += excess
            if c["selected"] == c["size"]:
                excess_whole += excess
            print(f"{c['size']:5} {c['selected']:5} {c['selected'] / c['size']:6.0%} {nr:7.1f} "
                  f"{ta[0]:9.3f} -> {ta[-1]:7.3f} {tv[0]:10.3f} -> {tv[-1]:7.3f}"
                  + ("   <- taken whole" if c["selected"] == c["size"] else ""))
        print(f"  expected excess noisy examples vs pool rate: {excess_all:+.1f} "
              f"({100 * excess_all / sel_total:+.2f} pp of the clustered draw); from whole-taken clusters: {excess_whole:+.1f}")

Path(__file__).with_name("cluster_mechanism.txt").write_text("see stdout\n")
