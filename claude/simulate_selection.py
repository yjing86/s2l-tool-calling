"""CPU-only simulation of selection variants from the existing proxy trajectories.

No model is trained. Every variant uses the project's own scores (5 checkpoints of
Qwen3.5-0.8B), the same K-means settings and seeds, and differs only in:
  allocation   equal  - same quota per cluster (S2L, the study's B and C)
               prop   - quota proportional to cluster size
               cap    - equal quota, but no cluster sampled above 2x the overall rate
  filter       none, or drop the 10% of candidates whose proxy loss is still highest
               at the last checkpoint (uses loss only, never the noise labels).
The subsets are then audited (noise, coverage, faithfulness, difficulty).
Reproduction check: B and C with equal allocation must equal the archived subsets.

Run from the repository root with the pinned CPU env:
    local/followup/cpu-env/bin/python claude/simulate_selection.py
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "local/runpod/repo/local/course-run/scores"
STEPS = (0, 10, 30, 80, 250)
SEEDS = (42, 43, 44, 45, 46)
ID_KEY = re.compile(r"(^|_)(id|ids|token|key|code|number|num|account|email|phone|password|url|uuid|sku|isbn)$")

data = [json.loads(l) for l in (ROOT / "local/prepared/train.jsonl").open() if l.strip()]
ids = [str(r["id"]) for r in data]
N = len(ids)

# Features exactly as scripts/select_experiment.py builds them.
cols = {k: [] for k in ("all", "function", "value")}
counts = None
for step in STEPS:
    by = {str(r["id"]): r for r in map(json.loads, (SCORES / f"step-{step}.jsonl").open())}
    rows = [by[i] for i in ids]
    c = np.array([[r[k] for k in ("all_tokens", "function_tokens", "value_tokens")] for r in rows])
    t = np.array([[r[k + "_sum"] for k in ("all", "function", "value")] for r in rows])
    counts = c
    for j, f in enumerate(("all", "function", "value")):
        cols[f].append(t[:, j] / np.where(c[:, j] > 0, c[:, j], np.nan))
feat = {k: np.column_stack(v) for k, v in cols.items()}
nonempty = np.flatnonzero(counts[:, 2] != 0)
empty = np.flatnonzero(counts[:, 2] == 0)


def kmeans_groups(x, idx, k=10, cluster_seed=42):
    if not len(idx):
        return []
    values = x[idx]
    avg, sd = values.mean(axis=0), values.std(axis=0)
    z = (values - avg) / np.where(sd == 0, 1., sd)
    k = min(k, len(np.unique(z, axis=0)))
    km = KMeans(n_clusters=k, n_init=10, random_state=cluster_seed, algorithm="lloyd").fit(z)
    groups = [np.asarray(sorted(idx[km.labels_ == c]), dtype=int) for c in range(k)]
    return sorted((g for g in groups if len(g)), key=lambda g: int(g[0]))


def draw(groups, num, seed, allocation, total_pool):
    if not groups:
        return []
    rng = np.random.default_rng(seed)
    clusters = [rng.permutation(g) for g in groups]
    quota = np.zeros(len(clusters), dtype=int)
    if allocation == "prop":
        sizes = np.array([len(g) for g in clusters], dtype=float)
        raw = num * sizes / sizes.sum()
        quota = np.floor(raw).astype(int)
        for c in np.argsort(-(raw - quota))[: num - quota.sum()]:
            quota[c] += 1
    else:
        limit = [len(g) for g in clusters]
        if allocation == "cap":
            rate = 2 * num / sum(limit)
            limit = [min(len(g), max(1, math.ceil(rate * len(g)))) for g in clusters]
            if sum(limit) < num:            # cap infeasible: relax to the cluster sizes
                limit = [len(g) for g in clusters]
        remaining = num
        while remaining:
            for c in range(len(clusters)):
                if remaining and quota[c] < limit[c]:
                    remaining -= 1
                    quota[c] += 1
    return sorted(int(i) for c, g in enumerate(clusters) for i in g[: quota[c]])


def select(method, size, seed, allocation="equal", filter_frac=0.0):
    keep = np.ones(N, dtype=bool)
    if filter_frac:
        # Drop the candidates whose proxy loss is still highest at the last checkpoint.
        last = feat["all"][:, -1]
        keep[np.argsort(-last)[: int(round(filter_frac * N))]] = False
    if method == "A":
        pool_idx = np.flatnonzero(keep)
        return sorted(np.random.default_rng(seed).choice(pool_idx, size, replace=False).tolist())
    ne, em = nonempty[keep[nonempty]], empty[keep[empty]]
    empty_quota = math.floor(size * len(empty) / N + .5)
    shared = draw(kmeans_groups(feat["function"], em), empty_quota, seed, allocation, N)
    x = feat["all"] if method == "B" else np.column_stack((feat["function"], feat["value"]))
    rest = draw(kmeans_groups(x, ne), size - empty_quota, seed, allocation, N)
    return sorted(shared + rest)


# ---- audit ----------------------------------------------------------------
def gold(r):
    return [m for m in r["messages"] if m["role"] == "assistant"][-1]["tool_calls"][0]["function"]


def user(r):
    return " ".join(m["content"] for m in r["messages"] if m["role"] == "user")


def strict_noise(r):
    u = user(r)
    s = " ".join(m["content"] for m in r["messages"] if m["role"] == "system")
    y = re.search(r"(\d{4})/", s)
    y = int(y.group(1)) if y else None
    for k, v in gold(r)["arguments"].items():
        if not isinstance(v, str) or not v.strip() or v.lower() in u.lower():
            continue
        d = re.match(r"^(\d{4})-\d{2}-\d{2}", v)
        if (d and y and abs(int(d.group(1)) - y) >= 2 and d.group(1) not in u) or (not d and ID_KEY.search(k.lower())):
            return True
    return False


noise = np.array([strict_noise(r) for r in data])
func = [gold(r)["name"] for r in data]
test_funcs = [gold(json.loads(l))["name"] for l in (ROOT / "local/followup/holdout-v2/test.jsonl").open()]
grounded = []
for r in data:
    vals = [v for v in gold(r)["arguments"].values() if isinstance(v, str) and v.strip()]
    grounded.append(np.mean([v.lower() in user(r).lower() for v in vals]) if vals else np.nan)
grounded = np.array(grounded)
hard_q = np.quantile(feat["all"][:, 0], 0.75)


def audit(sub):
    sub = np.asarray(sub)
    fs = set(func[i] for i in sub)
    clean_hard = (~noise[sub]) & (feat["all"][sub, 0] >= hard_q)
    return {"noise_pct": 100 * noise[sub].mean(),
            "distinct_functions": len(fs),
            "test_function_coverage_pct": 100 * np.mean([f in fs for f in test_funcs]),
            "gold_grounded_pct": 100 * np.nanmean(grounded[sub]),
            "clean_hard_pct": 100 * clean_hard.mean(),
            "mean_step0_loss": float(np.nanmean(feat["all"][sub, 0]))}


# Reproduction check against archived subsets.
arch = {}
for s in SEEDS:
    base = ROOT / ("local/runpod/repo/local/course-run/selection" if s <= 44 else "local/followup/round2/selection")
    for m in "ABC":
        arch[(m, s, 1000)] = sorted(ids.index(json.loads(l)["id"]) for l in (base / str(s) / f"{m}.jsonl").open())
        arch[(m, s, 400)] = sorted(ids.index(json.loads(l)["id"]) for l in (ROOT / f"local/followup/round3/selection/{s}/{m}.jsonl").open())
for (m, s, size), sub in arch.items():
    if select(m, size, s) != sub:
        sys.exit(f"Reproduction failed for {m} seed {s} size {size}")
print("Reproduction check: A/B/C x 5 seeds x 2 budgets match the archived subsets exactly.\n")

VARIANTS = [("A", "equal", 0.0, "A  random"),
            ("B", "equal", 0.0, "B  S2L whole-answer"),
            ("C", "equal", 0.0, "C  S2L field-separated"),
            ("B", "prop", 0.0, "B + proportional quota"),
            ("C", "prop", 0.0, "C + proportional quota"),
            ("B", "cap", 0.0, "B + capped quota"),
            ("C", "cap", 0.0, "C + capped quota"),
            ("A", "equal", 0.10, "A + drop top-10% final loss"),
            ("B", "equal", 0.10, "B + drop top-10% final loss"),
            ("C", "equal", 0.10, "C + drop top-10% final loss"),
            ("C", "cap", 0.10, "C + drop + capped quota")]
results = {}
for size in (1000, 400):
    print(f"=== budget {size} ({100 * size // N}%), mean over 5 seeds ===")
    print(f"{'variant':30} {'noise%':>7} {'funcs':>6} {'testcov%':>9} {'grounded%':>10} {'clean-hard%':>12} {'loss s0':>8}")
    for m, alloc, frac, name in VARIANTS:
        rows = [audit(select(m, size, s, alloc, frac)) for s in SEEDS]
        mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        results[f"{size}:{name}"] = {"mean": mean, "per_seed": rows}
        print(f"{name:30} {mean['noise_pct']:7.2f} {mean['distinct_functions']:6.1f} {mean['test_function_coverage_pct']:9.2f} "
              f"{mean['gold_grounded_pct']:10.2f} {mean['clean_hard_pct']:12.2f} {mean['mean_step0_loss']:8.3f}")
    print()
print(f"Pool: noise {100 * noise.mean():.2f}%, grounded {100 * np.nanmean(grounded):.2f}%, "
      f"clean-hard {100 * np.mean((~noise) & (feat['all'][:, 0] >= hard_q)):.2f}% (top-quartile step-0 loss, not noisy)")
print(f"Top-10% final-loss filter removes {int(round(0.1 * N))} candidates, containing "
      f"{int(noise[np.argsort(-feat['all'][:, -1])[:400]].sum())} of {int(noise.sum())} strictly noisy ones.")
Path(__file__).with_name("simulate_selection.json").write_text(json.dumps(results, indent=1))
