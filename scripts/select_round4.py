"""Round 4 subsets: a label-free loss filter, and a noise-dose test (CPU only).

Primary arms (1,000 examples, seeds 42-46):
  Af  random sampling after dropping the 10% of candidates with the highest
      whole-answer proxy loss at step 250
  Cf  field-separated S2L (the study's C) after the same filter
The filter uses the proxy's own loss and never the noise labels.

Secondary arms (1,000 examples, seeds 42-44), drawn from the clean pool:
  N0   random clean examples, no noisy references
  N12  as N0, with 120 examples replaced by noisy references
  H12  as N0, with the same 120 examples replaced by clean hard examples
       (top-quartile step-0 proxy loss), as a difficulty-matched control
The noise rule is the narrow rule of the post hoc audit.

Before writing anything, the script rebuilds every archived A, B and C subset
(both budgets, all seeds) with the same code and stops if any differs.

    local/followup/cpu-env/bin/python scripts/select_round4.py --out local/followup/round4/selection
"""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "local/runpod/repo/local/course-run/scores"
STEPS = (0, 10, 30, 80, 250)
SEEDS = (42, 43, 44, 45, 46)
DOSE_SEEDS = (42, 43, 44)
SIZE = 1000
FILTER = 0.10
DOSE = 120
ID_KEY = re.compile(r"(^|_)(id|ids|token|key|code|number|num|account|email|phone|password|url|uuid|sku|isbn)$")

lines = [l for l in (ROOT / "local/prepared/train.jsonl").read_text().splitlines() if l.strip()]
data = [json.loads(l) for l in lines]
ids = [str(r["id"]) for r in data]
N = len(ids)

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


def draw(groups, num, seed):
    if not groups:
        return []
    rng = np.random.default_rng(seed)
    clusters = [rng.permutation(g) for g in groups]
    quota = np.zeros(len(clusters), dtype=int)
    remaining = num
    while remaining:
        for c in range(len(clusters)):
            if remaining and quota[c] < len(clusters[c]):
                remaining -= 1
                quota[c] += 1
    return sorted(int(i) for c, g in enumerate(clusters) for i in g[: quota[c]])


def keep_mask(filter_frac):
    keep = np.ones(N, dtype=bool)
    if filter_frac:
        keep[np.argsort(-feat["all"][:, -1])[: int(round(filter_frac * N))]] = False
    return keep


def select(method, size, seed, filter_frac=0.0):
    keep = keep_mask(filter_frac)
    if method == "A":
        return sorted(np.random.default_rng(seed).choice(np.flatnonzero(keep), size, replace=False).tolist())
    ne, em = nonempty[keep[nonempty]], empty[keep[empty]]
    empty_quota = math.floor(size * len(empty) / N + .5)
    shared = draw(kmeans_groups(feat["function"], em), empty_quota, seed)
    x = feat["all"] if method == "B" else np.column_stack((feat["function"], feat["value"]))
    return sorted(shared + draw(kmeans_groups(x, ne), size - empty_quota, seed))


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
hard = (~noise) & (feat["all"][:, 0] >= np.quantile(feat["all"][:, 0], 0.75))


def dose(seed):
    """N0, N12 and H12 share the same 880 clean random examples."""
    rng = np.random.default_rng(10_000 + seed)
    clean = np.flatnonzero(~noise)
    base = rng.choice(clean, SIZE, replace=False)
    kept = base[: SIZE - DOSE]
    pool_hard = np.setdiff1d(np.flatnonzero(hard), kept)
    return {"N0": sorted(base.tolist()),
            "N12": sorted(kept.tolist() + rng.choice(np.flatnonzero(noise), DOSE, replace=False).tolist()),
            "H12": sorted(kept.tolist() + rng.choice(pool_hard, DOSE, replace=False).tolist())}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_archive():
    for s in SEEDS:
        base = ROOT / ("local/runpod/repo/local/course-run/selection" if s <= 44 else "local/followup/round2/selection")
        for m in "ABC":
            for size, path in ((1000, base / str(s) / f"{m}.jsonl"),
                               (400, ROOT / f"local/followup/round3/selection/{s}/{m}.jsonl")):
                want = sorted(ids.index(str(json.loads(l)["id"])) for l in path.open())
                if select(m, size, s) != want:
                    raise SystemExit(f"Reproduction failed for {m} seed {s} size {size}")


def write(path, sub):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines[i] + "\n" for i in sub))


def describe(sub):
    sub = np.asarray(sub)
    return {"noisy": int(noise[sub].sum()), "clean_hard": int(hard[sub].sum()),
            "functions": len({gold(data[i])["name"] for i in sub})}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    check_archive()
    summary = {"reproduction": "all archived A/B/C subsets rebuilt exactly",
               "filter": {"fraction": FILTER, "removed": int(round(FILTER * N)),
                          "noisy_removed": int(noise[~keep_mask(FILTER)].sum()), "noisy_in_pool": int(noise.sum())},
               "subsets": {}}
    for s in SEEDS:
        for name, method in (("Af", "A"), ("Cf", "C")):
            sub = select(method, SIZE, s, FILTER)
            assert len(set(sub)) == SIZE
            path = a.out / str(s) / f"{name}.jsonl"
            write(path, sub)
            summary["subsets"][f"s{s}-{name}"] = {"sha256": sha(path), **describe(sub)}
    for s in DOSE_SEEDS:
        for name, sub in dose(s).items():
            assert len(set(sub)) == SIZE
            path = a.out / str(s) / f"{name}.jsonl"
            write(path, sub)
            summary["subsets"][f"s{s}-{name}"] = {"sha256": sha(path), **describe(sub)}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
