"""Recount correct tool selection from archived, already-scored Turnstile predictions.

Run this script without arguments from a checkout containing the private predictions.
Use --archive-root for the directory containing course-run/ and followup/round2/,
and --round3-predictions for the directory containing s42-A10/, s42-B10/, etc.
The aggregate contains no requests, model outputs, or request IDs.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "results/followup"
SEEDS = range(42, 47)
METHODS = ("A", "B", "C")
REASONS = {"parse", "count", "function", "argument", "correct"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def count_run(path, expected_requests, expected_exact):
    ids = set()
    reasons = Counter()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            request_id, reason, parsed = row["id"], row["reason"], row["parsed"]
            if not isinstance(request_id, str) or not request_id or request_id in ids:
                raise ValueError(f"Missing or duplicate request ID in {path}")
            ids.add(request_id)
            if reason not in REASONS or row["correct"] is not (reason == "correct"):
                raise ValueError(f"Inconsistent scoring outcome in {path}")
            if reason == "parse":
                valid = parsed is None
            elif reason == "count":
                valid = isinstance(parsed, list) and len(parsed) != 1
            else:
                valid = isinstance(parsed, list) and len(parsed) == 1
            if not valid:
                raise ValueError(f"Parsed call count and reason disagree in {path}")
            reasons[reason] += 1
    if len(ids) != expected_requests or reasons["correct"] != expected_exact:
        raise ValueError(f"Request count or complete-call count differs from the published run in {path}")
    return {
        "predictions": len(ids),
        "correct_tool": reasons["correct"] + reasons["argument"],
        "complete_call": reasons["correct"],
        "correct_tool_wrong_arguments": reasons["argument"],
    }, ids


def collect(archive_root, round3_predictions):
    legacy = read_json(PUBLIC / "round2-legacy.json")["splits"]["test"]["methods"]
    reserved = read_json(PUBLIC / "round2-holdout.json")["endpoints"]
    budget10 = read_json(PUBLIC / "round3-results.json")["correct"]
    round2 = archive_root / "followup/round2"
    panels, request_sets = {}, {}
    for panel, subset_size, n in (("legacy_25pct", 1000, 2000),
                                  ("reserved_25pct", 1000, 1500),
                                  ("reserved_10pct", 400, 1500)):
        by_seed, totals = {}, {method: Counter() for method in METHODS}
        for seed in SEEDS:
            runs = {}
            for method in METHODS:
                tag = f"s{seed}-{method}"
                if panel == "legacy_25pct":
                    root = archive_root / "course-run" if seed < 45 else round2
                    paths = list((root / "evaluation/test").glob(f"{tag}-step*/predictions.jsonl"))
                    if len(paths) != 1:
                        raise ValueError(f"Expected one archived test checkpoint for {tag} in {root}")
                    path = paths[0]
                    exact = legacy[method]["by_seed"][str(seed)]["correct"]
                elif panel == "reserved_25pct":
                    path = round2 / "holdout-evaluation/predictions" / tag / "predictions.jsonl"
                    exact = reserved[tag]["correct"]
                else:
                    path = round3_predictions / f"{tag}10" / "predictions.jsonl"
                    exact = budget10[f"{tag}10"]
                counts, ids = count_run(path, n, exact)
                if ids != request_sets.setdefault(panel, ids):
                    raise ValueError(f"Request IDs differ within {panel} at {tag}")
                runs[method] = counts
                totals[method].update(counts)
            by_seed[str(seed)] = runs
        panels[panel] = {"training_examples": subset_size, "unique_requests": n,
                         "by_seed": by_seed, "totals": totals}
    if request_sets["reserved_25pct"] != request_sets["reserved_10pct"]:
        raise ValueError("The two reserved panels have different request IDs")
    if not request_sets["legacy_25pct"].isdisjoint(request_sets["reserved_25pct"]):
        raise ValueError("Legacy and reserved request IDs overlap")
    return {
        "status": "Exploratory diagnostic selected after inspecting results.",
        "methods": {"A": "Uniform random", "B": "Whole-answer trajectories", "C": "Field trajectories"},
        "definition": "Correct tool means exactly one parsed call with the reference function name. "
                      "Count all requests in the denominator, including invalid outputs. "
                      "The scorer records a correct tool as either correct or argument.",
        "scorer": "scripts/evaluate_experiment.py (judge)",
        "unit": "One output per request and joint selection/training seed. The two reserved panels "
                "share requests. The two 25% panels evaluate the same trained models.",
        "panels": panels,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=ROOT / "local/runpod/repo/local")
    parser.add_argument("--round3-predictions", type=Path, default=ROOT / "local/followup/round3/output/predictions")
    parser.add_argument("--out", type=Path, default=PUBLIC / "tool-selection.json")
    args = parser.parse_args()
    report = collect(args.archive_root, args.round3_predictions)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
