"""Check the Round 4 archives, regrade predictions and report registered contrasts.

Requires the local Round 2/3 prediction archives and the Round 4 inputs, selection,
and downloaded output. --primary-only audits the preregistered Cf versus A
comparison once all five paired models have answered both complete test sets.
--filter-controls reports accuracy and argument-copy rates for A, Af and Cf on
the combined and fresh panels, including their registered clean subsets.
Use --dose only when the optional nine fits finished.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from evaluate_experiment import fingerprint, judge
from round2_holdout import audit_predictions, verify_preparation
from round2_holdout_stats import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, _bootstrap

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "results/followup"
R4 = ROOT / "local/followup/round4"
OLD = ROOT / "local/runpod/repo/local/followup/round2/holdout-evaluation/predictions"
THIRD = ROOT / "local/followup/round3/output/predictions"
SEEDS = range(42, 47)
DOSE_SEEDS = range(42, 45)
PRIMARY_METHODS = ("Af", "Cf")
DOSE_METHODS = ("N0", "N12", "H12")
PAIRS = [("Cf", "A"), ("Cf", "C"), ("Af", "A"), ("Cf", "Af"), ("full25", "A")]
DOSE = [("N12", "N0"), ("H12", "N0"), ("N12", "H12")]


def read(path):
    return json.loads(path.read_text())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def indexed(path):
    with path.open() as f:
        rows = [json.loads(line) for line in f]
    by_id = {row["id"]: row for row in rows}
    check(len(by_id) == len(rows), f"Duplicate IDs in {path}")
    return by_id


def paired_stats(differences, test=False):
    differences = np.asarray(differences, dtype=float)
    check(
        differences.ndim == 1 and len(differences) >= 2 and np.isfinite(differences).all(),
        "Incomplete paired seed differences",
    )
    df = len(differences) - 1
    mean = float(np.mean(differences))
    se = float(np.std(differences, ddof=1) / np.sqrt(df + 1))
    half = float(t.ppf(0.975, df)) * se
    result = dict(seed_pp=differences.tolist(), mean_pp=mean, seed_ci95=[mean - half, mean + half])
    if test:
        lower_p = float(t.sf((mean + 1) / se, df)) if se else None
        upper_p = float(t.cdf((mean - 1) / se, df)) if se else None
        half90 = float(t.ppf(0.95, df)) * se
        result.update(
            df=df,
            two_sided_p=float(2 * t.sf(abs(mean) / se, df)) if se else None,
            tost_margin_pp=1,
            seed_ci90=[mean - half90, mean + half90],
            tost_lower_p=lower_p,
            tost_upper_p=upper_p,
            tost_p=max(lower_p, upper_p) if se else None,
        )
    return result


def checkpoint_records(run, reg, stage, seeds, methods, selected=None):
    path = run / f"freeze-{stage}.json"
    panel = read(path)
    check(set(panel) == {f"s{s}-{m}" for s in seeds for m in methods}, f"Incomplete {stage} freeze")
    result = {}
    for tag, rec in panel.items():
        if selected is not None and tag.split("-", 1)[1] not in selected:
            continue
        directory = run / "training" / tag
        train = read(directory / "run.json")
        done = read(directory / "completed.json")
        with (directory / "steps.jsonl").open() as stream:
            steps = [json.loads(line) for line in stream]
        step = done["final_step"]
        check([r["step"] for r in steps] == list(range(1, step + 1)), f"Incomplete step log: {tag}")
        check(
            next(
                (r["step"] for r in steps if r["input_tokens"] >= reg["target_input_tokens"]), None
            )
            == step,
            f"Incorrect budget checkpoint: {tag}",
        )
        last = steps[-1]
        check(
            rec["step"] == step
            and rec["input_tokens"] == done["input_tokens"] == last["input_tokens"]
            and rec["examples"] == done["seen_examples"] == last["examples"],
            f"Freeze mismatch: {tag}",
        )
        check(
            train["seed"] == int(tag.split("-")[0][1:])
            and train["pool_sha256"] == reg["pool_sha256"]
            and train["data_sha256"] == reg["subsets"][tag]["sha256"],
            f"Wrong training inputs: {tag}",
        )
        adapter = directory / f"checkpoint-{step}"
        hashes = {
            name: fingerprint(adapter / name)
            for name in ("adapter_config.json", "adapter_model.safetensors")
        }
        check(
            hashes["adapter_model.safetensors"]
            == rec["weights_sha256"]
            == done["adapter_sha256"][str(step)],
            f"Adapter hash differs: {tag}",
        )
        result[tag] = {"adapter_sha256": hashes, "step": step, "input_tokens": rec["input_tokens"]}
    return result


def historical(model, seed, r2, r3):
    if model == "full25" and seed > 42:
        tag = f"s{seed}-full25"
        return THIRD / tag, r3["prediction_sha256"][tag], r3["correct"][tag]
    tag = "full-s42-step125" if model == "full25" else f"s{seed}-{model}"
    return OLD / tag, r2["provenance"]["predictions_sha256"][tag], r2["endpoints"][tag]["correct"]


def read_scores(folder, refs, frozen, prompt_sha, tag, weights, *, accuracy_only=False):
    # The historical checker verifies the model/config/prompt hashes, generation
    # protocol, IDs, per-output verdicts and complete histogram against raw text.
    correct = audit_predictions(
        folder, {"id": tag, "adapter_sha256": weights}, frozen, prompt_sha, refs
    )
    if accuracy_only:
        return np.asarray([[int(correct[key])] for key in sorted(refs)])
    data = indexed(folder / "predictions.jsonl")
    matrix = []
    for key in sorted(refs):
        ref, row = refs[key], data[key]
        parsed = judge(ref, row["raw_output"])["parsed"]
        values = []
        if parsed and len(parsed) == 1:
            values = [
                v for v in parsed[0]["arguments"].values() if isinstance(v, str) and v.strip()
            ]
        prompt = " ".join(m["content"] for m in ref["messages"] if m["role"] == "user").lower()
        matrix.append([int(correct[key]), sum(v.lower() in prompt for v in values), len(values)])
    return np.array(matrix)


def copy_intervals(scores, groups, pairs):
    """Recompute each model's ratio inside each grouped resample, then pair seeds."""
    _, group_index = np.unique(groups, return_inverse=True)
    offsets = {}
    columns = []
    start = 0
    for method, values in scores.items():
        seed_count = len(values)
        offsets[method] = slice(start, start + seed_count)
        columns.append(values[:, :, 1:].transpose(1, 0, 2))
        start += seed_count
    by_request = np.concatenate(columns, axis=1)
    group_count = int(group_index.max()) + 1
    totals = np.zeros((group_count, start, 2), dtype=np.float64)
    np.add.at(totals, group_index, by_request)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample = np.empty((BOOTSTRAP_DRAWS, len(pairs)))
    for offset in range(0, BOOTSTRAP_DRAWS, 64):
        size = min(64, BOOTSTRAP_DRAWS - offset)
        chosen = rng.integers(group_count, size=(size, group_count))
        chosen += group_count * np.arange(size)[:, None]
        counts = np.bincount(chosen.ravel(), minlength=size * group_count).reshape(
            size, group_count
        )
        sums = (counts @ totals.reshape(group_count, -1)).reshape(size, start, 2)
        rates = np.divide(
            100 * sums[:, :, 0],
            sums[:, :, 1],
            out=np.full((size, start), np.nan),
            where=sums[:, :, 1] > 0,
        )
        means = {m: rates[:, span].mean(axis=1) for m, span in offsets.items()}
        for j, (left, right) in enumerate(pairs):
            sample[offset : offset + size, j] = means[left] - means[right]
    return [
        np.percentile(col, [2.5, 97.5]).tolist() if np.isfinite(col).all() else None
        for col in sample.T
    ]


def analyze(models, groups, mask, pairs, *, accuracy_only=False):
    scores = {m: np.stack(rows)[:, mask, :] for m, rows in models.items()}
    results = {
        method: dict(
            correct_by_seed=matrix[:, :, 0].sum(axis=1).tolist(),
            accuracy_pct=float(100 * matrix[:, :, 0].mean()),
        )
        for method, matrix in scores.items()
    }
    effects, columns = {}, []
    for left, right in pairs:
        delta = 100 * (scores[left][:, :, 0] - scores[right][:, :, 0])
        label = f"{left}-{right}"
        effects[label] = paired_stats(delta.mean(axis=1), test=label == "Cf-A")
        columns.append(delta.mean(axis=0))
    selected_groups = np.array(groups)[mask]
    intervals = _bootstrap(np.column_stack(columns), selected_groups)
    for j, label in enumerate(effects):
        effects[label]["request_group_ci95"] = intervals[:2, j].tolist()

    if not accuracy_only:
        copy_rates = {}
        for method, matrix in scores.items():
            copied, strings = matrix[:, :, 1:].sum(axis=1).T
            check(np.all(strings > 0), f"No eligible predicted strings for {method}")
            copy_rates[method] = 100 * copied / strings
            results[method].update(
                copied_by_seed=copied.tolist(),
                strings_by_seed=strings.tolist(),
                copy_pct_by_seed=copy_rates[method].tolist(),
                mean_copy_pct=float(copy_rates[method].mean()),
            )
        copy_bounds = copy_intervals(scores, selected_groups, pairs)
        for (left, right), bounds in zip(pairs, copy_bounds):
            rec = paired_stats(copy_rates[left] - copy_rates[right])
            rec["request_group_ci95"] = bounds
            effects[f"{left}-{right}"]["copy_rate_difference_pp"] = rec
    return dict(n_requests=int(mask.sum()), methods=results, contrasts=effects)


def summarize(run, dose=False, *, primary_only=False, filter_controls=False):
    check(sum((dose, primary_only, filter_controls)) <= 1, "Choose one Round 4 reporting scope")
    limited_roster = primary_only or filter_controls
    fitted_methods = ("Cf",) if primary_only else PRIMARY_METHODS
    if not primary_only:
        from select_round4 import strict_noise

    reg_file = PUBLIC / "round4-registration.json"
    reg = read(reg_file)
    r2 = read(PUBLIC / "round2-holdout.json")
    r3 = None if limited_roster else read(PUBLIC / "round3-results.json")
    old_freeze = OLD.parent / "freeze.json"
    check(
        fingerprint(old_freeze)
        == read(PUBLIC / "round2-holdout-freeze.json")["private_freeze_sha256"],
        "Historical freeze mismatch",
    )
    old = read(old_freeze)
    if limited_roster:
        tags = (f"s{s}-{method}" for s in SEEDS for method in fitted_methods)
        composition = {tag: reg["subsets"][tag].copy() for tag in tags}
    else:
        composition = read(R4 / "selection/summary.json")["subsets"]
        check(composition == reg["subsets"], "Selection counts differ from registration")
    for tag, record in composition.items():
        seed, method = tag.split("-")
        path = R4 / "inputs/selection" / seed[1:] / f"{method}.jsonl"
        check(fingerprint(path) == record["sha256"], f"Wrong selected subset: {tag}")
        n = len(indexed(path))
        check(n == 1000, f"Wrong number of selected requests: {tag}")
        record.update(
            n_requests=n,
            noisy_pct=100 * record["noisy"] / n,
            clean_hard_pct=100 * record["clean_hard"] / n,
        )
    new = checkpoint_records(
        run, reg, "primary", SEEDS, PRIMARY_METHODS, selected={"Cf"} if primary_only else None
    )
    freezes = {"primary": fingerprint(run / "freeze-primary.json")}
    if dose:
        new.update(checkpoint_records(run, reg, "dose", DOSE_SEEDS, DOSE_METHODS))
        freezes["dose"] = fingerprint(run / "freeze-dose.json")
    weights = {tag: rec["adapter_sha256"] for tag, rec in new.items()}
    for tag, expected in reg["legacy_adapters"].items():
        if limited_roster and not tag.endswith("-A"):
            continue
        weights[tag] = {}
        if expected:
            folder = R4 / "inputs/legacy" / tag
            weights[tag] = {
                name: fingerprint(folder / name)
                for name in ("adapter_config.json", "adapter_model.safetensors")
            }
            check(
                weights[tag]["adapter_model.safetensors"] == expected,
                f"Wrong archived adapter: {tag}",
            )
    methods = ["A", "B", "C", "full25", *PRIMARY_METHODS] + (list(DOSE_METHODS) if dose else [])
    if limited_roster:
        methods = ["A", *fitted_methods]
    raw, groups, clean, hashes, request_ids = {}, {}, {}, {}, {}
    for split, n in [("v2", 1500), ("v3", 576)]:
        test = R4 / "inputs" / split / "test.jsonl"
        check(fingerprint(test) == reg["test_sha256"][split], f"{split} hash mismatch")
        refs = indexed(test)
        check(len(refs) == n, f"Incorrect {split} size")
        request_ids[split] = set(refs)
        groups[split] = [refs[k]["group_id"] for k in sorted(refs)]
        if not primary_only:
            clean[split] = [not strict_noise(refs[k]) for k in sorted(refs)]
        frozen = dict(old, reserve_sha256=reg["test_sha256"][split])
        prompt_sha = (
            reg["v2_prompts_sha256"]
            if split == "v2"
            else verify_preparation(run / "prompts-v3", frozen, refs)
        )
        raw[split] = {method: [] for method in methods}
        for method in methods + (["base"] if split == "v3" and not limited_roster else []):
            seeds = DOSE_SEEDS if method in DOSE_METHODS else SEEDS
            for seed in [None] if method == "base" else seeds:
                tag = "base" if seed is None else f"s{seed}-{method}"
                archive = split == "v2" and tag not in new
                if archive:
                    folder, published_hash, published_count = historical(method, seed, r2, r3)
                else:
                    folder = run / "predictions" / split / tag
                    stage = "dose" if method in DOSE_METHODS else "primary"
                    # Timestamps are transferred by rsync -a. Metrics follow the
                    # freeze even if copy tools rounded timestamps to seconds.
                    check(
                        (folder / "metrics.json").stat().st_mtime
                        > (run / f"freeze-{stage}.json").stat().st_mtime,
                        f"Generation predates the {stage} freeze: {split}/{tag}",
                    )
                sha = fingerprint(folder / "predictions.jsonl")
                if archive:
                    check(sha == published_hash, f"Archived prediction hash differs: {tag}")
                matrix = read_scores(
                    folder, refs, frozen, prompt_sha, tag, weights[tag], accuracy_only=primary_only
                )
                if archive:
                    check(
                        int(matrix[:, 0].sum()) == published_count,
                        f"Archived accuracy differs: {tag}",
                    )
                hashes[f"{split}/{tag}"] = sha
                if method == "base":
                    base = int(matrix[:, 0].sum())
                else:
                    raw[split][method].append(matrix)
    check(
        not (set(groups["v2"]) & set(groups["v3"]) or request_ids["v2"] & request_ids["v3"]),
        "Test panels share groups or request IDs",
    )
    output = dict(
        registration_sha256=fingerprint(reg_file),
        freeze_sha256=freezes,
        prediction_sha256=hashes,
        training=new,
        dose_included=dose,
        subsets=composition,
        primary="combined/Cf-A",
        secondary="Fresh and clean-subset reruns are secondary. Dose contrasts are descriptive.",
        seeds=list(SEEDS),
        dose_seeds=list(DOSE_SEEDS) if dose else [],
        bootstrap=dict(group="group_id", draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED),
        panels={},
    )
    if primary_only:
        output.update(status="PRIMARY-ONLY", secondary="Pending; no secondary outcomes reported.")
    elif filter_controls:
        output.update(
            status="FILTER-CONTROLS-ONLY",
            secondary=(
                "For A, Af and Cf, report exact-call accuracy and the share of predicted string "
                "arguments copied from the request on combined, fresh and their clean subsets. "
                "Only combined/Cf-A exact-call accuracy is primary. Comparisons requiring other "
                "models are outside this report."
            ),
        )
    else:
        output["v3_base_correct"] = base
    pairs = [pair for pair in PAIRS if all(method in methods for method in pair)]
    if dose:
        pairs += DOSE
    for name, splits in [("combined", ["v2", "v3"]), ("fresh", ["v3"])]:
        if primary_only and name == "fresh":
            continue
        models = {
            m: [np.concatenate(parts) for parts in zip(*(raw[k][m] for k in splits))]
            for m in methods
        }
        labels = sum((groups[k] for k in splits), [])
        masks = [("", np.ones(len(labels), dtype=bool))]
        if not primary_only:
            masks.append(("_clean", np.array(sum((clean[k] for k in splits), []))))
        for suffix, mask in masks:
            output["panels"][name + suffix] = analyze(
                models, labels, mask, pairs, accuracy_only=primary_only,
            )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=R4 / "output")
    parser.add_argument("--out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--primary-only", action="store_true", help="Publish only the complete combined Cf-A comparison"
    )
    mode.add_argument(
        "--filter-controls", action="store_true",
        help="Report the registered A, Af and Cf accuracy and argument-copy comparisons",
    )
    mode.add_argument("--dose", action="store_true")
    args = parser.parse_args()
    full_output = PUBLIC / "round4-results.json"
    primary_output = PUBLIC / "round4-primary-only.json"
    controls_output = PUBLIC / "round4-filter-controls.json"
    default = full_output
    if args.primary_only:
        default = primary_output
    elif args.filter_controls:
        default = controls_output
    target = args.out or default
    reserved = {p.resolve() for p in (full_output, primary_output, controls_output) if p != default}
    if target.resolve() in reserved:
        parser.error("This output file is reserved for a different Round 4 reporting scope.")
    public = summarize(
        args.run, args.dose, primary_only=args.primary_only, filter_controls=args.filter_controls
    )
    target.write_text(json.dumps(public, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
