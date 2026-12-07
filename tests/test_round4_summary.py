"""Round 4 paired inference and freeze checks on synthetic data."""

from contextlib import ExitStack
from importlib.util import find_spec
import json
from pathlib import Path
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
HAS_NUMERICS = all(find_spec(name) is not None for name in ("numpy", "scipy"))


@unittest.skipUnless(HAS_NUMERICS, "Install the CPU analysis requirements")
class AnalysisTests(unittest.TestCase):
    def test_paired_tests_match_one_sample_scipy(self):
        from scipy.stats import ttest_1samp
        from summarize_round4 import paired_stats

        delta = [0.3, 0.4, 0.5, 0.7, 0.9]
        result = paired_stats(delta, test=True)
        self.assertEqual(result["df"], 4)
        for key, null, alternative in [
            ("two_sided_p", 0, "two-sided"),
            ("tost_lower_p", -1, "greater"),
            ("tost_upper_p", 1, "less"),
        ]:
            self.assertAlmostEqual(
                result[key], ttest_1samp(delta, null, alternative=alternative).pvalue
            )
        self.assertEqual(result["tost_p"], max(result["tost_lower_p"], result["tost_upper_p"]))
        self.assertIsNone(paired_stats([0] * 5, test=True)["tost_p"])

    def test_copy_intervals_recompute_ratios_per_seed_with_shared_group_draws(self):
        import numpy as np
        import summarize_round4 as study

        groups = ["b", "a", "a", "c", "d"]
        left_counts = [
            [(0, 1), (2, 2), (1, 10), (0, 4), (2, 3)],
            [(3, 4), (1, 3), (2, 2), (3, 6), (1, 2)],
        ]
        right_counts = [
            [(2, 3), (3, 5), (1, 2), (2, 6), (1, 2)],
            [(1, 3), (1, 6), (2, 3), (3, 3), (1, 4)],
        ]
        data = {
            key: np.array([[(1, *row) for row in seed] for seed in counts])
            for key, counts in [("left", left_counts), ("right", right_counts)]
        }
        n_draws = 337
        with patch.object(study, "BOOTSTRAP_DRAWS", n_draws):
            [bounds] = study.copy_intervals(data, groups, [("left", "right")])
        unique = sorted(set(groups))
        rng = np.random.default_rng(study.BOOTSTRAP_SEED)
        differences = []
        for _ in range(n_draws):
            drawn = rng.choice(unique, len(unique), replace=True)
            indices = [i for label in drawn for i, group in enumerate(groups) if group == label]
            rates = []
            for counts in (left_counts, right_counts):
                rates.append(
                    np.mean(
                        [
                            sum(seed[i][0] for i in indices) / sum(seed[i][1] for i in indices)
                            for seed in counts
                        ]
                    )
                )
            differences.append(100 * (rates[0] - rates[1]))
        np.testing.assert_allclose(bounds, np.percentile(differences, [2.5, 97.5]))

    def test_scoped_results_match_full_and_require_each_seed_and_split(self):
        import numpy as np
        import summarize_round4 as study

        # Model audits have their own tests. This fixture exercises the real split,
        # endpoint, pairing and statistical dispatch without storing any model output.
        methods = ("A", "B", "C", "full25", "Af", "Cf")
        refs = {
            split: {f"{split}/{i}": {"group_id": f"{split}/{i % 3}"} for i in range(n)}
            for split, n in (("v2", 1500), ("v3", 576))
        }
        def make_scores(tag, n):
            seed, method = (42, "A") if tag == "base" else (int(tag[1:3]), tag[4:])
            return ((np.arange(n) + seed) % 100 < (9 + seed + methods.index(method))).astype(int)

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as fixtures:
            root = Path(tmp)
            freeze = root / "freeze-primary.json"
            freeze.touch()
            os.utime(freeze, (1, 1))
            primary_tags = [f"s{s}-{m}" for s in study.SEEDS for m in study.PRIMARY_METHODS]
            legacy = {f"s{s}-{m}": "sha" for s in study.SEEDS for m in methods[:4]}
            subsets = {tag: dict(sha256="sha", noisy=1, clean_hard=1) for tag in primary_tags}
            reg = dict(subsets=subsets, legacy_adapters={**legacy, "base": None},
                       test_sha256={"v2": "sha", "v3": "sha"}, v2_prompts_sha256="sha")

            def read_json(path):
                records = {
                    "round4-registration.json": reg,
                    "round2-holdout-freeze.json": {"private_freeze_sha256": "sha"},
                    "summary.json": {"subsets": {k: v.copy() for k, v in subsets.items()}},
                }
                return records.get(path.name, {})

            def training_records(run, reg, stage, seeds, methods, selected=None):
                return {
                    tag: {"adapter_sha256": {}} for tag in primary_tags
                    if selected is None or tag[4:] in selected
                }

            def old_batch(method, seed, r2, r3):
                tag = f"s{seed}-{method}"
                return root / "historical" / tag, "sha", int(make_scores(tag, 1500).sum())

            def read_scores(folder, rows, frozen, prompts, tag, weights, *, accuracy_only):
                scores = make_scores(tag, len(rows))
                return scores[:, None] if accuracy_only else np.column_stack(
                    (scores, scores, np.ones(len(rows), dtype=int))
                )

            def add_batch(split, tag):
                folder = root / "predictions" / split / tag
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "metrics.json").touch()

            fixtures.enter_context(patch.object(study, "read", side_effect=read_json))
            fixtures.enter_context(patch.object(study, "fingerprint", return_value="sha"))
            fixtures.enter_context(patch.object(study, "verify_preparation", return_value="sha"))
            fixtures.enter_context(patch.object(study, "checkpoint_records", side_effect=training_records))
            fixtures.enter_context(patch.object(study, "historical", side_effect=old_batch))
            fixtures.enter_context(patch.object(study, "read_scores", side_effect=read_scores))
            fixtures.enter_context(patch.object(study, "indexed", side_effect=lambda p:
                refs[p.parent.name] if p.name == "test.jsonl" else range(1000)))
            fixtures.enter_context(patch.dict(sys.modules, {"select_round4": unittest.mock.Mock(
                strict_noise=lambda row: row["group_id"].endswith("/0"))}))

            for seed in study.SEEDS:
                for split, method in (("v2", "Cf"), ("v3", "Cf"), ("v3", "A")):
                    add_batch(split, f"s{seed}-{method}")
            missing = root / "predictions/v3/s46-Cf/metrics.json"
            missing.unlink()
            with self.assertRaises(FileNotFoundError):
                study.summarize(root, primary_only=True)
            missing.touch()
            primary = study.summarize(root, primary_only=True)
            self.assertEqual(primary["status"], "PRIMARY-ONLY")
            self.assertEqual(set(primary["panels"]), {"combined"})
            self.assertEqual(len(primary["prediction_sha256"]), 20)
            self.assertEqual(primary["panels"]["combined"]["n_requests"], 2076)
            self.assertEqual(primary["panels"]["combined"]["contrasts"]["Cf-A"]["df"], 4)
            with self.assertRaises(FileNotFoundError):
                study.summarize(root)
            for seed in study.SEEDS:
                for split in ("v2", "v3"):
                    add_batch(split, f"s{seed}-Af")
            for split in ("v2", "v3"):
                missing_af = root / "predictions" / split / "s46-Af/metrics.json"
                missing_af.unlink()
                with self.assertRaises(FileNotFoundError):
                    study.summarize(root, filter_controls=True)
                missing_af.touch()
            controls = study.summarize(root, filter_controls=True)
            self.assertEqual(controls["status"], "FILTER-CONTROLS-ONLY")
            self.assertEqual(
                {name: panel["n_requests"] for name, panel in controls["panels"].items()},
                {"combined": 2076, "combined_clean": 1384, "fresh": 576, "fresh_clean": 384},
            )
            self.assertEqual(set(controls["training"]), set(primary_tags))
            self.assertEqual(set(controls["subsets"]), set(primary_tags))
            expected_tags = {
                f"{split}/s{seed}-{m}" for seed in study.SEEDS
                for split in ("v2", "v3") for m in ("A", "Af", "Cf")
            }
            self.assertEqual(set(controls["prediction_sha256"]), expected_tags)
            control_panel = controls["panels"]["combined"]
            self.assertEqual(control_panel["n_requests"], 2076)
            self.assertEqual(set(control_panel["methods"]), {"A", "Af", "Cf"})
            self.assertEqual(set(control_panel["contrasts"]), {"Cf-A", "Af-A", "Cf-Af"})
            with self.assertRaises(FileNotFoundError):
                study.summarize(root)
            for seed in study.SEEDS:
                for method in methods:
                    add_batch("v3", f"s{seed}-{method}")
            add_batch("v3", "base")
            full = study.summarize(root)["panels"]
            baseline = full["combined"]
            expected = baseline["contrasts"]["Cf-A"].copy()
            del expected["copy_rate_difference_pp"]
            primary_panel = primary["panels"]["combined"]
            self.assertEqual(primary_panel["contrasts"]["Cf-A"], expected)
            for method, metrics in primary_panel["methods"].items():
                self.assertEqual(metrics, {k: baseline["methods"][method][k] for k in metrics})
            for name, panel in controls["panels"].items():
                self.assertEqual(panel["n_requests"], full[name]["n_requests"])
                for key in ("methods", "contrasts"):
                    self.assertEqual(panel[key], {i: full[name][key][i] for i in control_panel[key]})

    def test_checkpoint_requires_first_budget_crossing_and_frozen_weights(self):
        from evaluate_experiment import fingerprint
        from summarize_round4 import checkpoint_records

        def save(path, value):
            path.write_text(json.dumps(value))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "training/s42-Cf"
            adapter = run / "checkpoint-2"
            adapter.mkdir(parents=True)
            weights = adapter / "adapter_model.safetensors"
            weights.write_bytes(b"fixture")
            sha = fingerprint(weights)
            save(adapter / "adapter_config.json", {})
            save(run / "run.json", {"seed": 42, "pool_sha256": "pool", "data_sha256": "subset"})
            save(
                run / "completed.json",
                {
                    "final_step": 2,
                    "input_tokens": 20,
                    "seen_examples": 4,
                    "adapter_sha256": {"2": sha},
                },
            )
            save(
                root / "freeze-primary.json",
                {"s42-Cf": {"step": 2, "input_tokens": 20, "examples": 4, "weights_sha256": sha}},
            )
            records = [
                {"step": 1, "input_tokens": 10, "examples": 2},
                {"step": 2, "input_tokens": 20, "examples": 4},
            ]
            (run / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
            reg = {
                "pool_sha256": "pool",
                "subsets": {"s42-Cf": {"sha256": "subset"}},
                "target_input_tokens": 15,
            }
            args = (root, reg, "primary", [42], ["Cf"])
            self.assertEqual(checkpoint_records(*args)["s42-Cf"]["step"], 2)
            reg["target_input_tokens"] = 10
            with self.assertRaisesRegex(ValueError, "budget checkpoint"):
                checkpoint_records(*args)
            reg["target_input_tokens"] = 15
            weights.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Adapter hash"):
                checkpoint_records(*args)


if __name__ == "__main__":
    unittest.main()
