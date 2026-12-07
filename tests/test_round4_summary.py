"""Round 4 paired inference and freeze checks on synthetic data."""

from importlib.util import find_spec
import json
from pathlib import Path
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
