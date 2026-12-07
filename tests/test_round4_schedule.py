"""Verify the Round 4 generation roster and priority without running a model."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_round4 import primary_generation_order


class GenerationOrderTests(unittest.TestCase):
    def test_first_fifteen_batches_complete_the_registered_comparison(self):
        seeds = range(42, 47)
        required = {(f"s{seed}-Cf", split) for seed in seeds for split in ("v2", "v3")}
        required.update((f"s{seed}-A", "v3") for seed in seeds)
        self.assertCountEqual(primary_generation_order()[:15], required)

    def test_all_forty_one_batches_run_once(self):
        seeds = range(42, 47)
        expected = {("base", "v3")}
        expected.update(
            (f"s{seed}-{method}", "v3")
            for seed in seeds
            for method in ("A", "B", "C", "full25", "Af", "Cf")
        )
        expected.update((f"s{seed}-{method}", "v2") for seed in seeds for method in ("Af", "Cf"))
        schedule = primary_generation_order()
        self.assertEqual(len(schedule), 41)
        self.assertCountEqual(schedule, expected)


if __name__ == "__main__":
    unittest.main()
