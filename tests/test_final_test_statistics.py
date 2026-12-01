"""Meaningful checks for duplicate weighting and cross-condition pairing."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from test_statistics import clustered_accuracy_bootstrap, summarize


class ClusterBootstrapTests(unittest.TestCase):
    def test_duplicate_cluster_weighting_matches_row_expansion(self):
        deltas = np.array([[1, -1], [1, -1], [-1, 0], [0, 1]], dtype=np.int8)
        groups = np.array([0, 0, 1, 2])
        first = np.array([0, 2, 3])
        full, unique = clustered_accuracy_bootstrap(deltas, groups, first, resamples=100, seed=42, batch=13)
        rng = np.random.default_rng(42)
        expected_full, expected_unique = [], []
        for _ in range(100):
            draw = rng.integers(0, 3, size=3)
            rows = np.concatenate([np.flatnonzero(groups == group) for group in draw])
            expected_full.append(100 * deltas[rows].mean(axis=0))
            expected_unique.append(100 * deltas[first[draw]].mean(axis=0))
        np.testing.assert_allclose(full, expected_full)
        np.testing.assert_allclose(unique, expected_unique)
        self.assertFalse(np.allclose(full, unique))

    def test_no_duplicates_reduces_to_paired_image_bootstrap(self):
        delta = np.array([[1, 1], [-1, -1], [0, 0]], dtype=np.int8)
        full, unique = clustered_accuracy_bootstrap(delta, np.arange(3), np.arange(3), 100)
        np.testing.assert_allclose(full, unique, rtol=1e-14, atol=1e-12)
        np.testing.assert_array_equal(full[:, 0], full[:, 1])

    def test_identical_models_produce_zero_intervals(self):
        samples = clustered_accuracy_bootstrap(np.zeros((4, 2), dtype=np.int8), np.array([0, 0, 1, 2]), np.array([0, 2, 3]), 100)
        self.assertTrue(all(np.all(sample == 0) for sample in samples))

    def test_recoveries_are_separate_from_new_errors(self):
        labels = np.array([0, 0, 1, 1])
        original = np.array([0, 1, 1, 0])
        changed = np.array([1, 0, 1, 0])
        predictions = {f"{m}__{c}": p for m in ("cnn", "mobilenet") for c, p in (("original", original), ("blur", changed))}
        conditions = [{"name": "original", "family": "original", "strength": 0}, {"name": "blur", "family": "blur", "strength": 1}]
        rows, _ = summarize(labels, predictions, conditions, np.arange(4), "full_test")
        row = next(r for r in rows if r["model"] == "cnn" and r["condition"] == "blur")
        self.assertEqual(row["correct_to_incorrect"], 1)
        self.assertEqual(row["incorrect_to_correct"], 1)
        self.assertEqual(row["accuracy_drop_pp"], 0)


if __name__ == "__main__":
    unittest.main()
