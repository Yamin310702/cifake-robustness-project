"""Validate nonlinear macro-F1 bootstrap against explicit sklearn resampling."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from sklearn.metrics import f1_score
from extension_statistics import paired_score_bootstrap


class ScoreBootstrapTests(unittest.TestCase):
    def test_distribution_matches_explicit_paired_sklearn_calculation(self):
        y = np.array([0, 0, 1, 1, 0, 1])
        p = np.random.default_rng(17).integers(0, 2, size=(6, 3, 2))
        points, samples = paired_score_bootstrap(y, p, resamples=30, seed=42, batch=7)
        def score(labels, values):
            return np.array([np.mean([f1_score(labels, values[:, m, c], labels=[0, 1], average="macro", zero_division=0)
                                      for c in range(2)]) for m in range(3)])
        point = score(y, p)
        np.testing.assert_allclose(points, point[1:] - point[0])
        rng = np.random.default_rng(42)
        for i in range(30):
            idx = rng.integers(0, len(y), size=len(y))
            expected = score(y[idx], p[idx])
            np.testing.assert_allclose(samples[i], expected[1:] - expected[0], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
