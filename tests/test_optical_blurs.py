from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
from optical_blurs import CONDITIONS, kernel, apply_blur


class OpticalBlurTests(unittest.TestCase):
    def test_flux_centroid_and_constant_field_preserved(self):
        values = np.zeros((2, 3, 32, 32), np.uint8)
        values[0, 0] = 17
        values[0, 1] = 127
        values[1] = 255
        for c in CONDITIONS:
            with self.subTest(condition=c['name']):
                k = kernel(c)
                self.assertTrue(np.isfinite(k).all() and (k >= 0).all())
                self.assertAlmostEqual(float(k.sum()), 1, places=6)
                yy, xx = np.indices(k.shape)
                self.assertAlmostEqual(float((k * xx).sum()), (len(k)-1)/2, places=5)
                self.assertAlmostEqual(float((k * yy).sum()), (len(k)-1)/2, places=5)
                np.testing.assert_array_equal(apply_blur(values, c), values)

    def test_direction_disk_symmetry_and_no_channel_or_batch_mixing(self):
        h = {'family': 'motion', 'strength': 5, 'angle': 0}
        v = {**h, 'angle': 90}
        np.testing.assert_allclose(kernel(h).T, kernel(v), atol=1e-7)
        d = kernel({'family': 'defocus', 'strength': 2})
        np.testing.assert_allclose(d, np.rot90(d), atol=1e-7)
        values = np.zeros((2, 3, 32, 32), np.uint8)
        values[0, 0, 16, 16] = 255
        out = apply_blur(values, h)
        self.assertFalse(out[1].any())
        self.assertFalse(out[0, 1:].any())
        self.assertFalse(out[0, 0, :16].any())
        self.assertGreater(np.count_nonzero(out[0, 0, 16]), 1)
        np.testing.assert_array_equal(values, apply_blur(values, CONDITIONS[0]))


if __name__ == '__main__':
    unittest.main()
