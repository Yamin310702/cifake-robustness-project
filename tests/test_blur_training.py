from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import torch
from blur_training import PairedSpatialFrequencyCNN, blur_view, paired_losses
from spatial_frequency_cnn import SpatialFrequencyCNN, spectrum_from_uint8, prepare_inputs


class BlurTrainingTests(unittest.TestCase):
    def test_pairing_reproducible_and_spectrum_comes_from_blurred_pixels(self):
        images = torch.from_numpy(np.random.default_rng(42).integers(0, 256, (5, 3, 32, 32), dtype=np.uint8))
        altered, spectrum, radii = blur_view(images, np.random.default_rng(43))
        again, _, radii_again = blur_view(images, np.random.default_rng(43))
        self.assertTrue(torch.equal(altered, again))
        np.testing.assert_array_equal(radii, radii_again)
        self.assertTrue(((radii >= .2) & (radii <= 1.5)).all())
        self.assertTrue(torch.equal(spectrum, spectrum_from_uint8(altered)))
        self.assertFalse(torch.equal(spectrum, spectrum_from_uint8(images)))
        self.assertEqual(altered.dtype, torch.uint8)

    def test_consistency_is_symmetric_zero_for_identical_views_and_has_gradients(self):
        torch.manual_seed(42)
        a, b = [torch.randn(6, 2, requires_grad=True) for _ in range(2)]
        fa, fb = [torch.randn(6, 128, requires_grad=True) for _ in range(2)]
        labels = torch.arange(6) % 2
        loss, ce, feature, prediction = paired_losses(a, b, fa, fb, labels, .1, .1)
        reverse = paired_losses(b, a, fb, fa, labels, .1, .1)
        torch.testing.assert_close(loss, reverse[0])
        self.assertGreaterEqual(feature.item(), -1e-6)
        self.assertGreaterEqual(prediction.item(), -1e-6)
        loss.backward()
        for value in [a, b, fa, fb]:
            self.assertTrue(torch.isfinite(value.grad).all())
            self.assertGreater(value.grad.abs().sum().item(), 0)
        same = paired_losses(a.detach(), a.detach(), fa.detach(), fa.detach(), labels, .1, .1)
        self.assertAlmostEqual(same[2].item(), 0, places=6)
        self.assertAlmostEqual(same[3].item(), 0, places=6)
        torch.testing.assert_close(ce, paired_losses(a.detach(), b.detach(), fa.detach(), fb.detach(), labels)[0])

    def test_feature_access_preserves_original_checkpoint_and_logits(self):
        torch.manual_seed(42)
        original = SpatialFrequencyCNN('rgb_frequency').eval()
        paired = PairedSpatialFrequencyCNN('rgb_frequency').eval()
        paired.load_state_dict(original.state_dict(), strict=True)
        images = torch.randint(0, 256, (4, 3, 32, 32), dtype=torch.uint8)
        rgb, spectrum = prepare_inputs(images, 'cpu')
        logits, features = paired.forward_with_features(rgb, spectrum)
        torch.testing.assert_close(logits, original(rgb, spectrum), rtol=0, atol=0)
        self.assertEqual(tuple(features.shape), (4, 128))


if __name__ == '__main__':
    unittest.main()
