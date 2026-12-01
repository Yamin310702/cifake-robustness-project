from pathlib import Path
import io
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import torch
from spatial_frequency_cnn import SpatialFrequencyCNN, spectrum_from_uint8, prepare_inputs


class SpatialFrequencyTests(unittest.TestCase):
    def test_spectrum_identifies_known_frequency_and_is_translation_invariant(self):
        wave = np.round(127 + 100 * np.cos(2 * np.pi * 4 * np.arange(32) / 32)).astype(np.uint8)
        images = np.broadcast_to(wave, (1, 3, 32, 32)).copy()
        actual = spectrum_from_uint8(images).numpy()
        peaks = set(np.argpartition(actual[0, 0].ravel(), -2)[-2:])
        self.assertEqual(peaks, {16 * 32 + 12, 16 * 32 + 20})
        shifted = spectrum_from_uint8(np.roll(images, 3, axis=-1)).numpy()
        np.testing.assert_allclose(actual, shifted, rtol=1e-5, atol=1e-5)
        self.assertTrue(torch.isfinite(spectrum_from_uint8(np.full_like(images, 255))).all())
        with self.assertRaises(ValueError):
            spectrum_from_uint8(images.astype(float))

    def test_all_learned_components_train_and_checkpoint_reloads(self):
        torch.manual_seed(42)
        pixels = torch.randint(0, 256, (4, 3, 32, 32), dtype=torch.uint8)
        rgb, spectrum = prepare_inputs(pixels, 'cpu')
        for variant in ('rgb_only', 'rgb_frequency'):
            with self.subTest(variant=variant):
                model = SpatialFrequencyCNN(variant)
                optimizer = torch.optim.Adam(model.parameters(), lr=.001)
                logits = model(rgb, spectrum)
                self.assertEqual(tuple(logits.shape), (4, 2))
                loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 0, 1]))
                loss.backward()
                for name, p in model.named_parameters():
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(torch.isfinite(p.grad).all(), name)
                self.assertGreater(model.rgb_branch[0].weight.grad.abs().sum().item(), 0)
                if variant == 'rgb_frequency':
                    self.assertGreater(model.frequency_branch[0].weight.grad.abs().sum().item(), 0)
                    self.assertGreater(model.gate[0].weight.grad.abs().sum().item(), 0)
                before = model.rgb_branch[0].weight.detach().clone()
                optimizer.step()
                self.assertFalse(torch.equal(before, model.rgb_branch[0].weight))
                model.eval()
                expected = model(rgb, spectrum).detach()
                buffer = io.BytesIO()
                torch.save(model.state_dict(), buffer)
                buffer.seek(0)
                restored = SpatialFrequencyCNN(variant).eval()
                restored.load_state_dict(torch.load(buffer, weights_only=True), strict=True)
                torch.testing.assert_close(restored(rgb, spectrum), expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
