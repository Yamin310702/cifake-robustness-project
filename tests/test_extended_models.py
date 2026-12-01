"""Check cached/full inference agreement and frozen BatchNorm behavior."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from extended_models import FrozenTransferModel


class FrozenTransferTests(unittest.TestCase):
    def test_cached_features_and_full_model_agree_and_only_head_trains(self):
        for name, dimension in (("resnet18", 512), ("efficientnet_b0", 1280)):
            with self.subTest(model=name):
                model = FrozenTransferModel(name, pretrained=False)
                raw = torch.randint(0, 256, (2, 3, 32, 32), dtype=torch.uint8)
                before = {k: v.clone() for k, v in model.features.state_dict().items()}
                model.eval()
                with torch.no_grad():
                    cached = model.extract(raw, "cpu")
                    full = model(model.prepare(raw, "cpu"))
                    self.assertEqual(cached.shape, (2, dimension))
                    torch.testing.assert_close(full, model.head(cached))
                model.train()
                self.assertFalse(model.features.training)
                optimizer = torch.optim.Adam(model.head.parameters(), lr=.001)
                optimizer.zero_grad()
                loss = torch.nn.functional.cross_entropy(model.head(cached), torch.tensor([0, 1]))
                loss.backward()
                optimizer.step()
                self.assertTrue(all(p.grad is None for p in model.features.parameters()))
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.head.parameters()))
                self.assertTrue(all(torch.equal(v, before[k]) for k, v in model.features.state_dict().items()))


if __name__ == "__main__":
    unittest.main()
