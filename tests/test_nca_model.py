import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nca_model import FIXED_KERNELS, IDENTITY, NCA  # noqa: E402


class NCAModelTest(unittest.TestCase):
    def test_fixed_perception_kernel_layout(self):
        model = NCA(channels=2, perception="fixed", stochastic=False)

        self.assertEqual(model.K, 4)
        self.assertIn("percep_weight", dict(model.named_buffers()))
        self.assertNotIn("percep_weight", dict(model.named_parameters()))

        kernels = model.get_kernels()
        self.assertEqual(tuple(kernels.shape), (2, 4, 3, 3))
        self.assertTrue(torch.allclose(kernels[0], FIXED_KERNELS))
        self.assertTrue(torch.allclose(kernels[1], FIXED_KERNELS))

        x = torch.zeros(1, 2, 5, 5)
        x[:, 0] = 2.0
        x[:, 1] = 3.0
        p = model.perceive(x)
        self.assertEqual(tuple(p.shape), (1, 8, 5, 5))
        self.assertTrue(torch.allclose(p[:, 0], torch.full((1, 5, 5), 2.0)))
        self.assertTrue(torch.allclose(p[:, 4], torch.full((1, 5, 5), 3.0)))
        self.assertLess(float(p[:, 1:4].abs().max()), 1e-6)
        self.assertLess(float(p[:, 5:8].abs().max()), 1e-6)

    def test_learned_perception_identity_seed_and_parameter(self):
        torch.manual_seed(1)
        model = NCA(channels=3, perception="learned", n_learned_kernels=5)

        self.assertEqual(model.K, 5)
        self.assertIn("percep_weight", dict(model.named_parameters()))
        self.assertNotIn("percep_weight", dict(model.named_buffers()))

        kernels = model.get_kernels()
        self.assertEqual(tuple(kernels.shape), (3, 5, 3, 3))
        for c in range(3):
            self.assertTrue(torch.allclose(kernels[c, 0], IDENTITY))

    def test_forward_eval_and_rollout_shapes_start_from_identity_update(self):
        model = NCA(channels=2, perception="fixed", stochastic=False)
        model.eval()
        x = torch.randn(4, 2, 6, 6)

        with torch.no_grad():
            y = model(x)
            xs = model.rollout(x, 3)

        self.assertEqual(tuple(y.shape), tuple(x.shape))
        self.assertTrue(torch.allclose(y, x))
        self.assertEqual(tuple(xs.shape), (4, 4, 2, 6, 6))
        self.assertTrue(torch.allclose(xs[0], x))

    def test_stochastic_mask_only_applies_in_training(self):
        model = NCA(
            channels=1,
            perception="fixed",
            dt_nca=0.25,
            stochastic=True,
            fire_rate=0.0,
        )
        with torch.no_grad():
            model.update_mlp[-1].weight.zero_()
            model.update_mlp[-1].bias.fill_(2.0)

        x = torch.zeros(1, 1, 4, 4)
        model.train()
        y_train = model(x)
        model.eval()
        y_eval = model(x)

        self.assertTrue(torch.allclose(y_train, x))
        self.assertTrue(torch.allclose(y_eval, torch.full_like(x, 0.5)))

    def test_invalid_perception_raises(self):
        with self.assertRaises(ValueError):
            NCA(channels=1, perception="sobelish")


if __name__ == "__main__":
    unittest.main()
