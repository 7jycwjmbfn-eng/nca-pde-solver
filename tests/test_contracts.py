"""Minimal contract tests (CPU, fast): the invariants the diagnostics rely on.

1. DxAwareNCAv2 ratio=1 + freeze reproduces the base model exactly.
2. spectral_error_v2 of a field against itself is zero in every summary.
3. Perception kernel layout: output channel index = channel_idx * K + kernel_idx.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diagnostics_v2 import DxAwareNCAv2, spectral_error_v2  # noqa: E402
from nca_model import NCA  # noqa: E402


class DxAwareV2InvariantTest(unittest.TestCase):
    def test_ratio_one_freeze_reproduces_base_model(self):
        torch.manual_seed(0)
        model = NCA(channels=2, perception="learned", n_learned_kernels=4)
        model.eval()
        with torch.no_grad():
            # nontrivial mixed kernels and a non-zero MLP
            model.percep_weight += 0.3 * torch.randn_like(model.percep_weight)
            for p in model.update_mlp.parameters():
                p += 0.1 * torch.randn_like(p)

        wrap = DxAwareNCAv2(model, dx_train=1.0, residual_policy="freeze")
        x = torch.randn(2, 2, 16, 16)
        with torch.no_grad():
            base = model(x)
            scaled = wrap.forward(x, dx_test=1.0)
        self.assertLess((base - scaled).abs().max().item(), 1e-5)

    def test_other_ratios_still_finite(self):
        torch.manual_seed(0)
        model = NCA(channels=2, perception="learned", n_learned_kernels=4)
        model.eval()
        wrap = DxAwareNCAv2(model, dx_train=1.0, residual_policy="drop")
        x = torch.randn(1, 2, 16, 16)
        with torch.no_grad():
            out = wrap.forward(x, dx_test=0.5)
        self.assertTrue(torch.isfinite(out).all())


class SpectralErrorV2Test(unittest.TestCase):
    def test_identical_fields_zero_error(self):
        rng = np.random.default_rng(0)
        f = rng.random((4, 32, 32))
        r = spectral_error_v2(f, f)
        self.assertLess(r["weighted_mean"], 1e-10)
        self.assertLess(r["median"], 1e-10)
        self.assertLess(r["masked_mean"], 1e-10)
        self.assertGreater(r["n_masked_bands"], 0)

    def test_perturbed_fields_finite(self):
        rng = np.random.default_rng(0)
        f = rng.random((4, 32, 32))
        g = f + 0.05 * rng.random((4, 32, 32))
        r = spectral_error_v2(g, f)
        self.assertTrue(np.isfinite(r["weighted_mean"]))
        self.assertTrue(np.isfinite(r["masked_mean"]))


class KernelLayoutContractTest(unittest.TestCase):
    def test_perceive_channel_is_channel_times_k_plus_kernel(self):
        """Plant a unique stamp in kernel (c, j); only perception channel
        c*K + j may respond, and only to input channel c."""
        C, K = 3, 4
        model = NCA(channels=C, perception="learned", n_learned_kernels=K)
        model.eval()
        with torch.no_grad():
            model.percep_weight.zero_()
            for c in range(C):
                for j in range(K):
                    # delta kernel scaled by a unique value per (c, j)
                    model.percep_weight[c * K + j, 0, 1, 1] = float(
                        1 + c * 10 + j
                    )

        for c_in in range(C):
            x = torch.zeros(1, C, 5, 5)
            x[0, c_in] = 1.0
            with torch.no_grad():
                p = model.perceive(x)
            self.assertEqual(tuple(p.shape), (1, C * K, 5, 5))
            for c in range(C):
                for j in range(K):
                    expected = float(1 + c * 10 + j) if c == c_in else 0.0
                    self.assertTrue(
                        torch.allclose(
                            p[0, c * K + j], torch.full((5, 5), expected)
                        ),
                        msg=f"perception channel {c}*{K}+{j} broke the layout",
                    )


if __name__ == "__main__":
    unittest.main()
