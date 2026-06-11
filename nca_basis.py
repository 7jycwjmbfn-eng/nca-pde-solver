"""Basis-constrained NCA: perception kernels confined to the operator span.

The round-2 audit found that the freely-learned NCA keeps most of its function
in kernel components OUTSIDE span{identity, d/dx, d/dy, laplacian}
(rel_residual up to 0.87), which makes every dx-aware convergence statement
residual-limited. This module asks the follow-up question directly:

    force the residual to be zero BY CONSTRUCTION -- each perception kernel a
    learnable linear combination of the four classical stencils -- and see
    (a) how much accuracy that costs, and (b) whether the model then converges
    under the (now exact) dx-aware protocol.

If accuracy holds and convergence appears, the residual was redundant. If
accuracy collapses, the residual is functional and "NCA as a classical
differential scheme" is the wrong frame for what these models learn.

This file deliberately does NOT touch nca_model.py: BasisNCA subclasses NCA
and only re-parameterizes the perception weights. The kernel layout contract
(perception channel = channel*K + kernel_idx), circular padding, zero-init
update MLP, and the diagnostics-facing API (get_kernels, update_mlp, dt_nca,
C, K) are all inherited unchanged, so every existing diagnostic -- including
DxAwareNCAv2 -- works on it as-is.
"""

import torch
import torch.nn as nn

from nca_model import D_DX, D_DY, IDENTITY, LAPLACE, NCA


class BasisNCA(NCA):
    """
    NCA whose perception kernels are k = c_id*I + c_x*Dx + c_y*Dy + c_lap*L
    with learnable coefficients c (shape [C*K, 4]). Kernel 0 of each channel
    starts as pure identity, matching the learned-perception initialization.
    """

    def __init__(
        self,
        channels,
        n_learned_kernels=4,
        hidden=128,
        dt_nca=1.0,
        learn_dt=False,
        stochastic=True,
        fire_rate=0.5,
    ):
        super().__init__(
            channels,
            perception="learned",
            n_learned_kernels=n_learned_kernels,
            hidden=hidden,
            dt_nca=dt_nca,
            learn_dt=learn_dt,
            stochastic=stochastic,
            fire_rate=fire_rate,
        )
        # Replace the free 3x3 parameterization with basis coefficients. The
        # parent registered percep_weight as a Parameter; remove it so the
        # only perception degrees of freedom are the coefficients.
        del self._parameters["percep_weight"]

        basis = torch.stack([IDENTITY, D_DX, D_DY, LAPLACE])  # [4, 3, 3]
        self.register_buffer("basis_flat", basis.reshape(4, 9))

        coeffs = 0.1 * torch.randn(channels * self.K, 4)
        for c in range(channels):
            coeffs[c * self.K + 0] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        self.percep_coeffs = nn.Parameter(coeffs)

    @property
    def percep_weight(self):
        """Composed [C*K, 1, 3, 3] stencils; in the basis span by construction."""
        w = self.percep_coeffs @ self.basis_flat
        return w.view(self.C * self.K, 1, 3, 3)


def build_model(model_config):
    """
    Construct NCA or BasisNCA from a checkpoint/CLI model_config dict.
    perception == "basis" selects BasisNCA; anything else is the stock NCA.
    """
    cfg = dict(model_config)
    if cfg.get("perception") == "basis":
        cfg.pop("perception")
        return BasisNCA(**cfg)
    return NCA(**cfg)


if __name__ == "__main__":
    import numpy as np

    from diagnostics_v2 import DxAwareNCAv2

    torch.manual_seed(0)
    m = BasisNCA(channels=2, n_learned_kernels=4, stochastic=False)
    m.eval()

    # state_dict carries coefficients, not raw stencils
    assert "percep_coeffs" in m.state_dict()
    assert "percep_weight" not in m.state_dict()
    names = [n for n, _ in m.named_parameters()]
    assert "percep_coeffs" in names and "percep_weight" not in names

    # identity seeding of kernel 0, layout contract intact
    k = m.get_kernels()
    assert k.shape == (2, 4, 3, 3)
    assert torch.allclose(k[0, 0], IDENTITY) and torch.allclose(k[1, 0], IDENTITY)
    print("[basis] identity seed + layout ok")

    # forward/rollout run and start as the identity map (zero-init MLP)
    x = torch.randn(2, 2, 16, 16)
    with torch.no_grad():
        y = m(x)
    assert torch.allclose(y, x), "zero-init update must start as identity map"
    print("[basis] zero-init identity update ok")

    # gradients reach the coefficients
    m2 = BasisNCA(channels=2, n_learned_kernels=4, stochastic=False)
    out = m2(x).sum() + m2.percep_weight.sum()
    out.backward()
    assert m2.percep_coeffs.grad is not None
    print("[basis] coefficient gradients ok")

    # the whole point: zero residual under the v2 decomposition, and the
    # dx-aware reinterpretation is exact at ratio=1
    with torch.no_grad():
        m.percep_coeffs += 0.3 * torch.randn_like(m.percep_coeffs)
        for p in m.update_mlp.parameters():
            p += 0.1 * torch.randn_like(p)
    wrap = DxAwareNCAv2(m, dx_train=1.0, residual_policy="freeze")
    rr = wrap.max_rel_residual()
    print(f"[basis] max rel_residual = {rr:.2e}")
    assert rr < 1e-6
    with torch.no_grad():
        base, scaled = m(x), wrap.forward(x, dx_test=1.0)
    err = (base - scaled).abs().max().item()
    print(f"[basis] ratio=1 invariant: max|diff| = {err:.2e}")
    assert err < 1e-5
    drop = DxAwareNCAv2(m, dx_train=1.0, residual_policy="drop")
    with torch.no_grad():
        scaled_drop = drop.forward(x, dx_test=1.0)
    assert (base - scaled_drop).abs().max().item() < 1e-5, (
        "freeze and drop must coincide when the residual is zero"
    )
    print("[basis] freeze == drop (zero residual) ok")

    # build_model round-trip
    cfg = dict(channels=2, perception="basis", n_learned_kernels=4,
               hidden=128, dt_nca=1.0, learn_dt=False, stochastic=False,
               fire_rate=0.5)
    m3 = build_model(cfg)
    assert isinstance(m3, BasisNCA)
    m3.load_state_dict(m.state_dict())
    with torch.no_grad():
        assert torch.allclose(m3(x), m(x))
    print("[basis] build_model + state_dict round-trip ok")

    print("\nall basis smoke tests passed")
