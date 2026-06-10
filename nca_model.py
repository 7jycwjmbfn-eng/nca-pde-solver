"""
nca_model.py -- NCA architecture.

This module is intentionally small and explicit: diagnostics code reads the
perception kernels directly, so the kernel layout is part of the public
contract.

Setting A (perception="fixed"):
  Fixed kernels are [identity, d/dx, d/dy, laplacian], applied depthwise to
  every state channel.

Setting B (perception="learned"):
  Perception kernels are learnable 3x3 depthwise convolutions. Kernel 0 for
  each channel starts as identity so the model keeps access to its own state at
  initialization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# Standard finite-difference stencils used by fixed perception and as the
# theoretical reference for learned-kernel diagnostics.
IDENTITY = torch.tensor([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=torch.float32)
D_DX = torch.tensor(
    [[0, 0, 0], [-0.5, 0, 0.5], [0, 0, 0]], dtype=torch.float32
)
D_DY = D_DX.t().contiguous()
LAPLACE = torch.tensor(
    [[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32
)
FIXED_KERNELS = torch.stack([IDENTITY, D_DX, D_DY, LAPLACE])  # [4, 3, 3]


class NCA(nn.Module):
    """
    One NCA step:
        p = perceive(x)          # [B, C*K, H, W]
        delta = update_mlp(p)    # [B, C, H, W], per-pixel MLP via 1x1 convs
        x_new = x + dt_nca * mask * delta

    Kernel layout contract used by diagnostics:
        Perception uses groups=C conv. Output channels are grouped as:
        [ch0*k0, ch0*k1, ..., ch0*kK-1, ch1*k0, ...]
        i.e. perception_channel_index = channel_idx * K + kernel_idx.
    """

    def __init__(
        self,
        channels,
        perception="learned",
        n_learned_kernels=4,
        hidden=128,
        dt_nca=1.0,
        learn_dt=False,
        stochastic=True,
        fire_rate=0.5,
    ):
        super().__init__()
        self.C = channels
        self.perception = perception
        self.stochastic = stochastic
        self.fire_rate = fire_rate

        if perception == "fixed":
            self.K = FIXED_KERNELS.shape[0]
            # [C*K, 1, 3, 3]; each input channel reuses the same fixed stencil set.
            w = FIXED_KERNELS.unsqueeze(1).repeat(channels, 1, 1, 1)
            self.register_buffer("percep_weight", w)
        elif perception == "learned":
            self.K = n_learned_kernels
            w = torch.randn(channels * self.K, 1, 3, 3) * 0.1
            for c in range(channels):
                w[c * self.K + 0, 0] = IDENTITY
            self.percep_weight = nn.Parameter(w)
        else:
            raise ValueError(perception)

        # Per-pixel MLP: C*K -> hidden -> C, implemented with 1x1 convs.
        self.update_mlp = nn.Sequential(
            nn.Conv2d(channels * self.K, hidden, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, 1),
        )
        # Start from an identity update, the standard NCA stability trick.
        nn.init.zeros_(self.update_mlp[-1].weight)
        nn.init.zeros_(self.update_mlp[-1].bias)

        if learn_dt:
            self.dt_nca = nn.Parameter(torch.tensor(float(dt_nca)))
        else:
            self.register_buffer("dt_nca", torch.tensor(float(dt_nca)))

    def perceive(self, x):
        # Circular padding must match the periodic ground-truth solvers.
        xp = F.pad(x, (1, 1, 1, 1), mode="circular")
        return F.conv2d(xp, self.percep_weight, groups=self.C)

    def forward(self, x):
        p = self.perceive(x)
        delta = self.update_mlp(p)
        if self.stochastic and self.training:
            mask = (torch.rand_like(x[:, :1]) < self.fire_rate).float()
            delta = delta * mask
        return x + self.dt_nca * delta

    def rollout(self, x0, n_steps):
        """Recursively predict n_steps and return [n_steps+1, B, C, H, W]."""
        xs = [x0]
        x = x0
        for _ in range(n_steps):
            x = self.forward(x)
            xs.append(x)
        return torch.stack(xs)

    @torch.no_grad()
    def get_kernels(self):
        """
        Return perception kernels [C, K, 3, 3] for diagnostics.

        Layout matches forward: kernel (c, j) is stored at w[c*K + j].
        """
        w = self.percep_weight.detach().cpu()
        return w.view(self.C, self.K, 3, 3)
