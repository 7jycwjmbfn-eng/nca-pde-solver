# AGENTS.md -- NCA-as-PDE-Solver Project Rules

This project trains Neural Cellular Automata (NCA) to reproduce
reaction-diffusion PDE trajectories, then audits the trained NCA as a learned
numerical discretization scheme.

## Core Files

Do not change the scientific contracts of:

- `solvers.py`: ground-truth IMEX pseudo-spectral solvers with periodic boundary
  conditions.
- `nca_model.py`: NCA architecture and perception-kernel layout.
- `diagnostics.py`: numerical diagnostics and operator extraction.

The perception channel layout is fixed:

```text
perception_channel_index = channel_idx * K + kernel_idx
```

## Non-Negotiables

- NCA perception padding must be circular, matching the periodic solvers.
- The NCA update MLP final layer starts at zero initialization.
- Stochastic update masks apply only during training.
- Ground truth data should be solved on a finer grid / smaller time step and
  then downsampled for storage. Store `solve_N`, `solve_dt`, `dx`, and `dt`.
- Evaluation metrics must be numerical: relative L2, spectral error, operator
  fidelity, convergence order, stability/growth spectra. Do not add perceptual
  image-quality metrics.
- Rollout training must use random bounded rollout length, gradient clipping,
  and a state pool.
- Convergence tests must use `diagnostics_v2.DxAwareNCAv2` (run both residual
  policies) or an explicitly dx-aware protocol. See
  `docs/convergence_protocol.md` for why naive cross-resolution testing and
  the v1 dominant-order scaling are both invalid.

## Local Storage

Avoid large outputs on `C:`. Default generated data, checkpoints, and figures to
`outputs/` unless the user requests another location.
