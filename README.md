# NCA-as-PDE-Solver

Train a Neural Cellular Automata (NCA) model to reproduce reaction-diffusion
PDE trajectories, then audit the trained local update rule as a learned
numerical discretization scheme.

This repository is intentionally about numerical behavior, not visual pattern
quality. The main diagnostics are relative L2 error, spectral error, operator
extraction, von Neumann growth, and grid-convergence probes.

## Current Result

Best current checkpoint from the local run:

```text
learned perception + deterministic update + rollout long fine-tune
```

The checkpoint itself is not committed because generated model artifacts should
live outside Git. Reproduce it with the commands below.

| eval | steps | final relative L2 | spectral error mean | rho max |
|---|---:|---:|---:|---:|
| best learned rollout | 128 | 0.364054 | 1.12701 | 0.923882 |

![Best rollout error](docs/assets/best_rollout_l2.png)
![Learned kernels](docs/assets/learned_kernels.png)
![Learned von Neumann spectrum](docs/assets/learned_von_neumann.png)

## Phase 1 Parameter Scan

| model | final relative L2 | spectral error mean | rho max |
|---|---:|---:|---:|
| gs_spots_fixed | 0.00903863 | 77.7636 | 0.820266 |
| gs_spots_learned | 0.00799748 | 12.8599 | 0.8364 |
| gs_worms_fixed | 0.40565 | 906.855 | 1.76428 |
| gs_worms_learned | 0.422054 | 21.0402 | 0.793219 |

## Phase 4 Convergence Probe

The learned model does not show clean cross-grid convergence under the current
dx-aware interpretation.

| model | naive slope | dx-aware slope |
|---|---:|---:|
| learned | 0.0946206 | -0.610867 |

![Learned convergence](docs/assets/learned_convergence.png)

## Phase 5 Extrapolation

Base-parameter model evaluated on unseen Gray-Scott parameter sets:

| model | final relative L2 | spectral error mean | rho max |
|---|---:|---:|---:|
| base_on_spots | 0.531291 | 3.49736 | 0.923379 |
| base_on_worms | 0.636361 | 0.738791 | 0.923379 |

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Use `--device cuda` when a CUDA PyTorch environment is available; otherwise use
`--device cpu` for smaller smoke runs.

## Reproduce Phase 0

```powershell
python data\generate.py --config data\configs\phase0_gray_scott_full.yaml

python train.py `
  --data outputs\data\gray_scott_N64_full.h5 `
  --out outputs\checkpoints\nca_learned_det_onestep.safetensors `
  --mode one_step `
  --perception learned `
  --no-stochastic `
  --device cuda `
  --train-steps 5000

python train.py `
  --data outputs\data\gray_scott_N64_full.h5 `
  --out outputs\checkpoints\nca_learned_det_rollout_long.safetensors `
  --mode rollout `
  --perception learned `
  --no-stochastic `
  --device cuda `
  --train-steps 3000 `
  --k-min 4 `
  --k-max 16 `
  --clip-grad-norm 1.0 `
  --init-checkpoint outputs\checkpoints\nca_learned_det_onestep.safetensors
```

## Repository Layout

- `solvers.py`: IMEX pseudo-spectral Gray-Scott and Allen-Cahn truth solvers.
- `nca_model.py`: fixed/learned perception NCA architecture.
- `diagnostics.py`: spectral error, operator extraction, Laplacian fidelity,
  von Neumann growth, dx-aware wrapper.
- `data/generate.py`: HDF5 dataset generation from configs.
- `train.py`: one-step and rollout training.
- `evaluate.py`: checkpoint evaluation and diagnostic export.
- `viz.py`: plots and GIF generation.
- `experiments/`: reproducible phase scripts.
- `docs/convergence_protocol.md`: why naive cross-grid testing of an NCA is
  meaningless and how the dx-aware v2 protocol works.
- `docs/assets/`: first-run diagnostic figures.
- `results/`: first-run summary JSON/Markdown.

## License

MIT. See `LICENSE`.
