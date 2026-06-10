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

| eval | steps | final relative L2 | spectral err v2 (weighted) | dispersion band error |
|---|---:|---:|---:|---:|
| best learned rollout | 128 | 0.364054 | 0.0716 | 0.1689 |

![Best rollout error](docs/assets/best_rollout_l2.png)
![Learned kernels](docs/assets/learned_kernels.png)
![Learned von Neumann spectrum](docs/assets/learned_von_neumann.png)

### Stability: dispersion overlay, not rho_max

A single max growth factor is not a quality score for a pattern-forming
system — the *truth* is linearly unstable at pattern wavenumbers. The
meaningful check is the NCA per-step growth factor rho(k) overlaid on the
true dispersion growth factor exp(lambda(k) * dt_frame) at the non-trivial
steady state (0.5, 0.2):

![Dispersion overlay](docs/assets/dispersion_overlay.png)

The trained NCA reproduces the qualitative picture — an unstable band at low
k, damping at high k — with `band_error = 0.169` over the union of unstable
bands: it underestimates peak growth (1.035 per frame vs the true 1.241),
shifts the most-unstable wavenumber up, and damps high wavenumbers far less
than the PDE (rho ~ 0.58 at k = pi vs ~ 0 for the truth). rho_max at the
trivial state remains as a secondary field in the eval JSON.

## Phase 1 Parameter Scan

Recomputed with `diagnostics_v2.spectral_error_v2` (the v1 per-band relative
mean was dominated by near-empty bands, producing the now-deleted 906/77
numbers). Headline metric is the truth-power-weighted mean.

| model | final relative L2 | spectral err (weighted) | spectral err (median) | spectral err (masked) | rho max |
|---|---:|---:|---:|---:|---:|
| gs_spots_fixed | 0.00903863 | 0.0104883 | 1.81847 | 0.0872802 | 0.820266 |
| gs_spots_learned | 0.00799748 | 0.00819119 | 0.530821 | 0.189906 | 0.8364 |
| gs_worms_fixed | 0.40565 | 0.287508 | 14.6616 | 0.715555 | 1.76428 |
| gs_worms_learned | 0.422054 | 0.372821 | 0.904483 | 0.775096 | 0.793219 |

The spots/worms parameter sets have no non-trivial homogeneous steady state
(F < 4(F+k)^2), so the dispersion band error is defined only for the base
parameter set; see the stability section below.

### Worms regime: retried with pattern statistics — verdict stands, failure

Pointwise L2 (~0.42) alone cannot distinguish "failed to learn" from
"trajectory decorrelated but statistics correct" in an initial-condition
sensitive regime, so the worms case was retried with the decisive test
(`experiments/phase_worms_stats.py`): a 256-frame rollout, comparing
radially averaged power spectra of the last 8 frames
(`diagnostics_v2.pattern_statistics`).

| channel | wavelength rel err | spectrum corr | thresholds |
|---|---:|---:|---|
| u | 0.889 | -0.025 | < 0.1 / > 0.9 |
| v | 0.889 | -0.118 | < 0.1 / > 0.9 |

![Worms pattern statistics](docs/assets/worms_pattern_stats.png)

The truth's pattern peak at k ≈ 0.5 is entirely absent from the NCA's
long-rollout state; instead the model sustains broadband power that *rises*
toward the grid scale — consistent with the under-damped high wavenumbers
seen in the dispersion overlay. Verdict: **genuine learning failure in this
regime**, not benign decorrelation (full numbers in
`results/phase_worms_stats.json`). `gs_worms_fixed` remains the separate
known-bad case (trivial-state rho_max = 1.76): a useful demonstration that
the diagnostics flag a bad model.

## Phase 4 Convergence Probe (v2 protocol)

Re-run under the corrected per-component dx-aware protocol
(`diagnostics_v2.DxAwareNCAv2`, both residual policies — see
`docs/convergence_protocol.md`). The previously reported dx-aware slope of
−0.61 was an artifact of the v1 dominant-order scaling and is **superseded**;
full numbers in `results/phase4_v2_convergence.json`.

Final relative L2, mean over 3 solver seeds, 64-frame rollout (learned model):

| store N | dx | naive | v2 freeze | v2 drop |
|---:|---:|---:|---:|---:|
| 32 | 2.0 | 0.486 | 0.446 | 0.634 |
| 64 | 1.0 | 0.229 | 0.229 | 0.636 |
| 128 | 0.5 | 0.489 | 0.367 | 0.636 |
| 256 | 0.25 | 0.597 | diverged | diverged |

![Phase 4 v2 convergence](docs/assets/phase4_v2_convergence.png)

Findings:

- **No grid convergence**, and the statement is **residual-limited**: the two
  residual policies disagree everywhere. `drop` already sits at L2 ≈ 0.64 at
  ratio = 1 (where `freeze` reproduces the base model exactly), so most of the
  learned model's function lives in the residual outside the
  {identity, ∂x, ∂y, Laplacian} span — max kernel `rel_residual` = 0.87
  (per-kernel breakdown in the results JSON `kernel_report`).
- Error is minimized at the training resolution for every protocol — a
  distribution-match artifact that a naive sweep would misread as an optimum.
- Refinement past dx = 0.5 makes the dx-aware model linearly unstable. This is
  expected: one NCA step spans a fixed dt_frame = 8, so the scaled Laplacian
  components grow as ratio² while dt stays put — *any* explicit scheme at
  dt = 8, dx = 0.25 would diverge for these diffusivities. The protocol probes
  spatial refinement only.
- The fixed-stencil model (residual exactly 0) is cleaner but diverges already
  at dx = 0.5; its nominal v2 slope (+0.70) rests on the two stable points
  only and should not be quoted as a convergence order.

## Phase 5 Extrapolation

Base-parameter model evaluated on unseen Gray-Scott parameter sets
(spectral errors recomputed with `spectral_error_v2`):

| model | final relative L2 | spectral err (weighted) | spectral err (median) | spectral err (masked) | rho max |
|---|---:|---:|---:|---:|---:|
| base_on_spots | 0.531291 | 0.365274 | 1.87328 | 4.89731 | 0.923379 |
| base_on_worms | 0.636361 | 0.245294 | 0.394305 | 0.295154 | 0.923379 |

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
