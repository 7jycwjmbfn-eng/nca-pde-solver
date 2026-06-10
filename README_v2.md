# NCA-as-PDE-Solver

Train a Neural Cellular Automata (NCA) to reproduce reaction-diffusion PDE
trajectories — then audit the trained local update rule **as a numerical
discretization scheme**: what operator did it learn, is it stable, does it
converge under grid refinement, where does its error live in spectrum?

This repository is about numerical behavior, not visual pattern quality.

## Headline results

**1. In the spots regime, a tiny NCA is a genuinely usable surrogate solver.**

| model | final relative L2 (128 steps) |
|---|---:|
| gs_spots_fixed   | **0.0090** |
| gs_spots_learned | **0.0080** |

Sub-1% pointwise error over a 128-step rollout, from a network with ~10k
parameters stepping only local 3×3 neighborhoods. For this regime the answer
to "can an NCA serve as a reaction-diffusion integrator" is simply yes.

**2. The NCA does not rediscover the Laplacian.**

![Learned kernels](docs/assets/learned_kernels.png)

Given freely learnable perception kernels, the trained model does **not**
converge to the classical differential stencils. Kernel 0 stays at its
identity initialization; the remaining kernels settle into diffuse mixed
stencils with large residuals outside the span of
{identity, ∂x, ∂y, Laplacian} (see `results/` operator-extraction tables).
The NCA solves the equation with a redundant, non-canonical basis — accuracy
without interpretability. This is the kind of statement the diagnostics here
exist to make quantitative.

**3. Cross-grid convergence is an open question — and the first protocol was
biased.**

Our initial dx-aware probe scaled each learned kernel by the order of its
*dominant* basis operator. Because learned kernels are mixtures, this corrupts
their identity components at any ratio ≠ 1 and manufactures a spurious
negative slope. `diagnostics_v2.DxAwareNCAv2` fixes this by decomposing each
kernel (least squares), scaling each component by its own order, and
recomposing — provably exact at ratio = 1. Convergence numbers will be
re-reported under the v2 protocol; until then, treat the Phase 4 table as
superseded.

## Honest caveats (read before quoting numbers)

- **Worms-regime L2 (~0.42) is not yet evidence of failure.** That regime is
  sensitive to initial conditions; pointwise L2 must decorrelate over long
  rollouts. The decisive test is statistical — dominant pattern wavelength and
  radial spectrum correlation (`diagnostics_v2.pattern_statistics`) — and is
  pending. `gs_worms_fixed` is the exception: its trivial-state growth factor
  (ρ_max = 1.76) and exploding spectrum mark it as a genuinely failed run.
- **Spectral-error means from the first run are inflated.** The v1 metric
  divides by per-band truth power, so near-empty bands dominate the mean
  (hence values like 906). Use `diagnostics_v2.spectral_error_v2`
  (power-weighted / median / masked) for all new numbers.
- **A single ρ_max is not a quality score.** Pattern-forming systems are
  *supposed* to be linearly unstable at pattern wavenumbers. The meaningful
  check is the overlay of NCA ρ(k) against the true dispersion growth factor
  exp(λ(k)·Δt_frame) at the **non-trivial** steady state
  (`diagnostics_v2.dispersion_comparison`).

## How the audit works

1. **Ground truth**: IMEX pseudo-spectral solvers (`solvers.py`), periodic
   boundaries, solved on a finer grid / smaller dt and downsampled — never
   train and evaluate against the same coarse solve.
2. **Model**: depthwise perception (fixed differential stencils, or learned
   3×3 kernels) + per-pixel MLP, residual update (`nca_model.py`). The
   perception channel layout `channel*K + kernel` is a contract the
   diagnostics rely on.
3. **Diagnostics** (`diagnostics.py`, `diagnostics_v2.py`): operator
   extraction, modified-wavenumber fidelity, von Neumann growth via exact
   linearization (autograd Jacobian × kernel symbols), dx-aware convergence,
   spectral and pattern statistics.

## Reproduce (Phase 0)

Linux / macOS:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python data/generate.py --config data/configs/phase0_gray_scott_full.yaml

python train.py \
  --data outputs/data/gray_scott_N64_full.h5 \
  --out outputs/checkpoints/nca_learned_det_onestep.safetensors \
  --mode one_step --perception learned --no-stochastic \
  --device cuda --train-steps 5000

python train.py \
  --data outputs/data/gray_scott_N64_full.h5 \
  --out outputs/checkpoints/nca_learned_det_rollout_long.safetensors \
  --mode rollout --perception learned --no-stochastic \
  --device cuda --train-steps 3000 \
  --k-min 4 --k-max 16 --clip-grad-norm 1.0 \
  --init-checkpoint outputs/checkpoints/nca_learned_det_onestep.safetensors
```

Windows (PowerShell): same flags; use `.\.venv\Scripts\python` and backtick
line continuations.

## Repository layout

- `solvers.py` — IMEX pseudo-spectral Gray-Scott / Allen-Cahn truth solvers
- `nca_model.py` — fixed/learned perception NCA
- `diagnostics.py` — v1 diagnostics (operator extraction, von Neumann, …)
- `diagnostics_v2.py` — corrected convergence protocol, robust spectral
  metric, dispersion overlay, pattern statistics
- `data/generate.py` — config-driven HDF5 generation (fine-solve → downsample)
- `train.py` / `evaluate.py` / `viz.py` — training, evaluation, figures
- `experiments/` — reproducible phase scripts
- `docs/convergence_protocol.md` — why naive cross-grid testing of an NCA is
  meaningless (the stencil has dx baked in) and what to do instead

## License

MIT. See `LICENSE`.
