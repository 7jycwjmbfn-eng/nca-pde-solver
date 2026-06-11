# NCA-as-PDE-Solver

Train a Neural Cellular Automata (NCA) to reproduce reaction-diffusion PDE
trajectories — then audit the trained local update rule **as a numerical
discretization scheme**: what operator did it learn, is it stable, does it
converge under grid refinement, where does its error live in spectrum?

This repository is about numerical behavior, not visual pattern quality.

## Headline results

**1. In the spots regime, a tiny NCA is a genuinely usable surrogate solver.**

| model | final relative L2 (64 steps) | spectral err v2 (weighted) |
|---|---:|---:|
| gs_spots_fixed   | **0.0090** | 0.0105 |
| gs_spots_learned | **0.0080** | 0.0082 |

Sub-1% pointwise error over the rollout, from a network with ~10k parameters
stepping only local 3×3 neighborhoods. For this regime the answer to "can an
NCA serve as a reaction-diffusion integrator" is simply yes.

**2. The NCA does not rediscover the Laplacian.**

![Learned kernels](docs/assets/learned_kernels.png)

Given freely learnable perception kernels, the trained model does **not**
converge to the classical differential stencils. Kernel 0 stays at its
identity initialization; the remaining kernels settle into diffuse mixed
stencils with large residuals outside the span of
{identity, ∂x, ∂y, Laplacian} — per-kernel `rel_residual` up to **0.87**
(`kernel_report` in `results/phase4_v2_convergence.json`). The NCA solves the
equation with a redundant, non-canonical basis — accuracy without
interpretability. This is the kind of statement the diagnostics here exist to
make quantitative.

The follow-up experiment makes the trade-off explicit. `nca_basis.BasisNCA`
*forces* every kernel into the basis span (learnable coefficients over the
four stencils, residual zero by construction; same recipe, same data). The
constrained model is fully interpretable — coefficients land on
identity + Laplacian with |c_∂x|, |c_∂y| < 0.005, i.e. it discovers isotropic
diffusion structure — and its dispersion peak growth is *closer* to the truth
(1.204 vs true 1.241, against 1.035 for the free model). But held-out
64-frame error rises from 0.23 to 0.56 (`results/phase_basis_eval.json`).
The off-span residual carries real function: interpretability costs roughly
2.4× in pointwise accuracy here.

**3. No grid convergence — and the statement is residual-limited.**

Our first dx-aware probe scaled each learned kernel by the order of its
*dominant* basis operator; because learned kernels are mixtures, that corrupts
their identity components at any ratio ≠ 1 and manufactured a spurious
negative slope (−0.61, now **superseded**). The corrected protocol
(`diagnostics_v2.DxAwareNCAv2`, see `docs/convergence_protocol.md`) decomposes
each kernel by least squares, scales each component by its own order, and
recomposes — provably exact at ratio = 1.

Final relative L2, mean over 3 solver seeds, 64-frame rollout (learned model):

| store N | dx | naive | v2 freeze | v2 drop |
|---:|---:|---:|---:|---:|
| 32 | 2.0 | 0.486 | 0.446 | 0.634 |
| 64 | 1.0 | 0.229 | 0.229 | 0.636 |
| 128 | 0.5 | 0.489 | 0.367 | 0.636 |
| 256 | 0.25 | 0.597 | diverged | diverged |

![Phase 4 v2 convergence](docs/assets/phase4_v2_convergence.png)

The two residual policies disagree everywhere — `drop` already sits at
L2 ≈ 0.64 at ratio = 1, where `freeze` reproduces the base model exactly — so
most of the learned model's function lives in the residual outside the
differential-operator span. Error bottoms at the training resolution (a
distribution-match artifact), and refinement past dx = 0.5 is linearly
unstable at the fixed per-frame step dt = 8, as it would be for *any*
explicit scheme at these diffusivities. Full numbers, per-seed rows, and the
kernel report: `results/phase4_v2_convergence.json`.

The basis-constrained model removes the caveat: with residual zero by
construction the dx-aware protocol is exact (`freeze` ≡ `drop`), and the
verdict is unchanged — error is *flat* in dx over the stable window
(slope ≈ 0) and the model still diverges at ratio ≥ 2
(`results/phase4_v2_basis_convergence.json`,
`docs/assets/phase4_v2_basis_convergence.png`). **The no-convergence
conclusion is therefore not residual-limited**: an NCA whose step is locked
to one stored frame is simply not a convergent spatial discretization —
refinement at fixed dt_frame is structurally unstable, exactly as explicit
stability analysis predicts.

The temporal axis fails too, and in the opposite direction of a consistent
scheme. Retraining one model per frame interval (identical recipe, same
physical span, held-out eval at the same physical horizon T = 512;
`experiments/phase_dt_scan.py`):

| dt_frame | steps to T=512 | final L2 |
|---:|---:|---:|
| 16 | 32 | 0.183 |
| 8 | 64 | 0.255 |
| 4 | 128 | 0.589 |

![Temporal refinement](docs/assets/dt_scan.png)

Error *grows* as dt_frame shrinks (slope −0.84): each per-frame map is easier
to fit, but per-step error does not shrink proportionally with dt, so taking
4× more steps accumulates more error. Neither axis of refinement behaves like
a convergent discretization (`results/phase_dt_scan.json`).

## Stability: dispersion overlay, not rho_max

A single max growth factor is not a quality score for a pattern-forming
system — the *truth* is linearly unstable at pattern wavenumbers. The
meaningful check is the NCA per-step growth factor ρ(k) overlaid on the true
dispersion growth factor exp(λ(k)·Δt_frame) at the **non-trivial** steady
state (0.5, 0.2):

![Dispersion overlay](docs/assets/dispersion_overlay.png)

The trained NCA reproduces the qualitative picture — an unstable band at low
k, damping at high k — with `band_error = 0.169` over the union of unstable
bands: it underestimates peak growth (1.035 per frame vs the true 1.241),
shifts the most-unstable wavenumber up, and damps high wavenumbers far less
than the PDE (ρ ≈ 0.58 at k = π vs ≈ 0 for the truth). ρ_max at the trivial
state remains a secondary field in the eval JSON.

## Worms regime: retried with pattern statistics — failure confirmed

Pointwise L2 (~0.42) alone cannot distinguish "failed to learn" from
"trajectory decorrelated but statistics correct" in an initial-condition
sensitive regime. The decisive test (`experiments/phase_worms_stats.py`):
256-frame rollout, radially averaged power spectra of the last 8 frames
(`diagnostics_v2.pattern_statistics`).

| channel | wavelength rel err | spectrum corr | thresholds |
|---|---:|---:|---|
| u | 0.889 | -0.025 | < 0.1 / > 0.9 |
| v | 0.889 | -0.118 | < 0.1 / > 0.9 |

![Worms pattern statistics](docs/assets/worms_pattern_stats.png)

The truth's pattern peak at k ≈ 0.5 is entirely absent; the NCA sustains
broadband power that *rises* toward the grid scale — consistent with the
under-damped high-k tail in the dispersion overlay. Verdict: **genuine
learning failure in this regime**, not benign decorrelation
(`results/phase_worms_stats.json`). `gs_worms_fixed` remains the separate
known-bad case (trivial-state ρ_max = 1.76): a useful demonstration that the
diagnostics flag a bad model.

Rescue attempt (suggested by the diagnosis): retraining with a spectral loss
term. Weight 0.25 lifts the long-rollout spectrum correlation from ≈ −0.1 to
0.54/0.77 (u/v) — directionally right, but far below the 0.9 threshold and
the dominant wavelength stays wrong; weight 1.0 over-weights the spectrum and
regresses to negative correlation. The failure verdict is robust to this
intervention (`results/phase_worms_rescue.json`).

## Allen-Cahn: the conclusions transfer

A second PDE (`experiments/phase_allen_cahn.py`: Allen-Cahn, eps = 1,
dt_frame = 1, held-out eval seed) replicates the Gray-Scott picture
(`results/phase_allen_cahn.json`):

| perception | final L2 (64 steps from structured state) | max kernel rel_residual |
|---|---:|---:|
| fixed | diverged | 0.0 |
| learned | **0.166** | **0.90** |
| basis | 0.296 | 0.0 |

- The learned NCA is again a serviceable surrogate for the *deterministic*
  propagation phase, and again does it with kernels far outside the
  differential-operator span (rel_residual 0.90 — the non-canonical-basis
  finding is not Gray-Scott specific).
- The basis constraint again costs roughly 1.8× in accuracy.
- The fixed-stencil rollout model again goes linearly unstable.
- Evaluated from t = 0 instead, every model's pointwise L2 exceeds 1: the
  noise-to-domains transient is initial-condition sensitive, so trajectories
  must decorrelate — the same lesson the worms regime taught. Start
  evaluations from a structured state (the script's default).

## Full evaluation tables

Phase 1 parameter scan, recomputed with `diagnostics_v2.spectral_error_v2`
(the v1 per-band relative mean was dominated by near-empty bands; its 906/77
numbers are deleted). Headline metric is the truth-power-weighted mean. The
spots/worms parameter sets admit no non-trivial homogeneous steady state
(F < 4(F+k)²), so dispersion band error is defined only for the base set.

| model | final relative L2 | spectral err (weighted) | spectral err (median) | spectral err (masked) | rho max |
|---|---:|---:|---:|---:|---:|
| gs_spots_fixed | 0.00903863 | 0.0104883 | 1.81847 | 0.0872802 | 0.820266 |
| gs_spots_learned | 0.00799748 | 0.00819119 | 0.530821 | 0.189906 | 0.8364 |
| gs_worms_fixed | 0.40565 | 0.287508 | 14.6616 | 0.715555 | 1.76428 |
| gs_worms_learned | 0.422054 | 0.372821 | 0.904483 | 0.775096 | 0.793219 |

Best base-parameter checkpoint (learned perception, deterministic update,
rollout fine-tune), 128-step rollout: final relative L2 0.364, spectral err
v2 (weighted) 0.0716, dispersion band error 0.169.

Phase 5 extrapolation — base-parameter model on unseen Gray-Scott parameters:

| model | final relative L2 | spectral err (weighted) | spectral err (median) | spectral err (masked) | rho max |
|---|---:|---:|---:|---:|---:|
| base_on_spots | 0.531291 | 0.365274 | 1.87328 | 4.89731 | 0.923379 |
| base_on_worms | 0.636361 | 0.245294 | 0.394305 | 0.295154 | 0.923379 |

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

python evaluate.py \
  --checkpoint outputs/checkpoints/nca_learned_det_rollout_long.safetensors \
  --data outputs/data/gray_scott_N64_full.h5 \
  --out-dir outputs/eval/learned_rollout --steps 128 --device cuda

python experiments/phase4_convergence_v2.py \
  --checkpoints learned=outputs/checkpoints/nca_learned_det_rollout_long.safetensors \
  --seeds 7,8,9 --device cuda
```

Windows (PowerShell): same flags; use `.\.venv\Scripts\python` and backtick
line continuations.

## Repository layout

- `solvers.py` — IMEX pseudo-spectral Gray-Scott / Allen-Cahn truth solvers
- `nca_model.py` — fixed/learned perception NCA
- `nca_basis.py` — basis-constrained perception (`BasisNCA`, zero residual by
  construction) and the `build_model` factory
- `diagnostics.py` — v1 diagnostics (operator extraction, von Neumann, …)
- `diagnostics_v2.py` — corrected convergence protocol, robust spectral
  metric, dispersion overlay, pattern statistics
- `data/generate.py` — config-driven HDF5 generation (fine-solve → downsample)
- `train.py` / `evaluate.py` / `viz.py` — training, evaluation, figures
- `experiments/` — reproducible phase scripts
- `docs/convergence_protocol.md` — why naive cross-grid testing of an NCA is
  meaningless (the stencil has dx baked in) and what to do instead
- `results/` — committed summary JSON/Markdown for each phase

## License

MIT. See `LICENSE`.
