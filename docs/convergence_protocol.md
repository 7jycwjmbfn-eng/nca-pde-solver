# Convergence testing for a trained NCA: the traps and the protocol

This note records why measuring grid convergence of a trained NCA is subtle,
why our first attempt (v1) produced a spurious negative slope, and what the
current protocol (`diagnostics_v2.DxAwareNCAv2`) actually does. Read it before
quoting any Phase 4 number.

## 1. Why naive cross-resolution testing is meaningless

A classical finite-difference scheme is written in terms of `dx`: refine the
grid and the same code automatically uses the smaller spacing. A trained NCA is
not. Its 3×3 perception stencils are **dimensionless arrays of learned
weights** — the training grid spacing `dx_train` is baked into them. The model
has no `dx` input; it only ever sees neighbor values.

Concretely: suppose training data had `dx_train = 1` and the model learned a
stencil that approximates `0.16 * lap(u)` per frame. Evaluate that same stencil
on an `N=128` grid of the same physical domain (`dx = 0.5`) and the discrete
Laplacian it computes is now scaled wrong by a factor `(dx_train/dx)^2 = 4`:
the model diffuses 4× too strongly relative to the physical operator. First
derivatives are off by a factor 2, identity components by 1. A naive
cross-resolution sweep therefore measures a model applied to a *different
effective PDE* at every resolution. Whatever curve comes out, it is not a
convergence order.

Two further consequences:

- At the training resolution the naive model is evaluated in-distribution, so
  the error-vs-dx curve tends to have a *minimum at `dx_train`* — an artifact
  of distribution match, not of consistency.
- The ground-truth initial conditions are seeded in grid indices
  (`solvers.py`), so different resolutions are different realizations of the
  regime. Single-seed sweeps confound realization difficulty with resolution;
  the v2 experiment averages over seeds for this reason.

## 2. Why the v1 dx-aware protocol manufactured a negative slope

`diagnostics.DxAwareNCA` (v1) tried to undo the baked-in `dx` by classifying
each learned kernel by its **dominant** basis operator (identity, ∂x, ∂y,
Laplacian) and scaling the *whole kernel's perception output* by
`ratio^order_of_dominant`, with `ratio = dx_train / dx_test`.

Learned kernels are mixtures. A "Laplacian-dominant" kernel typically also
carries a significant identity component (the model routes its own state
through it). Whole-kernel scaling multiplies that identity component by
`ratio²` as well — at `ratio = 2` the model suddenly sees 4× its own state on
those channels; at `ratio = 0.5` it sees a quarter. The corruption grows
monotonically as `ratio` departs from 1 in either direction, i.e. **error
increases under refinement by construction**. On a log-log error-vs-dx plot
that reads as a negative slope (our v1 run: −0.61). The artifact says nothing
about the model; it is a property of the wrapper. The v1 Phase 4 numbers are
therefore superseded.

## 3. The v2 protocol: decompose → scale per component → recompose

`diagnostics_v2.DxAwareNCAv2` removes the dominant-order approximation:

1. **Decompose** each 3×3 kernel by least squares in the operator basis
   `{identity, ∂x, ∂y, Laplacian}`:
   `k = c_id*I + c_x*Dx + c_y*Dy + c_lap*L + R`, where `R` is the residual
   outside the basis span.
2. **Scale each component by its own order**: identity ×1, first derivatives
   ×`ratio`, Laplacian ×`ratio²`.
3. **Recompose** the stencil and run the model with the rebuilt weights.

At `dx_test = dx_train` the recomposition (with the residual kept) is exactly
the original kernel, so the wrapper provably reproduces the base model — the
smoke test in `diagnostics_v2.py` asserts this invariant.

### The residual policies, and what they tell you

The residual `R` has no well-defined differential order, so no principled
scaling exists for it. Two policies bracket the options:

- **`freeze`**: keep `R` unscaled (treat it as order 0). Correct at ratio = 1;
  an assumption elsewhere.
- **`drop`**: remove `R` entirely. Isolates the part of the model that *can*
  be given a dimensional reading.

Run both. If their conclusions agree, the dx-aware reading is robust. If they
disagree — or if `drop` already degrades the model at `ratio = 1` — the model's
function lives substantially in the residual, and **no dx-aware convergence
statement is trustworthy for this checkpoint**. That is itself a result:
report it as "residual-limited". The per-kernel `rel_residual` values in
`wrap.kernel_report` (saved into the Phase 4 v2 results JSON) identify which
kernels are responsible.

### Limits of the v2 protocol

- It still assumes the *MLP* is resolution-independent, i.e. all dx-dependence
  lives in the perception stencils. A model that learned dx-dependent feature
  scales inside the MLP nonlinearity is outside the protocol's reach.
- The basis is the four classical 3×3 stencils; a model using rotated or
  higher-order-accurate stencil combinations shows up as residual even though
  it is "differential" in nature.
- One NCA step is locked to one stored frame (`dt_frame`); the protocol probes
  spatial refinement only, not temporal.

## Where this is used

- `experiments/phase4_convergence_v2.py` — the Phase 4 v2 convergence scan
  (three curves: naive / v2-freeze / v2-drop, per-seed and seed-averaged,
  kernel report included in the JSON).
- `results/phase4_v2_convergence.json` — current numbers.
- `AGENTS.md` — the convergence non-negotiable points here.
