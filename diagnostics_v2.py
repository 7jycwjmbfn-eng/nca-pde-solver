"""
diagnostics_v2.py -- Corrected and extended diagnostics.

Drop-in companion to diagnostics.py. Fixes three interpretation traps found in
the first full run, and adds the statistics needed for sensitive regimes.

1. DxAwareNCAv2 (fixes the negative-convergence-slope artifact)
   v1 classified each learned kernel by its DOMINANT basis operator and scaled
   the whole kernel by ratio^order. Learned kernels are mixtures, so the
   identity component of a "laplacian-dominant" kernel got wrongly multiplied
   by ratio^2 -- error grows as ratio departs from 1, producing a spurious
   negative convergence slope.
   v2 decomposes each kernel by least squares into
       c_id*I + c_x*Dx + c_y*Dy + c_lap*L + residual,
   scales EACH COMPONENT by its own order (I: 1, Dx/Dy: ratio, L: ratio^2),
   recomposes the stencil, and runs the model with the recomposed weights.
   The residual (the part outside the basis span) has no well-defined order;
   policy "freeze" keeps it unscaled and reports its relative norm so you know
   how trustworthy the dx-aware interpretation is per kernel.

2. spectral_error_v2 (fixes the "906" metric blow-up)
   v1 averaged per-band relative errors with denominator truth_power + 1e-12;
   bands where the truth has ~zero power dominate the mean. v2 reports a
   truth-power-WEIGHTED mean, the median, and a masked mean over bands holding
   a meaningful fraction of the truth's energy.

3. dispersion_comparison (fixes the rho_max misreading)
   A single rho_max treats instability as bad. For pattern-forming systems the
   TRUTH is linearly unstable at pattern wavenumbers; fidelity means the NCA's
   per-step growth factor rho(k) matches the truth's exp(lambda_max(k)*dt_frame)
   curve -- including where both exceed 1. This module computes both curves on
   the same radial wavenumber axis. Run it at the NON-TRIVIAL steady state.

4. pattern_statistics (right metric for the worms regime)
   Pointwise L2 must decorrelate for chaotic/initial-condition-sensitive
   patterns; "L2=0.42" alone cannot distinguish "failed to learn" from
   "trajectory decorrelated but statistics correct". Compare radially averaged
   power spectra and dominant pattern wavelength instead.

All functions verified by the smoke test at the bottom of this file.
"""

import numpy as np
import torch
import torch.nn.functional as Fn

from diagnostics import _BASIS, kernel_symbol

_BASIS_ORDER = {"identity": 0, "d_dx": 1, "d_dy": 1, "laplacian": 2}


# ============================================================
# 1. DxAwareNCAv2: decompose -> scale per component -> recompose
# ============================================================

def decompose_kernel(kernel_3x3):
    """
    Least-squares decomposition of a 3x3 kernel in the differential-operator
    basis. Returns (coeffs: dict, residual: np.ndarray [3,3], rel_residual: float).
    """
    names = list(_BASIS)
    B = np.stack([_BASIS[n].ravel() for n in names], axis=1)        # [9, 4]
    k = np.asarray(kernel_3x3, dtype=float)
    coef, *_ = np.linalg.lstsq(B, k.ravel(), rcond=None)
    recon = (B @ coef).reshape(3, 3)
    residual = k - recon
    rel = float(np.linalg.norm(residual) / (np.linalg.norm(k) + 1e-12))
    return dict(zip(names, coef)), residual, rel


class DxAwareNCAv2:
    """
    Wrap a trained NCA; rebuild perception stencils with dimensionally correct
    per-COMPONENT scaling for a test grid spacing.

        k(dx_test) = c_id*I + ratio*(c_x*Dx + c_y*Dy) + ratio^2*c_lap*L + R_term
        ratio = dx_train / dx_test

    residual_policy:
        "freeze" (default) -- residual kept unscaled (order-0 assumption).
        "drop"             -- residual removed; isolates the basis part.
    Run both: if conclusions differ, the dx-aware reading is residual-limited
    and `kernel_report` tells you which kernels are responsible.

    Invariant (verified in smoke test): at dx_test == dx_train, "freeze"
    reproduces the base model's forward EXACTLY (recon + residual == original).
    """

    def __init__(self, model, dx_train, residual_policy="freeze"):
        assert residual_policy in ("freeze", "drop")
        self.model = model
        self.dx_train = float(dx_train)
        self.residual_policy = residual_policy

        kernels = model.get_kernels().numpy()                       # [C, K, 3, 3]
        C, K = kernels.shape[:2]
        self.C, self.K = C, K
        self.coeffs = np.zeros((C, K, 4))                           # id, dx, dy, lap
        self.residuals = np.zeros((C, K, 3, 3))
        self.kernel_report = []
        names = list(_BASIS)
        for c in range(C):
            for j in range(K):
                cf, res, rel = decompose_kernel(kernels[c, j])
                self.coeffs[c, j] = [cf[n] for n in names]
                self.residuals[c, j] = res
                self.kernel_report.append(
                    dict(channel=c, kernel_idx=j, rel_residual=round(rel, 4),
                         coeffs={n: round(float(v), 4) for n, v in cf.items()})
                )

    def _scaled_weight(self, dx_test, device, dtype):
        ratio = self.dx_train / float(dx_test)
        names = list(_BASIS)
        scale = {n: ratio ** _BASIS_ORDER[n] for n in names}
        W = np.zeros((self.C * self.K, 1, 3, 3), dtype=np.float64)
        for c in range(self.C):
            for j in range(self.K):
                k = sum(self.coeffs[c, j, i] * scale[n] * _BASIS[n]
                        for i, n in enumerate(names))
                if self.residual_policy == "freeze":
                    k = k + self.residuals[c, j]
                W[c * self.K + j, 0] = k
        return torch.tensor(W, device=device, dtype=dtype)

    def forward(self, x, dx_test):
        W = self._scaled_weight(dx_test, x.device, x.dtype)
        xp = Fn.pad(x, (1, 1, 1, 1), mode="circular")
        p = Fn.conv2d(xp, W, groups=self.C)
        delta = self.model.update_mlp(p)
        return x + self.model.dt_nca * delta

    def rollout(self, x0, n_steps, dx_test):
        W = self._scaled_weight(dx_test, x0.device, x0.dtype)      # build once
        xs, x = [x0], x0
        for _ in range(n_steps):
            xp = Fn.pad(x, (1, 1, 1, 1), mode="circular")
            delta = self.model.update_mlp(Fn.conv2d(xp, W, groups=self.C))
            x = x + self.model.dt_nca * delta
            xs.append(x)
        return torch.stack(xs)

    def max_rel_residual(self):
        return max(r["rel_residual"] for r in self.kernel_report)


# ============================================================
# 2. spectral_error_v2: power-weighted, blow-up proof
# ============================================================

def spectral_error_v2(pred, truth, dx=1.0, energy_mask_frac=1e-4):
    """
    Radially averaged spectral comparison that cannot be dominated by
    near-empty bands.

    Returns dict:
        k_radial          band centers
        rel_err           per-band |P_pred - P_truth| / P_truth  (как v1)
        truth_power       per-band truth power (the weights)
        weighted_mean     sum(P_truth * rel_err) / sum(P_truth)   <- headline
        median            median of rel_err over all bands
        masked_mean       mean over bands with P_truth > frac * max(P_truth)
        n_masked_bands    how many bands passed the mask
    """
    def _radial_power(field):
        P = np.abs(np.fft.fft2(field)) ** 2 / field.shape[-1] ** 2
        return P.reshape(-1, *P.shape[-2:]).mean(0)

    P, T = _radial_power(np.asarray(pred)), _radial_power(np.asarray(truth))
    N = P.shape[-1]
    k1 = 2 * np.pi * np.fft.fftfreq(N, d=dx)
    KX, KY = np.meshgrid(k1, k1, indexing="ij")
    kmag = np.sqrt(KX ** 2 + KY ** 2).ravel()

    nbins = N // 2
    bins = np.linspace(0, kmag.max(), nbins + 1)
    idx = np.digitize(kmag, bins)
    k_rad, err, tp = [], [], []
    Pf, Tf = P.ravel(), T.ravel()
    for b in range(1, nbins + 1):
        m = idx == b
        if not m.any():
            continue
        pe, te = Pf[m].mean(), Tf[m].mean()
        k_rad.append(0.5 * (bins[b - 1] + bins[b]))
        err.append(abs(pe - te) / (te + 1e-12))
        tp.append(te)
    k_rad, err, tp = map(np.asarray, (k_rad, err, tp))

    mask = tp > energy_mask_frac * tp.max()
    return dict(
        k_radial=k_rad, rel_err=err, truth_power=tp,
        weighted_mean=float((tp * err).sum() / (tp.sum() + 1e-30)),
        median=float(np.median(err)),
        masked_mean=float(err[mask].mean()) if mask.any() else float("nan"),
        n_masked_bands=int(mask.sum()),
    )


# ============================================================
# 3. dispersion comparison: NCA rho(k) vs truth growth factor
# ============================================================

def gray_scott_dispersion(F, k, Du, Dv, steady_state, k_radial, dt_frame):
    """
    Linear dispersion of the TRUE Gray-Scott PDE about a homogeneous steady
    state, expressed as a per-NCA-step growth factor for direct overlay with
    von Neumann rho(k).

        reaction Jacobian at (u*, v*):
            A = [[-v*^2 - F,   -2 u* v*       ],
                 [ v*^2,        2 u* v* - (F+k)]]
        M(q)        = A - q^2 diag(Du, Dv)
        lambda(q)   = max Re eig M(q)            (continuous growth rate)
        g_true(q)   = exp(lambda(q) * dt_frame)  (growth per stored frame)

    dt_frame MUST be the physical time between stored frames that the NCA was
    trained to step across (solver dt * save_every; read it from HDF5 attrs).
    Getting dt_frame wrong shifts the whole curve -- the most likely user error.
    """
    u, v = steady_state
    A = np.array([[-v * v - F, -2 * u * v],
                  [v * v, 2 * u * v - (F + k)]])
    lam = np.empty_like(np.asarray(k_radial, dtype=float))
    for i, q in enumerate(k_radial):
        M = A - (q * q) * np.diag([Du, Dv])
        lam[i] = np.max(np.linalg.eigvals(M).real)
    return np.exp(lam * dt_frame)


def nca_growth_radial(model, steady_state, dx=1.0, k_radial=None, n_k=128):
    """
    von Neumann growth factor along a 1D radial wavenumber sweep (ky=0),
    same linearization as diagnostics.von_neumann_growth but on the axis you
    actually plot against the truth dispersion. Returns (k_radial, rho).
    """
    if k_radial is None:
        k_radial = np.linspace(0.0, np.pi / dx, n_k)
    C, K = model.C, model.K
    s_star = np.asarray(steady_state, dtype=float)
    kernels = model.get_kernels().numpy()
    dt = float(model.dt_nca.detach().cpu())

    p_star = np.array([kernels[c, j].sum() * s_star[c]
                       for c in range(C) for j in range(K)])

    def mlp_vec(p_flat):
        return model.update_mlp(p_flat.view(1, C * K, 1, 1)).view(C)

    p_t = torch.tensor(p_star, dtype=torch.float32, requires_grad=True)
    J = torch.autograd.functional.jacobian(mlp_vec, p_t).detach().cpu().numpy()

    I = np.eye(C)
    rho = np.empty_like(np.asarray(k_radial, dtype=float))
    for i, q in enumerate(k_radial):
        S = np.zeros((C * K, C), dtype=np.complex128)
        for c in range(C):
            for j in range(K):
                S[c * K + j, c] = kernel_symbol(
                    kernels[c, j], np.array(q), np.array(0.0), dx)
        G = I + dt * (J @ S)
        rho[i] = np.max(np.abs(np.linalg.eigvals(G)))
    return np.asarray(k_radial), rho


def dispersion_comparison(model, F, k, Du, Dv, steady_state, dx, dt_frame,
                          n_k=128):
    """
    One call -> everything needed for the dispersion overlay figure.
    Returns dict(k_radial, rho_nca, g_true, band_error).
    band_error = mean |rho_nca - g_true| over the band where either exceeds 1
    (the pattern-forming band -- where matching actually matters); falls back
    to the full sweep if neither curve ever exceeds 1.
    """
    k_rad, rho = nca_growth_radial(model, steady_state, dx=dx, n_k=n_k)
    g_true = gray_scott_dispersion(F, k, Du, Dv, steady_state, k_rad, dt_frame)
    band = (rho > 1.0) | (g_true > 1.0)
    if not band.any():
        band = np.ones_like(rho, dtype=bool)
    return dict(k_radial=k_rad, rho_nca=rho, g_true=g_true,
                band_error=float(np.abs(rho - g_true)[band].mean()))


# ============================================================
# 4. pattern statistics: the right metric for decorrelating regimes
# ============================================================

def radial_power_spectrum(field, dx=1.0):
    """Radially averaged power spectrum of [..., H, W]. -> (k_radial, P(k))."""
    P = np.abs(np.fft.fft2(np.asarray(field))) ** 2 / field.shape[-1] ** 2
    P = P.reshape(-1, *P.shape[-2:]).mean(0)
    N = P.shape[-1]
    k1 = 2 * np.pi * np.fft.fftfreq(N, d=dx)
    KX, KY = np.meshgrid(k1, k1, indexing="ij")
    kmag = np.sqrt(KX ** 2 + KY ** 2).ravel()
    nbins = N // 2
    bins = np.linspace(0, kmag.max(), nbins + 1)
    idx = np.digitize(kmag, bins)
    k_rad, power = [], []
    Pf = P.ravel()
    for b in range(1, nbins + 1):
        m = idx == b
        if m.any():
            k_rad.append(0.5 * (bins[b - 1] + bins[b]))
            power.append(Pf[m].mean())
    return np.asarray(k_rad), np.asarray(power)


def pattern_statistics(pred, truth, dx=1.0, skip_dc_bands=1):
    """
    Statistical pattern comparison for regimes where pointwise L2 decorrelates.

        dominant wavelength: lambda* = 2*pi / argmax_k P(k)  (DC bands skipped)
        spectrum_corr: Pearson correlation of log10 spectra
        wavelength_rel_err: |lambda_pred - lambda_truth| / lambda_truth

    Verdict guide: wavelength_rel_err small + spectrum_corr high while L2 is
    large  =>  "trajectory decorrelated, statistics right" -- a much stronger
    statement than the L2 number alone, and the honest one for worms.
    """
    kp, Pp = radial_power_spectrum(pred, dx)
    kt, Pt = radial_power_spectrum(truth, dx)
    s = slice(skip_dc_bands, None)
    kp, Pp, kt, Pt = kp[s], Pp[s], kt[s], Pt[s]

    lam_p = 2 * np.pi / kp[np.argmax(Pp)]
    lam_t = 2 * np.pi / kt[np.argmax(Pt)]
    lp, lt = np.log10(Pp + 1e-20), np.log10(Pt + 1e-20)
    corr = float(np.corrcoef(lp, lt)[0, 1])
    return dict(
        dominant_wavelength_pred=float(lam_p),
        dominant_wavelength_truth=float(lam_t),
        wavelength_rel_err=float(abs(lam_p - lam_t) / lam_t),
        spectrum_corr=corr,
    )


# ============================================================
# smoke tests
# ============================================================
if __name__ == "__main__":
    from nca_model import NCA

    torch.manual_seed(0)
    np.random.seed(0)

    # -- DxAwareNCAv2 invariant: ratio=1 + freeze == base model exactly --
    m = NCA(channels=2, perception="learned", n_learned_kernels=4)
    m.eval()
    # give kernels nontrivial mixed structure
    with torch.no_grad():
        m.percep_weight += 0.3 * torch.randn_like(m.percep_weight)
        for p in m.update_mlp.parameters():
            p += 0.1 * torch.randn_like(p)
    x = torch.randn(2, 2, 32, 32)
    wrap = DxAwareNCAv2(m, dx_train=1.0, residual_policy="freeze")
    with torch.no_grad():
        base, scaled = m(x), wrap.forward(x, dx_test=1.0)
    err = (base - scaled).abs().max().item()
    print(f"[v2] ratio=1 invariant: max|diff| = {err:.2e}")
    assert err < 1e-5, "ratio=1 must reproduce base model"
    print(f"[v2] max kernel rel_residual = {wrap.max_rel_residual():.3f}")
    with torch.no_grad():
        out_half = wrap.forward(x, dx_test=0.5)          # runs, differs
    assert torch.isfinite(out_half).all()

    # -- spectral_error_v2: identical fields -> all zeros; never blows up --
    f = np.random.rand(4, 64, 64)
    r = spectral_error_v2(f, f)
    print(f"[spec] identical fields: weighted={r['weighted_mean']:.2e} "
          f"median={r['median']:.2e} masked_bands={r['n_masked_bands']}")
    assert r["weighted_mean"] < 1e-10 and r["median"] < 1e-10
    g = f + 0.05 * np.random.rand(*f.shape)
    r2 = spectral_error_v2(g, f)
    assert np.isfinite(r2["weighted_mean"]) and np.isfinite(r2["masked_mean"])
    print(f"[spec] perturbed: weighted={r2['weighted_mean']:.3f} "
          f"median={r2['median']:.3f} (v1-style naive mean could blow up)")

    # -- dispersion: untrained-ish NCA rho ~ flat; truth curve sane --
    states = [(1.0, 0.0)]
    res = dispersion_comparison(m, F=0.04, k=0.06, Du=0.16, Dv=0.08,
                                steady_state=states[0], dx=1.0, dt_frame=16.0,
                                n_k=48)
    print(f"[disp] g_true(q=0)={res['g_true'][0]:.4f} (<1: (1,0) stable), "
          f"band_error={res['band_error']:.4f}")
    assert res["g_true"][0] < 1.0
    assert np.isfinite(res["rho_nca"]).all()

    # -- pattern stats: same field -> wavelength err 0, corr 1 --
    ps = pattern_statistics(f, f)
    print(f"[pattern] self: wl_err={ps['wavelength_rel_err']:.2e} "
          f"corr={ps['spectrum_corr']:.4f}")
    assert ps["wavelength_rel_err"] < 1e-12 and ps["spectrum_corr"] > 0.999

    print("\nall smoke tests passed")
