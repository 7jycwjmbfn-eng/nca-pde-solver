"""
Diagnostics for treating a trained NCA as a numerical discretization scheme.

The functions here read nca_model.NCA perception kernels using the layout:
perception_channel_index = channel_idx * K + kernel_idx.
"""

import numpy as np
import torch
from scipy.optimize import fsolve


def kernel_symbol(kernel_3x3, KX, KY, dx):
    """
    Fourier symbol of a 3x3 convolution kernel on exp(i k.x).

    The kernel center is [1, 1]. Returns a complex array with the same shape as
    KX/KY.
    """
    ker = np.asarray(kernel_3x3)
    sym = np.zeros_like(KX, dtype=np.complex128)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            sym += ker[a + 1, b + 1] * np.exp(1j * (KX * a * dx + KY * b * dx))
    return sym


def spectral_error(pred, truth, dx=1.0):
    """
    Radially averaged power-spectrum relative error.

    pred, truth: arrays with spatial axes in the last two dimensions.
    Returns (k_radial, rel_err_per_band).
    """
    P = np.abs(np.fft.fft2(pred)) ** 2 / pred.shape[-1] ** 2
    T = np.abs(np.fft.fft2(truth)) ** 2 / truth.shape[-1] ** 2
    P = P.reshape(-1, *P.shape[-2:]).mean(0)
    T = T.reshape(-1, *T.shape[-2:]).mean(0)

    N = P.shape[-1]
    k1 = 2 * np.pi * np.fft.fftfreq(N, d=dx)
    KX, KY = np.meshgrid(k1, k1, indexing="ij")
    kmag = np.sqrt(KX**2 + KY**2)

    nbins = N // 2
    bins = np.linspace(0, kmag.max(), nbins + 1)
    idx = np.digitize(kmag.ravel(), bins)
    k_rad, err = [], []
    for b in range(1, nbins + 1):
        mask = idx == b
        if not mask.any():
            continue
        pe = P.ravel()[mask].mean()
        te = T.ravel()[mask].mean()
        k_rad.append(0.5 * (bins[b - 1] + bins[b]))
        err.append(abs(pe - te) / (te + 1e-12))
    return np.array(k_rad), np.array(err)


_BASIS = {
    "identity": np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], float),
    "d_dx": np.array([[0, 0, 0], [-0.5, 0, 0.5], [0, 0, 0]], float),
    "d_dy": np.array([[0, -0.5, 0], [0, 0, 0], [0, 0.5, 0]], float),
    "laplacian": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float),
}


def identify_operators(model, tol=1e-2):
    """
    Fit each perception kernel to {identity, d/dx, d/dy, laplacian}.

    Returns a list of dictionaries with coefficients, residuals, sums, and a
    centrosymmetry flag.
    """
    kernels = model.get_kernels().numpy()
    names = list(_BASIS)
    B = np.stack([_BASIS[n].ravel() for n in names], axis=1)
    out = []
    for c in range(kernels.shape[0]):
        for j in range(kernels.shape[1]):
            k = kernels[c, j]
            coef, *_ = np.linalg.lstsq(B, k.ravel(), rcond=None)
            recon = (B @ coef).reshape(3, 3)
            res = np.linalg.norm(k - recon) / (np.linalg.norm(k) + 1e-12)
            out.append(
                dict(
                    channel=c,
                    kernel_idx=j,
                    coeffs={n: round(float(a), 4) for n, a in zip(names, coef)},
                    residual=round(float(res), 4),
                    sum=round(float(k.sum()), 4),
                    symmetric=bool(np.allclose(k, k[::-1, ::-1], atol=tol)),
                )
            )
    return out


def laplacian_fidelity(kernel_3x3, dx=1.0, n=200):
    """
    Compare a kernel's real Fourier symbol along ky=0 with ideal -kx^2.
    """
    kx = np.linspace(0, np.pi / dx, n)
    KX, KY = kx, np.zeros_like(kx)
    sym = kernel_symbol(kernel_3x3, KX, KY, dx)
    return kx, np.real(sym), -(kx**2)


def gray_scott_steady_states(F, k):
    """Gray-Scott homogeneous steady states."""
    states = [(1.0, 0.0)]

    def eqs(s):
        u, v = s
        return [-u * v * v + F * (1 - u), u * v * v - (F + k) * v]

    for guess in [(0.3, 0.3), (0.5, 0.2)]:
        sol = fsolve(eqs, guess, full_output=True)
        s, _info, ier, _msg = sol
        if ier == 1 and s[1] > 1e-4 and np.allclose(eqs(s), 0, atol=1e-6):
            states.append((float(s[0]), float(s[1])))
    return states


def von_neumann_growth(model, steady_state, dx=1.0, n_k=64):
    """
    Linearize the nonlinear NCA update around a homogeneous steady state and
    return spectral radius rho(k) over a 2D wavenumber grid.
    """
    C, K = model.C, model.K
    s_star = np.asarray(steady_state, dtype=float)
    kernels = model.get_kernels().numpy()
    dt = float(model.dt_nca.detach().cpu())

    p_star = np.array(
        [kernels[c, j].sum() * s_star[c] for c in range(C) for j in range(K)]
    )
    mlp = model.update_mlp

    def mlp_vec(p_flat):
        x = p_flat.view(1, C * K, 1, 1)
        return mlp(x).view(C)

    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    p_t = torch.tensor(p_star, dtype=torch.float32, device=device, requires_grad=True)
    J = torch.autograd.functional.jacobian(mlp_vec, p_t).detach().cpu().numpy()

    kk = np.linspace(-np.pi / dx, np.pi / dx, n_k)
    KX, KY = np.meshgrid(kk, kk, indexing="ij")
    rho = np.zeros_like(KX)

    I = np.eye(C)
    for ix in range(n_k):
        for iy in range(n_k):
            kx, ky = KX[ix, iy], KY[ix, iy]
            S = np.zeros((C * K, C), dtype=np.complex128)
            for c in range(C):
                for j in range(K):
                    sym = kernel_symbol(kernels[c, j], np.array(kx), np.array(ky), dx)
                    S[c * K + j, c] = sym
            G = I + dt * (J @ S)
            rho[ix, iy] = np.max(np.abs(np.linalg.eigvals(G)))
    return KX, KY, rho


class DxAwareNCA:
    """
    Wrap a trained NCA and scale perception channels for a test dx.

    identity: ratio^0; first derivatives: ratio^1; laplacian: ratio^2 where
    ratio = dx_train / dx_test.
    """

    def __init__(self, model, dx_train):
        self.model = model
        self.dx_train = dx_train
        info = identify_operators(model)
        self.order = np.zeros((model.C, model.K), dtype=int)
        for it in info:
            coeffs = it["coeffs"]
            dom = max(coeffs, key=lambda name: abs(coeffs[name]))
            self.order[it["channel"], it["kernel_idx"]] = {
                "identity": 0,
                "d_dx": 1,
                "d_dy": 1,
                "laplacian": 2,
            }[dom]

    def scaled_forward(self, x, dx_test):
        import torch.nn.functional as Fn

        ratio = self.dx_train / dx_test
        C, K = self.model.C, self.model.K
        xp = Fn.pad(x, (1, 1, 1, 1), mode="circular")
        p = Fn.conv2d(xp, self.model.percep_weight, groups=C)

        scale = np.ones(C * K, dtype=np.float32)
        for c in range(C):
            for j in range(K):
                scale[c * K + j] = ratio ** self.order[c, j]
        scale_t = torch.tensor(scale, device=x.device).view(1, C * K, 1, 1)
        delta = self.model.update_mlp(p * scale_t)
        return x + self.model.dt_nca * delta


def relative_l2(pred, truth):
    """Standard relative L2 field error."""
    pred, truth = np.asarray(pred), np.asarray(truth)
    return np.linalg.norm(pred - truth) / (np.linalg.norm(truth) + 1e-12)


if __name__ == "__main__":
    lap = _BASIS["laplacian"]
    kx = np.array(0.1)
    ky = np.array(0.0)
    sym = kernel_symbol(lap, kx, ky, 1.0)
    print("laplacian symbol @ kx=0.1:", sym.real, "ideal -kx^2:", -0.01)
    assert abs(sym.real - (-0.01)) < 1e-3, "kernel_symbol self-check failed"
    print("kernel_symbol self-check passed")
