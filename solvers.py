"""
Ground-truth reaction-diffusion solvers.

These solvers use periodic-boundary IMEX pseudo-spectral time stepping. They
are the numerical reference for training and diagnostics; do not replace them
with explicit Euler.
"""

import h5py
import numpy as np


def _wavenumbers(N, dx):
    """Return squared 2D FFT wavenumber grid."""
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    return KX * KX + KY * KY


def gray_scott(
    N=128,
    dx=1.0,
    dt=1.0,
    steps=4000,
    save_every=16,
    Du=0.16,
    Dv=0.08,
    F=0.04,
    k=0.06,
    seed=0,
    n_seed_blocks=3,
):
    """
    Gray-Scott reaction-diffusion with IMEX-Euler pseudo-spectral stepping.

        du/dt = Du * lap(u) - u*v^2 + F*(1 - u)
        dv/dt = Dv * lap(v) + u*v^2 - (F + k)*v

    Returns traj [T, 2, N, N], channel order [u, v].
    """
    rng = np.random.default_rng(seed)

    u = np.ones((N, N))
    v = np.zeros((N, N))
    for _ in range(n_seed_blocks):
        cx, cy = rng.integers(0, N, size=2)
        r = N // 10
        sl = (
            slice(max(0, cx - r), min(N, cx + r)),
            slice(max(0, cy - r), min(N, cy + r)),
        )
        u[sl] = 0.50
        v[sl] = 0.25
    u += 0.02 * rng.standard_normal((N, N))
    v += 0.02 * rng.standard_normal((N, N))

    K2 = _wavenumbers(N, dx)
    denom_u = 1.0 + dt * Du * K2
    denom_v = 1.0 + dt * Dv * K2

    u_hat = np.fft.fft2(u)
    v_hat = np.fft.fft2(v)

    frames = [np.stack([u, v])]
    for s in range(1, steps + 1):
        uvv = u * v * v
        Ru = -uvv + F * (1.0 - u)
        Rv = uvv - (F + k) * v
        u_hat = (u_hat + dt * np.fft.fft2(Ru)) / denom_u
        v_hat = (v_hat + dt * np.fft.fft2(Rv)) / denom_v
        u = np.real(np.fft.ifft2(u_hat))
        v = np.real(np.fft.ifft2(v_hat))
        if s % save_every == 0:
            frames.append(np.stack([u, v]))

    return np.asarray(frames)


def allen_cahn(
    N=128,
    dx=1.0,
    dt=0.5,
    steps=2000,
    save_every=16,
    eps=2.0,
    seed=0,
    stabilize=2.0,
):
    """
    Allen-Cahn phase field with IMEX plus additive stabilization.

        dphi/dt = eps^2 * lap(phi) - W'(phi), W'(phi)=phi^3-phi

    Returns traj [T, 1, N, N].
    """
    rng = np.random.default_rng(seed)
    phi = 0.1 * rng.standard_normal((N, N))

    K2 = _wavenumbers(N, dx)
    denom = 1.0 + dt * (eps * eps * K2 + stabilize)

    phi_hat = np.fft.fft2(phi)
    frames = [phi[None, :, :].copy()]
    for s in range(1, steps + 1):
        nonlin = phi - phi**3
        phi_hat = (
            phi_hat + dt * (np.fft.fft2(nonlin) + stabilize * phi_hat)
        ) / denom
        phi = np.real(np.fft.ifft2(phi_hat))
        if s % save_every == 0:
            frames.append(phi[None, :, :].copy())

    return np.asarray(frames)


def make_dataset(out_path, solver=gray_scott, n_traj=64, **solver_kwargs):
    """
    Basic HDF5 writer for solver-native resolution trajectories.

    Higher-resolution solve plus downsample is implemented by data/generate.py
    so this core remains a thin, verifiable ground-truth helper.
    """
    base_seed = solver_kwargs.pop("seed", 0)
    sample = solver(seed=base_seed, **solver_kwargs)
    T, C, N, _ = sample.shape

    with h5py.File(out_path, "w") as f:
        dset = f.create_dataset(
            "trajectories",
            shape=(n_traj, T, C, N, N),
            dtype="float32",
            compression="gzip",
        )
        dset[0] = sample.astype("float32")
        for i in range(1, n_traj):
            dset[i] = solver(seed=base_seed + i, **solver_kwargs).astype("float32")

        f.attrs["solver"] = solver.__name__
        f.attrs["boundary"] = "periodic"
        f.attrs["dx"] = solver_kwargs.get("dx", 1.0)
        f.attrs["dt"] = solver_kwargs.get("dt", 1.0)
        f.attrs["steps"] = solver_kwargs.get("steps", -1)
        f.attrs["save_every"] = solver_kwargs.get("save_every", 1)
        f.attrs["seed_base"] = base_seed
        for key, value in solver_kwargs.items():
            f.attrs[f"param_{key}"] = value

    print(f"[make_dataset] wrote {out_path}: [{n_traj},{T},{C},{N},{N}]")


if __name__ == "__main__":
    traj = gray_scott(N=128, steps=4000, save_every=16)
    print(
        "traj shape:",
        traj.shape,
        "u range:",
        traj[:, 0].min(),
        traj[:, 0].max(),
        "v range:",
        traj[:, 1].min(),
        traj[:, 1].max(),
    )
    assert np.isfinite(traj).all(), "solver diverged"
