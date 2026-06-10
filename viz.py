"""Visualization helpers for NCA numerical diagnostics."""

from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def ensure_parent(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_rollout_error_plot(errors, out_path):
    out_path = ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(np.arange(len(errors)), errors, marker="o", linewidth=1.5)
    ax.set_xlabel("rollout frame")
    ax.set_ylabel("relative L2")
    ax.set_title("Rollout error growth")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_spectral_error_plot(k_radial, rel_err, out_path):
    out_path = ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(k_radial, rel_err, linewidth=1.5)
    ax.set_xlabel("radial wavenumber |k|")
    ax.set_ylabel("relative power error")
    ax.set_title("Radial spectral error")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_laplacian_fidelity_plot(kx, sym_real, ideal, out_path):
    out_path = ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(kx, sym_real, label="kernel symbol real", linewidth=1.5)
    ax.plot(kx, ideal, label="ideal -kx^2", linestyle="--", linewidth=1.5)
    ax.set_xlabel("kx")
    ax.set_ylabel("symbol")
    ax.set_title("Laplacian modified-wavenumber check")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_operator_kernels(model, out_path, title="Perception kernels"):
    out_path = ensure_parent(out_path)
    kernels = model.get_kernels().numpy()
    C, K = kernels.shape[:2]
    vmax = max(float(np.abs(kernels).max()), 1e-6)

    fig, axes = plt.subplots(C, K, figsize=(2.1 * K, 2.1 * C), squeeze=False)
    for c in range(C):
        for j in range(K):
            ax = axes[c, j]
            im = ax.imshow(kernels[c, j], cmap="coolwarm", vmin=-vmax, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"ch{c} k{j}", fontsize=9)
            for row in range(3):
                for col in range(3):
                    ax.text(
                        col,
                        row,
                        f"{kernels[c, j, row, col]:.2g}",
                        ha="center",
                        va="center",
                        fontsize=7,
                    )
    fig.suptitle(title)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_von_neumann_plot(KX, KY, rho, out_path):
    out_path = ensure_parent(out_path)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    im = axes[0].imshow(
        rho.T,
        origin="lower",
        extent=[KX.min(), KX.max(), KY.min(), KY.max()],
        aspect="auto",
        cmap="magma",
    )
    axes[0].set_xlabel("kx")
    axes[0].set_ylabel("ky")
    axes[0].set_title("spectral radius rho(k)")
    fig.colorbar(im, ax=axes[0])

    mid = rho.shape[1] // 2
    axes[1].plot(KX[:, mid], rho[:, mid], linewidth=1.5)
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1)
    axes[1].set_xlabel("kx at ky=0")
    axes[1].set_ylabel("rho")
    axes[1].set_title("axis slice")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_dispersion_overlay(k_radial, rho_nca, g_true, band_error, out_path):
    """
    Overlay the NCA per-step growth factor rho(k) with the true PDE dispersion
    growth factor exp(lambda(k)*dt_frame) at the same steady state. Fidelity
    means the curves match INCLUDING where both exceed 1 (the pattern band).
    """
    out_path = ensure_parent(out_path)
    k_radial = np.asarray(k_radial)
    rho_nca = np.asarray(rho_nca)
    g_true = np.asarray(g_true)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(k_radial, g_true, label="truth exp(lambda(k) dt_frame)",
            color="black", linewidth=1.8)
    ax.plot(k_radial, rho_nca, label="NCA rho(k)",
            color="tab:red", linewidth=1.8, linestyle="--")
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1)
    band = (rho_nca > 1.0) | (g_true > 1.0)
    if band.any():
        ax.fill_between(k_radial, ax.get_ylim()[0], ax.get_ylim()[1],
                        where=band, color="tab:orange", alpha=0.12,
                        label="unstable band (growth > 1)")
    ax.set_xlabel("radial wavenumber |k|")
    ax.set_ylabel("growth factor per stored frame")
    ax.set_title(f"Dispersion overlay (band_error={band_error:.4f})")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def save_convergence_plot(dx_values, errors, out_path):
    out_path = ensure_parent(out_path)
    dx_values = np.asarray(dx_values, dtype=float)
    errors = np.asarray(errors, dtype=float)
    slope = np.polyfit(np.log(dx_values), np.log(errors), deg=1)[0]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(dx_values, errors, marker="o", linewidth=1.5)
    ax.set_xlabel("dx")
    ax.set_ylabel("relative L2")
    ax.set_title(f"Grid convergence slope={slope:.2f}")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return float(slope)


def _field_to_rgb(field, vmin, vmax, cmap_name):
    cmap = plt.get_cmap(cmap_name)
    scaled = (field - vmin) / (vmax - vmin + 1e-12)
    rgba = cmap(np.clip(scaled, 0.0, 1.0))
    return (rgba[..., :3] * 255).astype(np.uint8)


def _write_gif(frames, out_path, fps):
    out_path = ensure_parent(out_path)
    try:
        import imageio.v2 as imageio

        imageio.mimsave(out_path, frames, fps=fps)
        return
    except ImportError:
        pass

    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("GIF output requires imageio or pillow") from exc

    images = [Image.fromarray(frame) for frame in frames]
    duration_ms = int(1000 / fps)
    images[0].save(
        out_path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
    )


def save_pred_truth_gif(pred, truth, out_path, channel=0, fps=8):
    """
    Save an animation with truth, prediction, and absolute error side by side.

    pred/truth shape: [T, C, H, W] or [T, H, W].
    """
    pred = np.asarray(pred)
    truth = np.asarray(truth)
    if pred.ndim == 4:
        pred = pred[:, channel]
        truth = truth[:, channel]

    vmin = float(min(pred.min(), truth.min()))
    vmax = float(max(pred.max(), truth.max()))
    emax = float(np.abs(pred - truth).max() + 1e-12)
    frames = []
    for p, t in zip(pred, truth):
        left = _field_to_rgb(t, vmin, vmax, "viridis")
        middle = _field_to_rgb(p, vmin, vmax, "viridis")
        right = _field_to_rgb(np.abs(p - t), 0.0, emax, "magma")
        frames.append(np.concatenate([left, middle, right], axis=1))
    _write_gif(frames, out_path, fps)
