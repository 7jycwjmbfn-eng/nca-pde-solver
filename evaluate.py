"""Evaluate trained NCA checkpoints with numerical diagnostics."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from diagnostics import (
    gray_scott_steady_states,
    identify_operators,
    laplacian_fidelity,
    relative_l2,
    von_neumann_growth,
)
from diagnostics_v2 import dispersion_comparison, spectral_error_v2
from nca_basis import build_model
from viz import (
    save_dispersion_overlay,
    save_laplacian_fidelity_plot,
    save_operator_kernels,
    save_pred_truth_gif,
    save_rollout_error_plot,
    save_spectral_error_plot,
    save_von_neumann_plot,
)


DEFAULT_OUTPUT_ROOT = Path("outputs")


def jsonable(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def load_h5(path):
    with h5py.File(path, "r") as f:
        data = f["trajectories"][:].astype("float32")
        attrs = {k: jsonable(v) for k, v in f.attrs.items()}
    return data, attrs


def torch_load(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_checkpoint(path, device):
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(path, device=str(device))
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        return dict(state_dict=state_dict, **meta)
    return torch_load(path, device)


def choose_device(name):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def frame_dt(attrs):
    """
    Physical time between stored frames (what one NCA step spans).

    data/generate.py writes attrs["dt"] = store_dt (already solve_dt *
    save_every); solvers.make_dataset writes the fine solver dt instead, so
    fall back to dt * save_every only in that case. Getting this wrong shifts
    the whole dispersion overlay.
    """
    if "store_dt" in attrs:
        return float(attrs["store_dt"])
    return float(attrs.get("dt", 1.0)) * int(attrs.get("save_every", 1))


def dedupe_states(states, decimals=6):
    """Drop duplicate steady states (fsolve can return the same root twice)."""
    seen = set()
    out = []
    for s in states:
        key = (round(float(s[0]), decimals), round(float(s[1]), decimals))
        if key not in seen:
            seen.add(key)
            out.append((float(s[0]), float(s[1])))
    return out


def best_laplacian_kernel(model, operator_info):
    kernels = model.get_kernels().numpy()
    best = max(
        operator_info,
        key=lambda it: abs(float(it["coeffs"].get("laplacian", 0.0))),
    )
    c, j = best["channel"], best["kernel_idx"]
    return best, kernels[c, j]


def evaluate(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)

    ckpt = load_checkpoint(args.checkpoint, device)
    model_config = ckpt["model_config"]
    model = build_model(model_config).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    data, data_attrs = load_h5(args.data)
    traj_idx = int(args.traj)
    start = int(args.start)
    max_steps = data.shape[1] - start - 1
    n_steps = min(int(args.steps), max_steps)
    if n_steps < 1:
        raise ValueError("not enough frames for evaluation rollout")

    truth = data[traj_idx, start : start + n_steps + 1]
    x0 = torch.from_numpy(truth[0:1]).to(device)
    with torch.no_grad():
        pred = model.rollout(x0, n_steps)[:, 0].detach().cpu().numpy()

    frame_errors = [relative_l2(pred[i], truth[i]) for i in range(n_steps + 1)]
    dx = float(data_attrs.get("dx", 1.0))
    spec = spectral_error_v2(pred, truth, dx=dx)
    op_info = identify_operators(model)
    best_lap, lap_kernel = best_laplacian_kernel(model, op_info)
    kx, lap_sym, lap_ideal = laplacian_fidelity(lap_kernel, dx=dx)

    save_rollout_error_plot(frame_errors, out_dir / "rollout_relative_l2.png")
    save_spectral_error_plot(
        spec["k_radial"], spec["rel_err"], out_dir / "spectral_error.png"
    )
    save_operator_kernels(model, out_dir / "operator_kernels.png")
    save_laplacian_fidelity_plot(
        kx, lap_sym, lap_ideal, out_dir / "laplacian_fidelity.png"
    )

    gif_status = "skipped"
    try:
        save_pred_truth_gif(pred, truth, out_dir / "pred_truth_error.gif", fps=args.fps)
        gif_status = "written"
    except Exception as exc:  # visualization should not hide numerical results
        gif_status = f"failed: {exc}"

    von_neumann_status = "skipped"
    if data_attrs.get("solver") == "gray_scott" and model.C == 2:
        try:
            F = float(data_attrs.get("param_F", 0.04))
            k = float(data_attrs.get("param_k", 0.06))
            Du = float(data_attrs.get("param_Du", 0.16))
            Dv = float(data_attrs.get("param_Dv", 0.08))
            states = dedupe_states(gray_scott_steady_states(F, k))
            KX, KY, rho = von_neumann_growth(
                model, states[0], dx=dx, n_k=args.von_neumann_nk
            )
            save_von_neumann_plot(KX, KY, rho, out_dir / "von_neumann_rho.png")

            # Pattern-forming systems are SUPPOSED to be unstable at pattern
            # wavenumbers, so rho_max alone is not a quality score (kept as a
            # secondary field). The meaningful check is the NCA growth factor
            # against the true dispersion at the non-trivial steady state.
            dt_f = frame_dt(data_attrs)
            nontrivial = []
            disp = None
            # dispersion_comparison builds its Jacobian probe on CPU; the
            # computation is tiny, so run it with the model on CPU and move
            # back afterwards.
            model.cpu()
            for st in states[1:]:
                disp = dispersion_comparison(
                    model, F, k, Du, Dv, st, dx=dx, dt_frame=dt_f
                )
                nontrivial.append(
                    {
                        "steady_state": list(st),
                        "band_error": disp["band_error"],
                        "rho_nca_max": float(np.max(disp["rho_nca"])),
                        "g_true_max": float(np.max(disp["g_true"])),
                    }
                )
            model.to(device)
            if disp is not None:
                save_dispersion_overlay(
                    disp["k_radial"],
                    disp["rho_nca"],
                    disp["g_true"],
                    disp["band_error"],
                    out_dir / "dispersion_overlay.png",
                )
            von_neumann_status = {
                "steady_states": [list(s) for s in states],
                "rho_max": float(np.max(rho)),
                "dt_frame": dt_f,
                "nontrivial_dispersion": nontrivial,
            }
        except Exception as exc:
            von_neumann_status = f"failed: {exc}"

    results = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "data": str(Path(args.data).resolve()),
        "data_attrs": data_attrs,
        "model_config": model_config,
        "traj": traj_idx,
        "start": start,
        "n_steps": n_steps,
        "relative_l2_final": float(frame_errors[-1]),
        "relative_l2_per_frame": [float(x) for x in frame_errors],
        "spectral_error_v2": {
            "weighted_mean": spec["weighted_mean"],
            "median": spec["median"],
            "masked_mean": spec["masked_mean"],
            "n_masked_bands": spec["n_masked_bands"],
        },
        "operator_info": op_info,
        "best_laplacian_like_kernel": best_lap,
        "gif": gif_status,
        "von_neumann": von_neumann_status,
    }
    result_path = out_dir / "results.json"
    result_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[evaluate] wrote {result_path}")
    return result_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUTPUT_ROOT / "eval" / "phase0"),
        help="Evaluation output directory. Prefer a non-C drive.",
    )
    parser.add_argument("--traj", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--von-neumann-nk", type=int, default=64)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    evaluate(args)


if __name__ == "__main__":
    main()
