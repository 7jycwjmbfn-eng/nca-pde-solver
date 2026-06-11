"""Worms-regime retrial: statistical pattern comparison on a long rollout.

Pointwise L2 in the worms regime must decorrelate over long rollouts (the
regime is initial-condition sensitive), so "L2 = 0.42" alone cannot
distinguish "failed to learn" from "trajectory decorrelated but statistics
correct". This script makes the decisive measurement: it rolls the trained
worms model far past the decorrelation horizon, averages the radial power
spectrum over the last few frames, and compares against the ground truth with
diagnostics_v2.pattern_statistics.

Verdict rule (from UPGRADE_TASKS.md): wavelength_rel_err < 0.1 AND
spectrum_corr > 0.9 on the pattern channels  =>  "trajectory decorrelated,
statistics correct"; otherwise the regime stays classified as a learning
failure.
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.generate import write_dataset  # noqa: E402
from diagnostics import relative_l2  # noqa: E402
from diagnostics_v2 import pattern_statistics, radial_power_spectrum  # noqa: E402
from evaluate import choose_device, load_checkpoint  # noqa: E402
from nca_basis import build_model  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DEFAULT_ROOT = Path("outputs/phase_worms_stats")
WORMS_PARAMS = {"Du": 0.16, "Dv": 0.08, "F": 0.025, "k": 0.055, "n_seed_blocks": 3}


def dataset_config(out_path, n_frames, seed):
    """Same physical setup as the phase 1 worms dataset, just longer."""
    return {
        "solver": "gray_scott",
        "out_path": str(Path(out_path).resolve()),
        "n_traj": 1,
        "seed": seed,
        "solve_N": 128,
        "store_N": 64,
        "solve_dx": 0.5,
        "store_dx": 1.0,
        "solve_dt": 0.5,
        "store_dt": 8.0,
        "steps": n_frames * 16,
        "params": WORMS_PARAMS,
    }


def run(args):
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)

    data_path = out_root / f"gs_worms_long_s{args.seed}.h5"
    if args.force_data or not data_path.exists():
        write_dataset(dataset_config(data_path, args.steps, args.seed))
    with h5py.File(data_path, "r") as f:
        truth = f["trajectories"][0, : args.steps + 1].astype("float32")
        dx = float(f.attrs["dx"])

    ckpt = load_checkpoint(args.checkpoint, device)
    model = build_model(ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    x0 = torch.from_numpy(truth[0:1]).to(device)
    with torch.no_grad():
        pred = model.rollout(x0, args.steps)[:, 0].detach().cpu().numpy()

    tail = args.tail_frames
    pred_tail, truth_tail = pred[-tail:], truth[-tail:]

    per_channel = {}
    for c, name in enumerate(["u", "v"]):
        per_channel[name] = pattern_statistics(
            pred_tail[:, c], truth_tail[:, c], dx=dx
        )

    decisive = all(
        s["wavelength_rel_err"] < args.wavelength_tol
        and s["spectrum_corr"] > args.corr_tol
        for s in per_channel.values()
    )
    verdict = (
        "trajectory decorrelated, statistics correct"
        if decisive
        else "learning failure in this regime"
    )

    result = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "data": str(data_path.resolve()),
        "rollout_steps": args.steps,
        "tail_frames": tail,
        "final_relative_l2": float(relative_l2(pred[-1], truth[-1])),
        "thresholds": {
            "wavelength_rel_err": args.wavelength_tol,
            "spectrum_corr": args.corr_tol,
        },
        "per_channel": per_channel,
        "verdict": verdict,
    }
    results_json = Path(args.results_json)
    results_json.parent.mkdir(parents=True, exist_ok=True)
    results_json.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Spectra overlay figure for the README.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (c, name) in zip(axes, enumerate(["u", "v"])):
        kp, Pp = radial_power_spectrum(pred_tail[:, c], dx=dx)
        kt, Pt = radial_power_spectrum(truth_tail[:, c], dx=dx)
        ax.loglog(kt[1:], Pt[1:], color="black", linewidth=1.8, label="truth")
        ax.loglog(kp[1:], Pp[1:], color="tab:red", linewidth=1.8,
                  linestyle="--", label="NCA")
        s = per_channel[name]
        ax.set_title(
            f"channel {name}: wl_err={s['wavelength_rel_err']:.3f}, "
            f"corr={s['spectrum_corr']:.3f}"
        )
        ax.set_xlabel("radial wavenumber |k|")
        ax.set_ylabel("power")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(
        f"Worms long-rollout pattern statistics "
        f"(final L2={result['final_relative_l2']:.3f}; last {tail} frames)"
    )
    fig.tight_layout()
    fig_path = Path(args.fig)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=170)
    plt.close(fig)

    print(f"[worms] final L2 = {result['final_relative_l2']:.4f}")
    for name, s in per_channel.items():
        print(
            f"[worms] {name}: wavelength_rel_err={s['wavelength_rel_err']:.4f} "
            f"spectrum_corr={s['spectrum_corr']:.4f}"
        )
    print(f"[worms] verdict: {verdict}")
    print(f"[worms] wrote {results_json} and {fig_path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="outputs/phase1_param_scan/checkpoints/gs_worms_learned_rollout.safetensors",
    )
    parser.add_argument("--out-root", default=str(DEFAULT_ROOT))
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--tail-frames", type=int, default=8)
    parser.add_argument("--seed", type=int, default=117,
                        help="phase1 worms dataset seed protocol")
    parser.add_argument("--wavelength-tol", type=float, default=0.1)
    parser.add_argument("--corr-tol", type=float, default=0.9)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--force-data", action="store_true")
    parser.add_argument("--results-json", default="results/phase_worms_stats.json")
    parser.add_argument("--fig", default="docs/assets/worms_pattern_stats.png")
    return parser.parse_args(argv)


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
