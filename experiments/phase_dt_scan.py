"""Temporal-refinement scan: does retraining at smaller dt_frame help?

The Phase 4 spatial protocol locks one NCA step to one stored frame, so it
probes dx only. This scan probes the dt axis the honest way -- by RETRAINING:
for each stored-frame interval dt_frame the model is trained from scratch on
data saved at that cadence (same physical trajectories span, same grid,
identical recipe), then evaluated on a held-out seed over the same fixed
physical horizon. If the NCA behaves like a consistent time discretization,
the error at fixed horizon should shrink as dt_frame -> 0; if the per-frame
map is just easier/harder to fit at different cadences, it won't.

No dx-aware wrapper is involved: each model is evaluated at its own training
cadence, so there is no reinterpretation step and no residual caveat.
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.generate import write_dataset  # noqa: E402
from diagnostics import relative_l2  # noqa: E402
from evaluate import choose_device, load_checkpoint  # noqa: E402
from nca_basis import build_model  # noqa: E402
from train import train  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DEFAULT_ROOT = Path("outputs/phase_dt_scan")
BASE_PARAMS = {"Du": 0.16, "Dv": 0.08, "F": 0.04, "k": 0.06, "n_seed_blocks": 3}
PHYS_SPAN = 1024.0   # physical time covered by each training trajectory
SOLVE_DT = 0.5


def dataset_config(out_path, store_dt, n_traj, seed):
    return {
        "solver": "gray_scott",
        "out_path": str(Path(out_path).resolve()),
        "n_traj": n_traj,
        "seed": seed,
        "solve_N": 128,
        "store_N": 64,
        "solve_dx": 0.5,
        "store_dx": 1.0,
        "solve_dt": SOLVE_DT,
        "store_dt": float(store_dt),
        "steps": int(round(PHYS_SPAN / SOLVE_DT)),
        "params": BASE_PARAMS,
    }


def train_args(data_path, out_path, mode, args, init_checkpoint=None):
    return SimpleNamespace(
        data=str(data_path),
        out=str(out_path),
        mode=mode,
        perception="learned",
        n_learned_kernels=4,
        hidden=128,
        dt_nca=1.0,
        learn_dt=False,
        stochastic=False,
        fire_rate=0.5,
        train_steps=2500 if mode == "one_step" else 1500,
        batch_size=32 if mode == "one_step" else 12,
        lr=1e-3 if mode == "one_step" else 1e-4,
        device=args.device,
        seed=17,
        log_every=500,
        spectral_loss_weight=0.0,
        init_checkpoint=str(init_checkpoint) if init_checkpoint else None,
        k_min=4,
        k_max=12,
        pool_size=512,
        clip_grad_norm=1.0,
    )


def run(args):
    out_root = Path(args.out_root)
    (out_root / "data").mkdir(parents=True, exist_ok=True)
    (out_root / "checkpoints").mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)

    dts = [float(x) for x in args.dt_values.split(",")]
    rows = []
    for dt in dts:
        tag = f"dt{dt:g}"
        train_data = out_root / "data" / f"gs_base_{tag}_train.h5"
        eval_data = out_root / "data" / f"gs_base_{tag}_eval.h5"
        if args.force_data or not train_data.exists():
            write_dataset(dataset_config(train_data, dt, args.n_traj,
                                         seed=7000 + int(dt)))
        if args.force_data or not eval_data.exists():
            write_dataset(dataset_config(eval_data, dt, 1, seed=9999))

        one_ckpt = out_root / "checkpoints" / f"nca_{tag}_one.safetensors"
        roll_ckpt = out_root / "checkpoints" / f"nca_{tag}_rollout.safetensors"
        if args.force_train or not roll_ckpt.exists():
            train(train_args(train_data, one_ckpt, "one_step", args))
            train(train_args(train_data, roll_ckpt, "rollout", args,
                             init_checkpoint=one_ckpt))

        ckpt = load_checkpoint(roll_ckpt, device)
        model = build_model(ckpt["model_config"]).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        with h5py.File(eval_data, "r") as f:
            truth = f["trajectories"][0].astype("float32")
        n_steps = int(round(args.horizon / dt))
        truth = truth[: n_steps + 1]
        x0 = torch.from_numpy(truth[0:1]).to(device)
        with torch.no_grad():
            pred = model.rollout(x0, n_steps)[:, 0].detach().cpu().numpy()
        per_frame = [relative_l2(p, t) for p, t in zip(pred, truth)]
        rows.append({
            "dt_frame": dt,
            "n_steps": n_steps,
            "horizon": args.horizon,
            "final_l2": float(per_frame[-1]),
            "mean_l2": float(np.mean(per_frame)),
        })
        print(f"[dt_scan] dt={dt:g} steps={n_steps} "
              f"final={rows[-1]['final_l2']:.4g} mean={rows[-1]['mean_l2']:.4g}",
              flush=True)

    dtv = np.array([r["dt_frame"] for r in rows])
    fin = np.array([r["final_l2"] for r in rows])
    mask = np.isfinite(fin) & (fin > 0)
    slope = float(np.polyfit(np.log(dtv[mask]), np.log(fin[mask]), 1)[0]) \
        if mask.sum() >= 2 else float("nan")

    result = {
        "protocol": {
            "description": (
                "one model retrained per stored-frame interval dt_frame "
                "(identical recipe, same physical span, dx=1 fixed), evaluated "
                "on a held-out seed over a fixed physical horizon"
            ),
            "horizon": args.horizon,
            "recipe": "one_step 2500 + rollout 1500, seed 17, learned perception",
        },
        "rows": rows,
        "final_l2_slope_vs_dt": slope,
    }
    results_json = Path(args.results_json)
    results_json.parent.mkdir(parents=True, exist_ok=True)
    results_json.write_text(json.dumps(result, indent=2, ensure_ascii=False),
                            encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    ax.loglog(dtv, fin, "o-", label=f"final L2 (slope={slope:.2f})")
    ax.loglog(dtv, [r["mean_l2"] for r in rows], "s--", alpha=0.7,
              label="mean L2")
    ax.invert_xaxis()
    ax.set_xlabel("dt_frame (temporal refinement ->)")
    ax.set_ylabel(f"relative L2 at physical horizon T={args.horizon:g}")
    ax.set_title("Temporal refinement under retraining")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig_path = Path(args.fig)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=170)
    plt.close(fig)
    print(f"[dt_scan] slope={slope:.3f}; wrote {results_json} and {fig_path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default=str(DEFAULT_ROOT))
    parser.add_argument("--dt-values", default="4,8,16")
    parser.add_argument("--horizon", type=float, default=512.0)
    parser.add_argument("--n-traj", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--force-data", action="store_true")
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--results-json", default="results/phase_dt_scan.json")
    parser.add_argument("--fig", default="docs/assets/dt_scan.png")
    return parser.parse_args(argv)


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
