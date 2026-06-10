"""Phase 4: dx-aware grid convergence scan for a trained NCA."""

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
from diagnostics import DxAwareNCA, relative_l2  # noqa: E402
from evaluate import load_checkpoint  # noqa: E402
from nca_model import NCA  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DEFAULT_ROOT = Path("outputs/phase4_convergence")


def choose_device(name):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_dataset(path):
    with h5py.File(path, "r") as f:
        data = f["trajectories"][:].astype("float32")
        attrs = {k: (v.item() if hasattr(v, "item") else v) for k, v in f.attrs.items()}
    return data, attrs


def make_grid_config(out_path, store_N, n_steps, seed):
    physical_L = 64.0
    solve_N = store_N * 2
    solve_dx = physical_L / solve_N
    store_dx = physical_L / store_N
    solve_dt = solve_dx
    store_dt = 8.0
    save_every = int(round(store_dt / solve_dt))
    return {
        "solver": "gray_scott",
        "out_path": str(out_path),
        "n_traj": 1,
        "seed": seed,
        "solve_N": solve_N,
        "store_N": store_N,
        "solve_dx": solve_dx,
        "store_dx": store_dx,
        "solve_dt": solve_dt,
        "store_dt": store_dt,
        "steps": n_steps * save_every,
        "params": {
            "Du": 0.16,
            "Dv": 0.08,
            "F": 0.04,
            "k": 0.06,
            "n_seed_blocks": 3,
        },
    }


@torch.no_grad()
def rollout_naive(model, x0, n_steps):
    x = x0
    frames = [x0]
    for _ in range(n_steps):
        x = model(x)
        frames.append(x)
    return torch.stack(frames)[:, 0].detach().cpu().numpy()


@torch.no_grad()
def rollout_dxaware(wrapper, x0, dx_test, n_steps):
    x = x0
    frames = [x0]
    for _ in range(n_steps):
        x = wrapper.scaled_forward(x, dx_test)
        frames.append(x)
    return torch.stack(frames)[:, 0].detach().cpu().numpy()


def loglog_slope(dx_values, errors):
    dx_values = np.asarray(dx_values, dtype=float)
    errors = np.asarray(errors, dtype=float)
    mask = np.isfinite(errors) & (errors > 0)
    if mask.sum() < 2:
        return float("nan")
    return float(np.polyfit(np.log(dx_values[mask]), np.log(errors[mask]), deg=1)[0])


def save_plot(rows, out_path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dx = np.array([r["dx"] for r in rows])
    naive = np.array([r["naive_final_l2"] for r in rows])
    dxaware = np.array([r["dxaware_final_l2"] for r in rows])
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.loglog(dx, naive, "o-", label=f"naive slope={loglog_slope(dx, naive):.2f}")
    ax.loglog(
        dx,
        dxaware,
        "o-",
        label=f"dx-aware slope={loglog_slope(dx, dxaware):.2f}",
    )
    ax.invert_xaxis()
    ax.set_xlabel("dx")
    ax.set_ylabel("final relative L2")
    ax.set_title("Grid convergence protocol")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def run(args):
    out_root = Path(args.out_root)
    data_root = out_root / "data"
    eval_root = out_root / "eval"
    data_root.mkdir(parents=True, exist_ok=True)
    eval_root.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)

    ckpt = load_checkpoint(args.checkpoint, device)
    model = NCA(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    dx_train = float(args.dx_train)
    wrapper = DxAwareNCA(model, dx_train=dx_train)

    rows = []
    for store_N in [int(x) for x in args.resolutions.split(",")]:
        data_path = data_root / f"gray_scott_N{store_N}.h5"
        if args.force_data or not data_path.exists():
            cfg = make_grid_config(data_path, store_N, args.steps, args.seed)
            write_dataset(cfg)
        data, attrs = load_dataset(data_path)
        truth = data[0, : args.steps + 1]
        x0 = torch.from_numpy(truth[0:1]).to(device)
        pred_naive = rollout_naive(model, x0, args.steps)
        pred_dxaware = rollout_dxaware(wrapper, x0, float(attrs["dx"]), args.steps)
        rows.append(
            {
                "store_N": store_N,
                "dx": float(attrs["dx"]),
                "data": str(data_path),
                "naive_final_l2": float(relative_l2(pred_naive[-1], truth[-1])),
                "dxaware_final_l2": float(relative_l2(pred_dxaware[-1], truth[-1])),
                "naive_mean_l2": float(
                    np.mean([relative_l2(p, t) for p, t in zip(pred_naive, truth)])
                ),
                "dxaware_mean_l2": float(
                    np.mean([relative_l2(p, t) for p, t in zip(pred_dxaware, truth)])
                ),
            }
        )
        print(
            "[phase4] N={} dx={} naive={:.6g} dxaware={:.6g}".format(
                store_N,
                rows[-1]["dx"],
                rows[-1]["naive_final_l2"],
                rows[-1]["dxaware_final_l2"],
            ),
            flush=True,
        )

    dx_values = np.array([r["dx"] for r in rows])
    naive_errors = np.array([r["naive_final_l2"] for r in rows])
    dxaware_errors = np.array([r["dxaware_final_l2"] for r in rows])
    result = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "dx_train": dx_train,
        "steps": args.steps,
        "rows": rows,
        "naive_slope": loglog_slope(dx_values, naive_errors),
        "dxaware_slope": loglog_slope(dx_values, dxaware_errors),
    }
    (eval_root / "convergence.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save_plot(rows, eval_root / "convergence.png")
    print(f"[phase4] wrote {eval_root / 'convergence.json'}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-root", default=str(DEFAULT_ROOT))
    parser.add_argument("--resolutions", default="32,64,128")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dx-train", type=float, default=1.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--force-data", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
