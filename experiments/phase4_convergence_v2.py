"""Phase 4 v2: grid convergence scan using the corrected DxAwareNCAv2 protocol.

Differences from experiments/phase4_convergence.py (v1, superseded):

- Uses diagnostics_v2.DxAwareNCAv2 (per-component scaling) instead of the v1
  whole-kernel dominant-order scaling that manufactured a spurious negative
  slope on mixed kernels.
- Runs BOTH residual policies ("freeze" and "drop"). If their conclusions
  differ the dx-aware reading is residual-limited; wrap.kernel_report (saved
  to the results JSON) shows which kernels are responsible.
- Optionally averages over several solver seeds per resolution. The solver
  seeds initial blocks in grid indices, so different resolutions are different
  realizations of the regime; seed averaging reduces that realization noise.
- Supports a 4th resolution (N=256) for a more credible log-log fit.

Truth data follows the same generation protocol as v1 (fine solve at
solve_N = 2*store_N with solve_dt = solve_dx, downsampled, store_dt = 8.0),
so the seed-7 naive numbers are directly comparable to the v1 run.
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
from diagnostics_v2 import DxAwareNCAv2  # noqa: E402
from evaluate import load_checkpoint  # noqa: E402
from nca_basis import build_model  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DEFAULT_ROOT = Path("outputs/phase4_v2_convergence")
CURVES = ("naive", "v2_freeze", "v2_drop")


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
    """Same physical setup as the v1 run: L=64, fine solve at 2x, dt_frame=8."""
    physical_L = 64.0
    solve_N = store_N * 2
    solve_dx = physical_L / solve_N
    store_dx = physical_L / store_N
    solve_dt = solve_dx
    store_dt = 8.0
    save_every = int(round(store_dt / solve_dt))
    return {
        "solver": "gray_scott",
        "out_path": str(Path(out_path).resolve()),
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
    return model.rollout(x0, n_steps)[:, 0].detach().cpu().numpy()


@torch.no_grad()
def rollout_v2(wrapper, x0, dx_test, n_steps):
    return wrapper.rollout(x0, n_steps, dx_test)[:, 0].detach().cpu().numpy()


def final_and_mean_l2(pred, truth):
    per_frame = [relative_l2(p, t) for p, t in zip(pred, truth)]
    return float(per_frame[-1]), float(np.mean(per_frame))


def loglog_slope(dx_values, errors):
    dx_values = np.asarray(dx_values, dtype=float)
    errors = np.asarray(errors, dtype=float)
    mask = np.isfinite(errors) & (errors > 0)
    if mask.sum() < 2:
        return float("nan")
    return float(np.polyfit(np.log(dx_values[mask]), np.log(errors[mask]), deg=1)[0])


def evaluate_checkpoint(label, ckpt_path, args, device, data_root):
    ckpt = load_checkpoint(ckpt_path, device)
    model = build_model(ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    dx_train = float(ckpt.get("data_attrs", {}).get("dx", args.dx_train))
    wrap_freeze = DxAwareNCAv2(model, dx_train=dx_train, residual_policy="freeze")
    wrap_drop = DxAwareNCAv2(model, dx_train=dx_train, residual_policy="drop")

    resolutions = [int(x) for x in args.resolutions.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]

    rows = []
    for store_N in resolutions:
        for seed in seeds:
            data_path = data_root / f"gray_scott_N{store_N}_s{seed}.h5"
            if args.force_data or not data_path.exists():
                write_dataset(make_grid_config(data_path, store_N, args.steps, seed))
            data, attrs = load_dataset(data_path)
            truth = data[0, : args.steps + 1]
            dx_test = float(attrs["dx"])
            x0 = torch.from_numpy(truth[0:1]).to(device)

            preds = {
                "naive": rollout_naive(model, x0, args.steps),
                "v2_freeze": rollout_v2(wrap_freeze, x0, dx_test, args.steps),
                "v2_drop": rollout_v2(wrap_drop, x0, dx_test, args.steps),
            }
            row = {"store_N": store_N, "dx": dx_test, "seed": seed}
            for name, pred in preds.items():
                fin, mean = final_and_mean_l2(pred, truth)
                row[f"{name}_final_l2"] = fin
                row[f"{name}_mean_l2"] = mean
            rows.append(row)
            print(
                "[phase4v2:{}] N={} seed={} naive={:.4g} freeze={:.4g} drop={:.4g}".format(
                    label, store_N, seed,
                    row["naive_final_l2"],
                    row["v2_freeze_final_l2"],
                    row["v2_drop_final_l2"],
                ),
                flush=True,
            )

    aggregate = []
    for store_N in resolutions:
        sub = [r for r in rows if r["store_N"] == store_N]
        agg = {"store_N": store_N, "dx": sub[0]["dx"], "n_seeds": len(sub)}
        for name in CURVES:
            for kind in ("final", "mean"):
                vals = np.array([r[f"{name}_{kind}_l2"] for r in sub], dtype=float)
                finite = vals[np.isfinite(vals)]
                agg[f"{name}_{kind}_l2"] = (
                    float(finite.mean()) if finite.size else float("nan")
                )
                agg[f"{name}_{kind}_l2_min"] = (
                    float(finite.min()) if finite.size else float("nan")
                )
                agg[f"{name}_{kind}_l2_max"] = (
                    float(finite.max()) if finite.size else float("nan")
                )
                agg[f"{name}_{kind}_n_diverged"] = int(np.sum(~np.isfinite(vals)))
        aggregate.append(agg)

    dx_values = [a["dx"] for a in aggregate]
    slopes = {}
    for name in CURVES:
        for kind in ("final", "mean"):
            slopes[f"{name}_{kind}"] = loglog_slope(
                dx_values, [a[f"{name}_{kind}_l2"] for a in aggregate]
            )

    return {
        "checkpoint": str(Path(ckpt_path).resolve()),
        "dx_train": dx_train,
        "max_rel_residual": wrap_freeze.max_rel_residual(),
        "kernel_report": wrap_freeze.kernel_report,
        "rows": rows,
        "aggregate": aggregate,
        "slopes": slopes,
    }


def save_plot(models, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(6.0 * n, 4.4), squeeze=False)
    styles = {
        "naive": dict(color="tab:blue", marker="o"),
        "v2_freeze": dict(color="tab:orange", marker="s"),
        "v2_drop": dict(color="tab:green", marker="^"),
    }
    for ax, (label, res) in zip(axes[0], models.items()):
        dx = np.array([a["dx"] for a in res["aggregate"]])
        for name in CURVES:
            err = np.array([a[f"{name}_final_l2"] for a in res["aggregate"]])
            lo = np.array([a[f"{name}_final_l2_min"] for a in res["aggregate"]])
            hi = np.array([a[f"{name}_final_l2_max"] for a in res["aggregate"]])
            slope = res["slopes"][f"{name}_final"]
            m = np.isfinite(err) & (err > 0)
            ax.loglog(
                dx[m], err[m],
                label=f"{name} slope={slope:.2f}",
                **styles[name],
            )
            band = m & np.isfinite(lo) & np.isfinite(hi)
            if band.sum() and not np.allclose(lo[band], hi[band]):
                ax.fill_between(dx[band], lo[band], hi[band],
                                color=styles[name]["color"], alpha=0.15)
            diverged = ~m
            if diverged.any():
                ax.plot(dx[diverged], np.full(diverged.sum(), ax.get_ylim()[1]),
                        "x", color=styles[name]["color"])
        ax.invert_xaxis()
        ax.set_xlabel("dx (refinement ->)")
        ax.set_ylabel("final relative L2 (seed mean)")
        ax.set_title(
            f"{label}  (max kernel rel_residual={res['max_rel_residual']:.2f})"
        )
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Phase 4 v2: per-component dx-aware convergence (DxAwareNCAv2)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def parse_checkpoints(spec):
    out = {}
    for item in spec.split(","):
        label, _, path = item.partition("=")
        if not path:
            raise ValueError(f"expected label=path, got: {item}")
        out[label.strip()] = path.strip()
    return out


def run(args):
    out_root = Path(args.out_root)
    data_root = out_root / "data"
    eval_root = out_root / "eval"
    data_root.mkdir(parents=True, exist_ok=True)
    eval_root.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)

    models = {}
    for label, ckpt_path in parse_checkpoints(args.checkpoints).items():
        models[label] = evaluate_checkpoint(label, ckpt_path, args, device, data_root)

    result = {
        "protocol": {
            "description": (
                "DxAwareNCAv2 per-component scaling; residual policies freeze and "
                "drop; truth regenerated per resolution with fine solve at 2x grid "
                "and dt_frame=8.0 (same generation protocol as v1); seeds averaged "
                "because solver ICs are grid-index seeded (each resolution is a "
                "different realization of the regime)."
            ),
            "resolutions": [int(x) for x in args.resolutions.split(",")],
            "seeds": [int(x) for x in args.seeds.split(",")],
            "steps": args.steps,
            "supersedes": "results/phase4_learned_convergence.json (v1 dominant-order protocol)",
        },
        "models": models,
    }

    results_json = Path(args.results_json) if args.results_json else eval_root / "convergence.json"
    results_json.parent.mkdir(parents=True, exist_ok=True)
    results_json.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    fig_path = Path(args.fig) if args.fig else eval_root / "convergence.png"
    save_plot(models, fig_path)
    print(f"[phase4v2] wrote {results_json}")
    print(f"[phase4v2] wrote {fig_path}")
    for label, res in models.items():
        print(f"[phase4v2] {label}: slopes={json.dumps(res['slopes'])}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoints",
        required=True,
        help="comma-separated label=path pairs, e.g. learned=...safetensors,fixed=...",
    )
    parser.add_argument("--out-root", default=str(DEFAULT_ROOT))
    parser.add_argument("--resolutions", default="32,64,128,256")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--seeds", default="7", help="comma-separated solver seeds")
    parser.add_argument("--dx-train", type=float, default=1.0,
                        help="fallback when checkpoint metadata lacks dx")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--force-data", action="store_true")
    parser.add_argument("--results-json", default="results/phase4_v2_convergence.json")
    parser.add_argument("--fig", default="docs/assets/phase4_v2_convergence.png")
    return parser.parse_args(argv)


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
