"""Phase 1: Gray-Scott multi-parameter fixed-vs-learned comparison."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.generate import write_dataset  # noqa: E402
from evaluate import evaluate  # noqa: E402
from train import train  # noqa: E402


DEFAULT_ROOT = Path("outputs/phase1_param_scan")


PARAM_SETS = [
    {
        "name": "gs_spots",
        "params": {"Du": 0.16, "Dv": 0.08, "F": 0.035, "k": 0.065, "n_seed_blocks": 3},
    },
    {
        "name": "gs_worms",
        "params": {"Du": 0.16, "Dv": 0.08, "F": 0.025, "k": 0.055, "n_seed_blocks": 3},
    },
]


def dataset_config(out_path, params, n_traj, seed, steps):
    return {
        "solver": "gray_scott",
        "out_path": str(out_path),
        "n_traj": n_traj,
        "seed": seed,
        "solve_N": 128,
        "store_N": 64,
        "solve_dx": 0.5,
        "store_dx": 1.0,
        "solve_dt": 0.5,
        "store_dt": 8.0,
        "steps": steps,
        "params": params,
    }


def train_args(data_path, out_path, perception, mode, args, init_checkpoint=None):
    return SimpleNamespace(
        data=str(data_path),
        out=str(out_path),
        mode=mode,
        perception=perception,
        n_learned_kernels=4,
        hidden=args.hidden,
        dt_nca=1.0,
        learn_dt=False,
        stochastic=False,
        fire_rate=0.5,
        train_steps=args.one_step_steps if mode == "one_step" else args.rollout_steps,
        batch_size=args.batch_size if mode == "one_step" else args.rollout_batch_size,
        lr=args.lr if mode == "one_step" else args.rollout_lr,
        device=args.device,
        seed=args.seed,
        log_every=args.log_every,
        spectral_loss_weight=0.0,
        init_checkpoint=str(init_checkpoint) if init_checkpoint else None,
        k_min=args.k_min,
        k_max=args.k_max,
        pool_size=args.pool_size,
        clip_grad_norm=args.clip_grad_norm,
    )


def collect_result(label, result_path):
    data = json.loads(Path(result_path).read_text(encoding="utf-8"))
    rho = data["von_neumann"]
    rho_max = rho.get("rho_max") if isinstance(rho, dict) else rho
    spec = data.get("spectral_error_v2", {})
    band_error = None
    if isinstance(rho, dict):
        disp = rho.get("nontrivial_dispersion") or []
        if disp:
            band_error = disp[-1]["band_error"]
    return {
        "label": label,
        "result_path": str(Path(result_path)),
        "relative_l2_final": data["relative_l2_final"],
        "spectral_weighted_mean": spec.get("weighted_mean"),
        "spectral_median": spec.get("median"),
        "spectral_masked_mean": spec.get("masked_mean"),
        "band_error": band_error,
        "rho_max": rho_max,
    }


def run(args):
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []

    for idx, spec in enumerate(PARAM_SETS):
        name = spec["name"]
        data_path = out_root / "data" / f"{name}.h5"
        if args.force_data or not data_path.exists():
            cfg = dataset_config(
                data_path,
                spec["params"],
                args.n_traj,
                args.seed + 100 * idx,
                args.data_steps,
            )
            write_dataset(cfg)
        else:
            print(f"[phase1] using existing dataset {data_path}")

        for perception in ("fixed", "learned"):
            prefix = f"{name}_{perception}"
            one_ckpt = out_root / "checkpoints" / f"{prefix}_one.safetensors"
            rollout_ckpt = out_root / "checkpoints" / f"{prefix}_rollout.safetensors"
            train(train_args(data_path, one_ckpt, perception, "one_step", args))
            train(
                train_args(
                    data_path,
                    rollout_ckpt,
                    perception,
                    "rollout",
                    args,
                    init_checkpoint=one_ckpt,
                )
            )
            eval_dir = out_root / "eval" / prefix
            evaluate(
                SimpleNamespace(
                    checkpoint=str(rollout_ckpt),
                    data=str(data_path),
                    out_dir=str(eval_dir),
                    traj=0,
                    start=0,
                    steps=args.eval_steps,
                    device=args.device,
                    fps=8,
                    von_neumann_nk=args.von_neumann_nk,
                )
            )
            rows.append(collect_result(prefix, eval_dir / "results.json"))

    summary = {"rows": rows}
    summary_path = out_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Phase 1 Parameter Scan",
        "",
        "| model | final relative L2 | spectral err (weighted) | spectral err (median) | spectral err (masked) | band error | rho max |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(v):
        return "n/a" if v is None else f"{v:.6g}"

    for row in rows:
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} |".format(
                row["label"],
                fmt(row["relative_l2_final"]),
                fmt(row["spectral_weighted_mean"]),
                fmt(row["spectral_median"]),
                fmt(row["spectral_masked_mean"]),
                fmt(row["band_error"]),
                fmt(row["rho_max"]),
            )
        )
    (out_root / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[phase1] wrote {summary_path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default=str(DEFAULT_ROOT))
    parser.add_argument("--n-traj", type=int, default=16)
    parser.add_argument("--data-steps", type=int, default=1024)
    parser.add_argument("--one-step-steps", type=int, default=2500)
    parser.add_argument("--rollout-steps", type=int, default=1500)
    parser.add_argument("--eval-steps", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--rollout-batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--rollout-lr", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--k-min", type=int, default=4)
    parser.add_argument("--k-max", type=int, default=12)
    parser.add_argument("--pool-size", type=int, default=512)
    parser.add_argument("--clip-grad-norm", type=float, default=1.0)
    parser.add_argument("--von-neumann-nk", type=int, default=48)
    parser.add_argument("--force-data", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
