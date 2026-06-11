"""Allen-Cahn generality check: do the Gray-Scott conclusions transfer?

Trains fixed / learned / basis perception NCAs on Allen-Cahn (the second
solver in solvers.py, unused by phases 0-5), evaluates with the v2 metrics,
and records the kernel-decomposition residuals. Questions:

- accuracy: is the spots-regime result (NCA as usable surrogate) PDE-specific?
- interpretability: on a scalar diffusion-driven equation, does the learned
  perception finally land in the differential-operator span, or does the
  large-residual finding persist?

dt_frame is chosen so one frame's diffusion length (sqrt(eps^2 * dt) = 1 px)
matches the 3x3 receptive field per step, mirroring the Gray-Scott setup
(sqrt(Du * dt_frame) ~ 1.1 px). No convergence scan here: the spatial-axis
protocol and its caveats are already established on Gray-Scott.
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.generate import write_dataset  # noqa: E402
from diagnostics_v2 import DxAwareNCAv2  # noqa: E402
from evaluate import choose_device, evaluate, load_checkpoint  # noqa: E402
from nca_basis import build_model  # noqa: E402
from train import train  # noqa: E402


DEFAULT_ROOT = Path("outputs/phase_allen_cahn")
AC_PARAMS = {"eps": 1.0, "stabilize": 2.0}


def dataset_config(out_path, n_traj, seed):
    return {
        "solver": "allen_cahn",
        "out_path": str(Path(out_path).resolve()),
        "n_traj": n_traj,
        "seed": seed,
        "solve_N": 128,
        "store_N": 64,
        "solve_dx": 0.5,
        "store_dx": 1.0,
        "solve_dt": 0.25,
        "store_dt": 1.0,
        "steps": 512,
        "params": AC_PARAMS,
    }


def train_args(data_path, out_path, perception, mode, args, init_checkpoint=None):
    return SimpleNamespace(
        data=str(data_path),
        out=str(out_path),
        mode=mode,
        perception=perception,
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

    train_data = out_root / "data" / "allen_cahn_train.h5"
    eval_data = out_root / "data" / "allen_cahn_eval.h5"
    if args.force_data or not train_data.exists():
        write_dataset(dataset_config(train_data, args.n_traj, seed=42))
    if args.force_data or not eval_data.exists():
        write_dataset(dataset_config(eval_data, 1, seed=4242))

    rows = []
    for perception in ("fixed", "learned", "basis"):
        one = out_root / "checkpoints" / f"ac_{perception}_one.safetensors"
        roll = out_root / "checkpoints" / f"ac_{perception}_rollout.safetensors"
        if args.force_train or not roll.exists():
            train(train_args(train_data, one, perception, "one_step", args))
            train(train_args(train_data, roll, perception, "rollout", args,
                             init_checkpoint=one))

        eval_dir = out_root / "eval" / perception
        evaluate(SimpleNamespace(
            checkpoint=str(roll),
            data=str(eval_data),
            out_dir=str(eval_dir),
            traj=0,
            start=args.eval_start,
            steps=args.eval_steps,
            device=args.device,
            fps=8,
            von_neumann_nk=48,
        ))
        res = json.loads((eval_dir / "results.json").read_text(encoding="utf-8"))

        ckpt = load_checkpoint(roll, device)
        model = build_model(ckpt["model_config"])
        model.load_state_dict(
            {k: v.cpu() for k, v in ckpt["state_dict"].items()}
        )
        model.eval()
        wrap = DxAwareNCAv2(model, dx_train=1.0)
        rows.append({
            "perception": perception,
            "final_relative_l2": res["relative_l2_final"],
            "spectral_error_v2": res["spectral_error_v2"],
            "max_rel_residual": wrap.max_rel_residual(),
            "kernel_report": wrap.kernel_report,
        })
        print(f"[allen_cahn] {perception}: final L2={res['relative_l2_final']:.4g} "
              f"spec_weighted={res['spectral_error_v2']['weighted_mean']:.4g} "
              f"max_rel_residual={rows[-1]['max_rel_residual']:.3f}",
              flush=True)

    result = {
        "params": AC_PARAMS,
        "dt_frame": 1.0,
        "eval_start": args.eval_start,
        "eval_steps": args.eval_steps,
        "recipe": "one_step 2500 + rollout 1500, seed 17, held-out eval seed",
        "rows": rows,
    }
    results_json = Path(args.results_json)
    results_json.parent.mkdir(parents=True, exist_ok=True)
    results_json.write_text(json.dumps(result, indent=2, ensure_ascii=False),
                            encoding="utf-8")
    print(f"[allen_cahn] wrote {results_json}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default=str(DEFAULT_ROOT))
    parser.add_argument("--n-traj", type=int, default=16)
    parser.add_argument("--eval-steps", type=int, default=64)
    parser.add_argument(
        "--eval-start", type=int, default=64,
        help="start frame for the eval rollout; the default skips the "
        "noise-to-domains transient, which is initial-condition sensitive "
        "(pointwise L2 from t=0 must decorrelate, as in the worms regime)",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--force-data", action="store_true")
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--results-json", default="results/phase_allen_cahn.json")
    return parser.parse_args(argv)


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
