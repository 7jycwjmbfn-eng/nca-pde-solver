"""Phase 0: Gray-Scott fixed-parameter one-step NCA baseline."""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.generate import load_config, write_dataset  # noqa: E402
from evaluate import evaluate  # noqa: E402
from train import train  # noqa: E402


DEFAULT_OUTPUT_ROOT = Path("outputs/phase0")


def run(args):
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    data_path = output_root / "data" / "gray_scott_N64.h5"
    cfg["out_path"] = str(data_path)

    if args.force_data or not data_path.exists():
        write_dataset(cfg)
    else:
        print(f"[phase0] using existing dataset {data_path}")

    ckpt_path = output_root / "checkpoints" / f"nca_{args.perception}_{args.mode}.pt"
    train_args = SimpleNamespace(
        data=str(data_path),
        out=str(ckpt_path),
        mode=args.mode,
        perception=args.perception,
        n_learned_kernels=args.n_learned_kernels,
        hidden=args.hidden,
        dt_nca=args.dt_nca,
        learn_dt=args.learn_dt,
        stochastic=not args.no_stochastic,
        fire_rate=args.fire_rate,
        train_steps=args.train_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        seed=args.seed,
        log_every=args.log_every,
        spectral_loss_weight=args.spectral_loss_weight,
        k_min=args.k_min,
        k_max=args.k_max,
        pool_size=args.pool_size,
        clip_grad_norm=args.clip_grad_norm,
    )
    train(train_args)

    eval_args = SimpleNamespace(
        checkpoint=str(ckpt_path),
        data=str(data_path),
        out_dir=str(output_root / "eval"),
        traj=0,
        start=0,
        steps=args.eval_steps,
        device=args.device,
        fps=8,
        von_neumann_nk=args.von_neumann_nk,
    )
    evaluate(eval_args)
    print(f"[phase0] complete: {output_root}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(ROOT / "data" / "configs" / "phase0_gray_scott.yaml"),
    )
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--force-data", action="store_true")
    parser.add_argument("--mode", choices=["one_step", "rollout"], default="one_step")
    parser.add_argument("--perception", choices=["fixed", "learned"], default="fixed")
    parser.add_argument("--n-learned-kernels", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dt-nca", type=float, default=1.0)
    parser.add_argument("--learn-dt", action="store_true")
    parser.add_argument("--no-stochastic", action="store_true")
    parser.add_argument("--fire-rate", type=float, default=0.5)
    parser.add_argument("--train-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--spectral-loss-weight", type=float, default=0.0)
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=8)
    parser.add_argument("--pool-size", type=int, default=256)
    parser.add_argument("--clip-grad-norm", type=float, default=1.0)
    parser.add_argument("--eval-steps", type=int, default=32)
    parser.add_argument("--von-neumann-nk", type=int, default=48)
    return parser.parse_args(argv)


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
