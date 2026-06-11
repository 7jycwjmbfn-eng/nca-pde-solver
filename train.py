"""Train NCA models on reaction-diffusion HDF5 trajectories."""

import argparse
import json
import random
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from nca_basis import build_model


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


def choose_device(name):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def spectral_mse(pred, target):
    pred_fft = torch.fft.rfft2(pred, norm="ortho")
    target_fft = torch.fft.rfft2(target, norm="ortho")
    return F.mse_loss(pred_fft.real, target_fft.real) + F.mse_loss(
        pred_fft.imag, target_fft.imag
    )


def sample_one_step(data, batch_size, device):
    n_traj, T = data.shape[:2]
    traj_idx = np.random.randint(0, n_traj, size=batch_size)
    t_idx = np.random.randint(0, T - 1, size=batch_size)
    x = torch.from_numpy(data[traj_idx, t_idx]).to(device)
    y = torch.from_numpy(data[traj_idx, t_idx + 1]).to(device)
    return x, y


def init_state_pool(data, pool_size, k_max):
    n_traj, T, C, N, _ = data.shape
    if T <= k_max:
        raise ValueError(f"dataset T={T} must be > k_max={k_max}")
    pool_states = np.empty((pool_size, C, N, N), dtype="float32")
    pool_traj = np.empty(pool_size, dtype=np.int64)
    pool_t = np.empty(pool_size, dtype=np.int64)
    reset_pool_entries(data, np.arange(pool_size), pool_states, pool_traj, pool_t, k_max)
    return pool_states, pool_traj, pool_t


def reset_pool_entries(data, entries, pool_states, pool_traj, pool_t, k_max):
    n_traj, T = data.shape[:2]
    entries = np.asarray(entries)
    traj_idx = np.random.randint(0, n_traj, size=len(entries))
    t_idx = np.random.randint(0, T - k_max, size=len(entries))
    pool_states[entries] = data[traj_idx, t_idx]
    pool_traj[entries] = traj_idx
    pool_t[entries] = t_idx


def sample_rollout_pool(data, pool, batch_size, K, k_max, device):
    pool_states, pool_traj, pool_t = pool
    pool_size = pool_states.shape[0]
    replace = batch_size > pool_size
    entries = np.random.choice(pool_size, size=batch_size, replace=replace)

    expired = pool_t[entries] + K >= data.shape[1]
    if expired.any():
        reset_pool_entries(
            data, entries[expired], pool_states, pool_traj, pool_t, k_max
        )

    x = torch.from_numpy(pool_states[entries]).to(device)
    y_np = data[pool_traj[entries], pool_t[entries] + K]
    y = torch.from_numpy(y_np).to(device)
    return entries, x, y


def update_rollout_pool(pool, entries, pred, K):
    pool_states, _pool_traj, pool_t = pool
    pool_states[entries] = pred.detach().cpu().numpy()
    pool_t[entries] += K


def save_checkpoint(path, model, model_config, train_config, data_attrs, last_loss):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "model_config": model_config,
        "train_config": train_config,
        "data_attrs": data_attrs,
        "last_loss": float(last_loss),
    }

    if path.suffix == ".safetensors":
        try:
            from safetensors.torch import save_file
        except ImportError:
            path = path.with_suffix(".pt")
            torch.save(payload, path)
            return path
        save_file(model.state_dict(), path)
        meta_path = path.with_suffix(".json")
        meta_path.write_text(
            json.dumps(
                {
                    "model_config": model_config,
                    "train_config": train_config,
                    "data_attrs": data_attrs,
                    "last_loss": float(last_loss),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return path

    torch.save(payload, path)
    return path


def load_init_state(path, device):
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(path, device=str(device))
    try:
        payload = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=device)
    if isinstance(payload, dict) and "state_dict" in payload:
        return payload["state_dict"]
    return payload


def train(args):
    seed = int(args.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    data, data_attrs = load_h5(args.data)
    channels = int(data.shape[2])
    device = choose_device(args.device)

    model_config = dict(
        channels=channels,
        perception=args.perception,
        n_learned_kernels=args.n_learned_kernels,
        hidden=args.hidden,
        dt_nca=args.dt_nca,
        learn_dt=args.learn_dt,
        stochastic=args.stochastic,
        fire_rate=args.fire_rate,
    )
    model = build_model(model_config).to(device)
    if args.init_checkpoint:
        state_dict = load_init_state(args.init_checkpoint, device)
        model.load_state_dict(state_dict)
        print(f"[train] initialized from {args.init_checkpoint}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    pool = None
    if args.mode == "rollout":
        pool = init_state_pool(data, args.pool_size, args.k_max)

    last_loss = float("nan")
    model.train()
    for step in range(1, args.train_steps + 1):
        opt.zero_grad(set_to_none=True)

        if args.mode == "one_step":
            x, target = sample_one_step(data, args.batch_size, device)
            pred = model(x)
        else:
            K = random.randint(args.k_min, args.k_max)
            entries, x, target = sample_rollout_pool(
                data, pool, args.batch_size, K, args.k_max, device
            )
            pred = model.rollout(x, K)[-1]

        loss = F.mse_loss(pred, target)
        if args.spectral_loss_weight > 0:
            loss = loss + args.spectral_loss_weight * spectral_mse(pred, target)
        loss.backward()

        if args.mode == "rollout":
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm)

        opt.step()

        if args.mode == "rollout":
            update_rollout_pool(pool, entries, pred, K)

        last_loss = float(loss.detach().cpu())
        if step == 1 or step % args.log_every == 0 or step == args.train_steps:
            print(f"[train] step={step} mode={args.mode} loss={last_loss:.6e}")

    train_config = vars(args).copy()
    train_config["data"] = str(Path(args.data).resolve())
    out_path = save_checkpoint(
        args.out, model, model_config, train_config, data_attrs, last_loss
    )
    print(f"[train] wrote checkpoint {out_path}")
    return out_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="HDF5 dataset path")
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUTPUT_ROOT / "checkpoints" / "phase0_nca.pt"),
        help="Checkpoint path. Prefer a non-C drive for large runs.",
    )
    parser.add_argument("--mode", choices=["one_step", "rollout"], default="one_step")
    parser.add_argument(
        "--perception", choices=["fixed", "learned", "basis"], default="fixed"
    )
    parser.add_argument("--n-learned-kernels", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dt-nca", type=float, default=1.0)
    parser.add_argument("--learn-dt", action="store_true")
    parser.add_argument("--stochastic", dest="stochastic", action="store_true")
    parser.add_argument("--no-stochastic", dest="stochastic", action="store_false")
    parser.set_defaults(stochastic=True)
    parser.add_argument("--fire-rate", type=float, default=0.5)
    parser.add_argument("--train-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--spectral-loss-weight", type=float, default=0.0)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=8)
    parser.add_argument("--pool-size", type=int, default=256)
    parser.add_argument("--clip-grad-norm", type=float, default=1.0)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
