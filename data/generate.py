"""Generate HDF5 reaction-diffusion datasets from solver configs."""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import solvers  # noqa: E402


DEFAULT_OUTPUT_ROOT = Path("outputs")


def load_config(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".json", ".jsn"}:
        return json.loads(text)
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("YAML configs require PyYAML; use JSON or install pyyaml") from exc
    return yaml.safe_load(text)


def solver_from_name(name):
    try:
        fn = getattr(solvers, name)
    except AttributeError as exc:
        raise ValueError(f"unknown solver: {name}") from exc
    if not callable(fn):
        raise ValueError(f"solver is not callable: {name}")
    return fn


def block_average_downsample(traj, store_N):
    """Downsample [T,C,N,N] to [T,C,store_N,store_N] by block averaging."""
    T, C, solve_N, solve_M = traj.shape
    if solve_N != solve_M:
        raise ValueError(f"expected square grid, got {solve_N}x{solve_M}")
    if solve_N == store_N:
        return traj
    if solve_N % store_N != 0:
        raise ValueError(f"solve_N={solve_N} must be divisible by store_N={store_N}")
    r = solve_N // store_N
    return traj.reshape(T, C, store_N, r, store_N, r).mean(axis=(3, 5))


def normalized_paths(cfg):
    # out_path is taken as written (relative paths resolve against the
    # working directory). The old behavior prefixed relative paths with
    # "outputs/", which silently turned "outputs/data/x.h5" into
    # "outputs/outputs/data/x.h5" and broke the README reproduction flow.
    out_path = Path(cfg.get("out_path", DEFAULT_OUTPUT_ROOT / "data" / "dataset.h5"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return out_path


def build_solver_kwargs(cfg):
    solve_N = int(cfg["solve_N"])
    store_N = int(cfg["store_N"])
    if solve_N < store_N:
        raise ValueError("solve_N must be >= store_N")
    if solve_N == store_N and not cfg.get("allow_same_resolution", False):
        raise ValueError(
            "solve_N equals store_N. Set allow_same_resolution=true only for smoke tests."
        )

    solve_dx = float(cfg.get("solve_dx", cfg.get("dx", 1.0)))
    store_dx = float(cfg.get("store_dx", solve_dx * (solve_N / store_N)))
    solve_dt = float(cfg.get("solve_dt", cfg.get("dt", 1.0)))
    store_dt = float(cfg.get("store_dt", solve_dt * int(cfg.get("save_every", 1))))
    save_every = int(round(store_dt / solve_dt))
    if save_every < 1:
        raise ValueError("store_dt must be >= solve_dt")
    if not np.isclose(save_every * solve_dt, store_dt):
        raise ValueError("store_dt must be an integer multiple of solve_dt")

    params = dict(cfg.get("params", {}))
    kwargs = dict(
        N=solve_N,
        dx=solve_dx,
        dt=solve_dt,
        steps=int(cfg["steps"]),
        save_every=save_every,
        **params,
    )
    metadata = dict(
        solve_N=solve_N,
        store_N=store_N,
        solve_dx=solve_dx,
        store_dx=store_dx,
        solve_dt=solve_dt,
        store_dt=store_dt,
        save_every=save_every,
        steps=int(cfg["steps"]),
        params=params,
    )
    return kwargs, metadata


def write_dataset(cfg):
    solver_name = cfg.get("solver", "gray_scott")
    solver = solver_from_name(solver_name)
    out_path = normalized_paths(cfg)
    n_traj = int(cfg.get("n_traj", 1))
    seed_base = int(cfg.get("seed", cfg.get("seed_base", 0)))
    solver_kwargs, meta = build_solver_kwargs(cfg)
    store_N = meta["store_N"]

    sample = block_average_downsample(
        solver(seed=seed_base, **solver_kwargs), store_N
    ).astype("float32")
    T, C, N, _ = sample.shape

    with h5py.File(out_path, "w") as f:
        dset = f.create_dataset(
            "trajectories",
            shape=(n_traj, T, C, N, N),
            dtype="float32",
            compression="gzip",
        )
        dset[0] = sample
        print(f"[generate] wrote trajectory 1/{n_traj}", flush=True)
        for i in range(1, n_traj):
            traj = solver(seed=seed_base + i, **solver_kwargs)
            dset[i] = block_average_downsample(traj, store_N).astype("float32")
            print(f"[generate] wrote trajectory {i + 1}/{n_traj}", flush=True)

        f.attrs["solver"] = solver_name
        f.attrs["boundary"] = "periodic"
        f.attrs["dx"] = meta["store_dx"]
        f.attrs["dt"] = meta["store_dt"]
        f.attrs["solve_N"] = meta["solve_N"]
        f.attrs["store_N"] = meta["store_N"]
        f.attrs["solve_dx"] = meta["solve_dx"]
        f.attrs["store_dx"] = meta["store_dx"]
        f.attrs["solve_dt"] = meta["solve_dt"]
        f.attrs["store_dt"] = meta["store_dt"]
        f.attrs["steps"] = meta["steps"]
        f.attrs["save_every"] = meta["save_every"]
        f.attrs["seed_base"] = seed_base
        for key, value in meta["params"].items():
            f.attrs[f"param_{key}"] = value

    print(f"[generate] wrote {out_path} shape=({n_traj},{T},{C},{N},{N})")
    return out_path


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="YAML or JSON dataset config")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    write_dataset(cfg)


if __name__ == "__main__":
    main()
