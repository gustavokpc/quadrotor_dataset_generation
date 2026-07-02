"""Generate Bebop2 hover datasets using the old Bebop1 dataset conditions.

This script reads the original AMPL/SNOPT datasets, keeps the same trajectory
order, initial states, final states, initial rotor states, external moments,
and OCP settings, then resolves each trajectory with the Bebop2 CasADi/IPOPT
dynamics.

The output datasets contain the fields required by the existing SL training
pipeline: dx..r, Mx_ext/My_ext/Mz_ext, omega, u, t/timegrid, dt, tf, Success,
and solve metadata.
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path
from typing import Iterable

import numpy as np
from joblib import Parallel, delayed

from bebop2_casadi_ocp import (
    Bebop2Params,
    expand_solution_to_dataset_points,
    make_boundary_conditions,
    solve_ocp,
)


SOURCE_DATASETS = {
    "test": "hover_dataset_test.npz",
    "val": "hover_dataset_val.npz",
    "train": "hover_dataset_train.npz",
    "full": "hover_dataset.npz",
}
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
# DEFAULT_SOURCE_ROOT = REPOSITORY_ROOT / "data" / "original_datasets"
DEFAULT_SOURCE_ROOT = REPOSITORY_ROOT / "../autonomous_landing_tudor_2/Simulation/datasets"
DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent / "generated_datasets"

STATE_KEYS = ("dx", "dy", "dz", "vx", "vy", "vz", "phi", "theta", "psi", "p", "q", "r")
FINAL_KEYS = ("dxn", "dyn", "dzn", "vxn", "vyn", "vzn", "phin", "thetan", "psin", "pn", "qn", "rn")
INITIAL_KEYS = ("dx0", "dy0", "dz0", "vx0", "vy0", "vz0", "phi0", "theta0", "psi0", "p0", "q0", "r0")
TRAJ_KEYS_2D = STATE_KEYS + ("t", "timegrid")
TRAJ_KEYS_3D = ("omega", "u")
PER_TRAJ_KEYS = (
    "Mx_ext",
    "My_ext",
    "Mz_ext",
    "epsilon",
    "n",
    "tf",
    "dt",
    "Success",
    "objective",
    "solve_seconds",
) + INITIAL_KEYS + FINAL_KEYS


def configure_thread_env() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


def scalar_or_row(data: np.lib.npyio.NpzFile, key: str, idx: int):
    value = data[key]
    if value.shape == ():
        return value.item()
    return value[idx].item() if value.ndim == 1 else value[idx]


def load_source_conditions(source_path: Path) -> dict[str, np.ndarray | float | int]:
    with np.load(source_path, allow_pickle=True) as data:
        count = int(data["Success"].shape[0])
        payload: dict[str, np.ndarray | float | int] = {"count": count}
        for key in INITIAL_KEYS + FINAL_KEYS + ("Mx_ext", "My_ext", "Mz_ext", "epsilon", "n", "utau0", "tf"):
            payload[key] = np.asarray(data[key])
        for key in ("omega_min", "omega_max", "maxphi", "maxtheta", "tau", "g", "tn"):
            payload[key] = data[key].item() if key in data.files else None
    return payload


def make_params(source: dict[str, np.ndarray | float | int], idx: int) -> Bebop2Params:
    return Bebop2Params(
        n=int(np.asarray(source["n"])[idx]),
        g=float(source["g"]) if source.get("g") is not None else 9.81,
        epsilon=float(np.asarray(source["epsilon"])[idx]),
        omega_min=float(source["omega_min"]) if source.get("omega_min") is not None else 5000.0,
        omega_max=float(source["omega_max"]) if source.get("omega_max") is not None else 10000.0,
        tau=float(source["tau"]) if source.get("tau") is not None else 0.06,
        maxphi=float(source["maxphi"]) if source.get("maxphi") is not None else 80.0 * np.pi / 180.0,
        maxtheta=float(source["maxtheta"]) if source.get("maxtheta") is not None else 80.0 * np.pi / 180.0,
        mx_ext=float(np.asarray(source["Mx_ext"])[idx]),
        my_ext=float(np.asarray(source["My_ext"])[idx]),
        mz_ext=float(np.asarray(source["Mz_ext"])[idx]),
    )


def make_boundary(source: dict[str, np.ndarray | float | int], idx: int):
    initial = np.asarray([np.asarray(source[key])[idx] for key in INITIAL_KEYS], dtype=float)
    final = np.asarray([np.asarray(source[key])[idx] for key in FINAL_KEYS], dtype=float)
    utau0 = np.asarray(source["utau0"])[idx].astype(float)
    tn_guess = float(np.asarray(source["tf"])[idx]) if "tf" in source else 2.0
    return make_boundary_conditions(initial=initial, final=final, utau0=utau0, tn_guess=tn_guess)


def solve_one(idx: int, source: dict[str, np.ndarray | float | int], ipopt_max_iter: int) -> tuple[int, dict[str, object]]:
    configure_thread_env()
    params = make_params(source, idx)
    boundary = make_boundary(source, idx)
    start = time.perf_counter()
    solution = solve_ocp(
        boundary,
        params=params,
        ipopt_options={
            "ipopt.print_level": 0,
            "ipopt.max_iter": ipopt_max_iter,
            "ipopt.tol": 1e-6,
            "print_time": False,
        },
    )
    solve_seconds = time.perf_counter() - start
    expanded = expand_solution_to_dataset_points(solution, params)
    expanded["solve_seconds"] = solve_seconds
    expanded["Mx_ext"] = params.mx_ext
    expanded["My_ext"] = params.my_ext
    expanded["Mz_ext"] = params.mz_ext
    expanded["epsilon"] = params.epsilon
    expanded["n"] = params.n
    for key, value in zip(INITIAL_KEYS, boundary.initial):
        expanded[key] = float(value)
    for key, value in zip(FINAL_KEYS, boundary.final):
        expanded[key] = float(value)
    return idx, expanded


def ensure_memmap(path: Path, shape: tuple[int, ...], dtype) -> np.memmap:
    if path.exists():
        return np.lib.format.open_memmap(path, mode="r+")
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def prepare_work_arrays(work_dir: Path, count: int, len_traj: int) -> dict[str, np.memmap]:
    arrays: dict[str, np.memmap] = {}
    for key in TRAJ_KEYS_2D:
        arrays[key] = ensure_memmap(work_dir / f"{key}.npy", (count, len_traj), np.float64)
    for key in TRAJ_KEYS_3D:
        arrays[key] = ensure_memmap(work_dir / f"{key}.npy", (count, len_traj, 4), np.float64)
    for key in PER_TRAJ_KEYS:
        dtype = np.bool_ if key == "Success" else np.float64
        arrays[key] = ensure_memmap(work_dir / f"{key}.npy", (count,), dtype)
    return arrays


def write_result(arrays: dict[str, np.memmap], idx: int, result: dict[str, object]) -> None:
    for key in STATE_KEYS:
        arrays[key][idx, :] = np.asarray(result[key], dtype=float)
    arrays["omega"][idx, :, :] = np.asarray(result["omega"], dtype=float)
    arrays["u"][idx, :, :] = np.asarray(result["u"], dtype=float)
    arrays["t"][idx, :] = np.asarray(result["t"], dtype=float)
    arrays["timegrid"][idx, :] = np.asarray(result["timegrid"], dtype=float)
    for key in PER_TRAJ_KEYS:
        arrays[key][idx] = result[key]


def flush_arrays(arrays: dict[str, np.memmap]) -> None:
    for array in arrays.values():
        array.flush()


def save_npz_from_work(work_dir: Path, output_path: Path, compressed: bool, constants: dict[str, object]) -> None:
    payload = {
        path.stem: np.load(path, mmap_mode="r")
        for path in sorted(work_dir.glob("*.npy"))
        if path.stem != "completed"
    }
    payload.update(constants)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if compressed:
        np.savez_compressed(output_path, **payload)
    else:
        np.savez(output_path, **payload)


def iter_batches(indices: list[int], batch_size: int) -> Iterable[list[int]]:
    for start in range(0, len(indices), batch_size):
        yield indices[start:start + batch_size]


def format_duration(seconds: float) -> str:
    seconds = max(float(seconds), 0.0)
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def split_constants(source: dict[str, np.ndarray | float | int]) -> dict[str, object]:
    params = Bebop2Params(
        n=int(np.asarray(source["n"])[0]),
        epsilon=float(np.asarray(source["epsilon"])[0]),
        omega_min=float(source["omega_min"]) if source.get("omega_min") is not None else 5000.0,
        omega_max=float(source["omega_max"]) if source.get("omega_max") is not None else 10000.0,
        tau=float(source["tau"]) if source.get("tau") is not None else 0.06,
        maxphi=float(source["maxphi"]) if source.get("maxphi") is not None else 80.0 * np.pi / 180.0,
        maxtheta=float(source["maxtheta"]) if source.get("maxtheta") is not None else 80.0 * np.pi / 180.0,
    )
    return {
        "dynamics_model": "bebop2_quadrotor_sim_matlab",
        "Ixx": params.ixx,
        "Iyy": params.iyy,
        "Izz": params.izz,
        "g": params.g,
        "mass": params.mass,
        "tau": params.tau,
        "omega_min": params.omega_min,
        "omega_max": params.omega_max,
        "maxphi": params.maxphi,
        "maxtheta": params.maxtheta,
        "rho": params.rho,
        "rotor_radius": params.rotor_radius,
        "arm_l": params.arm_l,
        "arm_b": params.arm_b,
    }


def generate_split(args: argparse.Namespace, split: str) -> None:
    source_path = args.source_root / SOURCE_DATASETS[split]
    output_path = args.output_root / SOURCE_DATASETS[split]
    work_dir = args.output_root / "_work" / split
    completed_path = work_dir / "completed.npy"

    if output_path.exists() and not args.overwrite and not args.resume:
        print(f"[{split}] exists, skipping: {output_path}")
        return
    if args.overwrite and work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{split}] loading source conditions from {source_path}")
    source = load_source_conditions(source_path)
    count = int(source["count"])
    if args.limit is not None:
        count = min(count, args.limit)
    n = int(np.asarray(source["n"])[0])
    len_traj = 2 * n - 1
    arrays = prepare_work_arrays(work_dir, count, len_traj)
    completed = ensure_memmap(completed_path, (count,), np.bool_)

    indices = [idx for idx in range(count) if args.overwrite or not bool(completed[idx])]
    print(f"[{split}] output={output_path}")
    print(f"[{split}] total={count} remaining={len(indices)} jobs={args.jobs} batch_size={args.batch_size}")

    done = int(np.sum(completed))
    start_time = time.perf_counter()
    for batch in iter_batches(indices, args.batch_size):
        batch_start = time.perf_counter()
        results = Parallel(n_jobs=args.jobs, backend="loky")(
            delayed(solve_one)(idx, source, args.ipopt_max_iter) for idx in batch
        )
        for idx, result in results:
            write_result(arrays, idx, result)
            completed[idx] = True
            done += 1
        flush_arrays(arrays)
        completed.flush()
        elapsed = time.perf_counter() - start_time
        batch_elapsed = time.perf_counter() - batch_start
        rate = max(done, 1) / max(elapsed, 1e-9)
        remaining = max(count - done, 0)
        eta = remaining / rate if rate > 0.0 else 0.0
        percent = 100.0 * done / max(count, 1)
        print(
            f"[{split}] {done}/{count} ({percent:.2f}%) "
            f"batch={len(batch)} batch_time={format_duration(batch_elapsed)} "
            f"elapsed={format_duration(elapsed)} eta={format_duration(eta)} "
            f"avg_rate={rate:.3f} traj/s"
        )

    print(f"[{split}] writing dataset {output_path}")
    save_npz_from_work(work_dir, output_path, compressed=args.compressed, constants=split_constants(source))
    if not args.keep_work:
        shutil.rmtree(work_dir)
    print(f"[{split}] done")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )
    parser.add_argument("--splits", nargs="+", choices=tuple(SOURCE_DATASETS), default=["full"])
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None, help="Debug limit per split.")
    parser.add_argument("--ipopt-max-iter", type=int, default=1200)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--compressed", action="store_true")
    parser.add_argument("--keep-work", action="store_true")
    return parser.parse_args()


def main() -> None:
    configure_thread_env()
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        generate_split(args, split)


if __name__ == "__main__":
    main()
