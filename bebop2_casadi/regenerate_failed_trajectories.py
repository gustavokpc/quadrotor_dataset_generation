"""Regenerate and replace failed trajectories in a generated Bebop2 dataset.

The input archive is never modified.  Failed entries (``Success == False``)
can first be retried using their stored conditions. Persistent failures are
replaced with freshly sampled conditions from the original generation ranges.
The repaired dataset is written to a new NPZ archive.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from bebop2_casadi_ocp import (
    Bebop2Params,
    expand_solution_to_dataset_points,
    make_boundary_conditions,
    solve_ocp,
)


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE / "generated_datasets_corrected_sign" / "hover_dataset_bebop2_corrected_sign.npz"
DEFAULT_OUTPUT = HERE / "generated_datasets_corrected_sign" / "hover_dataset_bebop2_corrected_sign_repaired.npz"
STATE_KEYS = ("dx", "dy", "dz", "vx", "vy", "vz", "phi", "theta", "psi", "p", "q", "r")
INITIAL_KEYS = tuple(f"{key}0" for key in STATE_KEYS)
FINAL_KEYS = ("dxn", "dyn", "dzn", "vxn", "vyn", "vzn", "phin", "thetan", "psin", "pn", "qn", "rn")
REPLACE_KEYS = STATE_KEYS + (
    "omega", "u", "t", "timegrid", "dt", "tf", "Success", "objective", "solve_seconds",
    "Mx_ext", "My_ext", "Mz_ext",
) + INITIAL_KEYS + FINAL_KEYS


def sample_conditions(rng: np.random.Generator) -> dict[str, object]:
    """Draw a fresh sample using the original dataset-generation ranges."""
    position_world = rng.uniform([-5.0, -5.0, -1.0], [5.0, 5.0, 1.0])
    velocity_world = rng.uniform(-0.5, 0.5, size=3)
    phi, theta = rng.uniform(-40.0, 40.0, size=2) * np.pi / 180.0
    psi = rng.uniform(-np.pi, np.pi)

    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(phi), -np.sin(phi)], [0.0, np.sin(phi), np.cos(phi)]]
    )
    ry = np.array(
        [[np.cos(theta), 0.0, np.sin(theta)], [0.0, 1.0, 0.0], [-np.sin(theta), 0.0, np.cos(theta)]]
    )
    rz = np.array(
        [[np.cos(psi), -np.sin(psi), 0.0], [np.sin(psi), np.cos(psi), 0.0], [0.0, 0.0, 1.0]]
    )
    rotation = rz @ ry @ rx
    position_body = -rotation.T @ position_world
    velocity_body = rotation.T @ velocity_world

    return {
        "initial": np.concatenate(
            [position_body, velocity_body, [phi, theta, psi], rng.uniform(-1.0, 1.0, size=3)]
        ),
        "final": np.zeros(12),
        "utau0": rng.uniform(0.0, 1.0, size=4),
        "tf": 2.0,
        "mx_ext": rng.uniform(-0.04, 0.04),
        "my_ext": rng.uniform(-0.04, 0.04),
        "mz_ext": rng.uniform(-0.01, 0.01),
    }


def configure_thread_env() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


def trajectory_conditions(dataset: np.lib.npyio.NpzFile, idx: int) -> dict[str, object]:
    initial = np.array([dataset[key][idx] for key in INITIAL_KEYS], dtype=float)
    final = np.array([dataset[key][idx] for key in FINAL_KEYS], dtype=float)
    omega0 = np.asarray(dataset["omega"][idx, 0], dtype=float)
    omega_min = float(dataset["omega_min"])
    omega_max = float(dataset["omega_max"])
    utau0 = np.clip((omega0 - omega_min) / (omega_max - omega_min), 0.0, 1.0)
    return {
        "initial": initial,
        "final": final,
        "utau0": utau0,
        "tf": float(dataset["tf"][idx]),
        "mx_ext": float(dataset["Mx_ext"][idx]),
        "my_ext": float(dataset["My_ext"][idx]),
        "mz_ext": float(dataset["Mz_ext"][idx]),
    }


def solve_replacement(
    idx: int,
    conditions: dict[str, object],
    max_iter: int,
    attempts: int,
    max_resamples: int,
    seed: int,
) -> tuple[int, dict[str, object]]:
    configure_thread_env()
    rng = np.random.default_rng(seed)
    # Different duration guesses can lead IPOPT out of a failed local solve.
    guesses = [float(conditions["tf"]), 2.0, 1.0, 3.0, 5.0, 8.0]
    last: dict[str, object] | None = None
    total_seconds = 0.0
    active_conditions = conditions
    total_solves = attempts + max_resamples
    for attempt in range(total_solves):
        if attempt == attempts:
            print(f"[{idx}] original conditions still failed; sampling a new trajectory")
        if attempt >= attempts:
            active_conditions = sample_conditions(rng)
        params = Bebop2Params(
            mx_ext=float(active_conditions["mx_ext"]),
            my_ext=float(active_conditions["my_ext"]),
            mz_ext=float(active_conditions["mz_ext"]),
        )
        boundary = make_boundary_conditions(
            initial=np.asarray(active_conditions["initial"]),
            final=np.asarray(active_conditions["final"]),
            utau0=np.asarray(active_conditions["utau0"]),
            tn_guess=guesses[attempt % len(guesses)] if attempt < attempts else 2.0,
        )
        started = time.perf_counter()
        solution = solve_ocp(
            boundary,
            params=params,
            ipopt_options={
                "ipopt.print_level": 0,
                "ipopt.max_iter": max_iter,
                "ipopt.tol": 1e-6,
                "print_time": False,
            },
        )
        total_seconds += time.perf_counter() - started
        last = expand_solution_to_dataset_points(solution, params)
        if bool(last["Success"]):
            break
    assert last is not None
    last["solve_seconds"] = total_seconds
    last["Mx_ext"] = params.mx_ext
    last["My_ext"] = params.my_ext
    last["Mz_ext"] = params.mz_ext
    for key, value in zip(INITIAL_KEYS, np.asarray(active_conditions["initial"])):
        last[key] = float(value)
    for key, value in zip(FINAL_KEYS, np.asarray(active_conditions["final"])):
        last[key] = float(value)
    return idx, last


def write_repaired_archive(
    input_path: Path,
    output_path: Path,
    replacements: dict[int, dict[str, object]],
) -> None:
    """Rewrite the archive one NPY member at a time to keep memory bounded."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_suffix(output_path.suffix + ".tmp")
    with tempfile.TemporaryDirectory(prefix="repair_bebop2_") as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        with zipfile.ZipFile(input_path, "r") as source_zip, zipfile.ZipFile(
            temporary_output, "w", compression=zipfile.ZIP_STORED, allowZip64=True
        ) as target_zip:
            for info in source_zip.infolist():
                key = Path(info.filename).stem
                if key not in REPLACE_KEYS:
                    with source_zip.open(info) as source_member, target_zip.open(info.filename, "w", force_zip64=True) as target_member:
                        shutil.copyfileobj(source_member, target_member, length=16 * 1024 * 1024)
                    continue

                npy_path = temp_dir / info.filename
                with source_zip.open(info) as source_member, npy_path.open("wb") as npy_file:
                    shutil.copyfileobj(source_member, npy_file, length=16 * 1024 * 1024)
                array = np.lib.format.open_memmap(npy_path, mode="r+")
                for idx, result in replacements.items():
                    array[idx] = result[key]
                array.flush()
                del array
                target_zip.write(npy_path, arcname=info.filename, compress_type=zipfile.ZIP_STORED)
                npy_path.unlink()
    temporary_output.replace(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--attempts", type=int, default=0,
        help="Retries with the original conditions before sampling replacements (default: 0).",
    )
    parser.add_argument(
        "--max-resamples", type=int, default=10,
        help="Maximum fresh random trajectories to try after the original conditions keep failing.",
    )
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--ipopt-max-iter", type=int, default=2000)
    parser.add_argument("--dry-run", action="store_true", help="Only report failed trajectory indices.")
    parser.add_argument("--allow-failed", action="store_true", help="Write results even if retries still fail.")
    return parser.parse_args()


def main() -> None:
    configure_thread_env()
    args = parse_args()
    if args.input.resolve() == args.output.resolve():
        raise ValueError("--output must differ from --input; the source dataset is kept unchanged")
    if args.attempts < 0:
        raise ValueError("--attempts cannot be negative")
    if args.max_resamples < 0:
        raise ValueError("--max-resamples cannot be negative")
    if args.attempts + args.max_resamples < 1:
        raise ValueError("At least one original attempt or fresh resample is required")

    with np.load(args.input, allow_pickle=False) as dataset:
        failed = np.flatnonzero(~np.asarray(dataset["Success"], dtype=bool)).tolist()
        print(f"Found {len(failed)} failed trajectories: {failed}")
        if args.dry_run or not failed:
            return
        conditions = {idx: trajectory_conditions(dataset, idx) for idx in failed}

    solved = Parallel(n_jobs=args.jobs, backend="loky")(
        delayed(solve_replacement)(
            idx,
            conditions[idx],
            args.ipopt_max_iter,
            args.attempts,
            args.max_resamples,
            args.seed + idx,
        )
        for idx in failed
    )
    replacements = dict(solved)
    still_failed = [idx for idx, result in solved if not bool(result["Success"])]
    if still_failed and not args.allow_failed:
        raise RuntimeError(
            f"Retries still failed for {still_failed}; source was not modified. "
            "Increase --max-resamples/--ipopt-max-iter or pass --allow-failed."
        )

    print(f"Writing repaired dataset to {args.output}")
    write_repaired_archive(args.input, args.output, replacements)
    print(f"Done; regenerated {len(replacements)} trajectories ({len(still_failed)} still failed).")


if __name__ == "__main__":
    main()
