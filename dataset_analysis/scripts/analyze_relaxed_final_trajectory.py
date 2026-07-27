"""Compare one original trajectory, one corrected Bebop2 trajectory, and one relaxed-final CasADi solve."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
BEBOP2_DIR = REPOSITORY_ROOT / "bebop2_casadi"
sys.path.insert(0, str(BEBOP2_DIR))

from bebop2_casadi_ocp import (  # noqa: E402
    Bebop2Params,
    expand_solution_to_dataset_points,
    make_boundary_conditions,
    solve_ocp,
)


STATE_KEYS = ("dx", "dy", "dz", "vx", "vy", "vz", "phi", "theta", "psi", "p", "q", "r")
STATE_LABELS = {
    "position": ("dx", "dy", "dz"),
    "velocity": ("vx", "vy", "vz"),
    "attitude": ("phi", "theta", "psi"),
    "rates": ("p", "q", "r"),
}


def load_dataset(path: Path) -> np.lib.npyio.NpzFile:
    if not path.exists():
        raise FileNotFoundError(path)
    return np.load(path, allow_pickle=True)


def trajectory_from_dataset(dataset: np.lib.npyio.NpzFile, idx: int) -> dict[str, np.ndarray | float | bool | str]:
    traj: dict[str, np.ndarray | float | bool | str] = {}
    for key in STATE_KEYS + ("t", "timegrid", "dt", "tf", "Success"):
        if key in dataset.files:
            value = dataset[key]
            traj[key] = value[idx].item() if value.ndim == 1 else np.asarray(value[idx], dtype=float)
    for key in ("omega", "u"):
        if key in dataset.files:
            traj[key] = np.asarray(dataset[key][idx], dtype=float)
    return traj


def state_matrix(traj: dict[str, np.ndarray | float | bool | str]) -> np.ndarray:
    return np.vstack([np.asarray(traj[key], dtype=float) for key in STATE_KEYS])


def get_time(traj: dict[str, np.ndarray | float | bool | str]) -> np.ndarray:
    if "t" in traj:
        return np.asarray(traj["t"], dtype=float)
    if "timegrid" in traj:
        return np.asarray(traj["timegrid"], dtype=float)
    return np.arange(np.asarray(traj["dx"]).size, dtype=float)


def final_state(traj: dict[str, np.ndarray | float | bool | str]) -> np.ndarray:
    return state_matrix(traj)[:, -1]


def initial_state_from_dataset(dataset: np.lib.npyio.NpzFile, idx: int) -> np.ndarray:
    return np.asarray([dataset[key][idx] for key in (
        "dx0", "dy0", "dz0", "vx0", "vy0", "vz0", "phi0", "theta0", "psi0", "p0", "q0", "r0"
    )], dtype=float)


def solve_relaxed_position_case(
    source: np.lib.npyio.NpzFile,
    source_idx: int,
    ipopt_max_iter: int,
    use_source_moments: bool,
) -> dict[str, np.ndarray | float | bool | str]:
    initial = initial_state_from_dataset(source, source_idx)
    target_position = np.asarray([source[key][source_idx, -1] for key in ("dx", "dy", "dz")], dtype=float)
    final_for_guess = initial.copy()
    final_for_guess[:3] = target_position
    utau0 = np.asarray(source["utau0"][source_idx], dtype=float)

    if use_source_moments:
        params = Bebop2Params(
            mx_ext=float(source["Mx_ext"][source_idx]),
            my_ext=float(source["My_ext"][source_idx]),
            mz_ext=float(source["Mz_ext"][source_idx]),
        )
    else:
        params = Bebop2Params()

    boundary = make_boundary_conditions(
        initial=initial,
        final=final_for_guess,
        utau0=utau0,
        tn_guess=2.0,
    )
    solution = solve_ocp(
        boundary,
        params=params,
        ipopt_options={
            "ipopt.print_level": 0,
            "ipopt.max_iter": ipopt_max_iter,
            "ipopt.tol": 1e-6,
            "print_time": False,
        },
        final_state_indices=[0, 1, 2],
    )
    expanded = expand_solution_to_dataset_points(solution, params)
    expanded["status"] = solution["status"]
    expanded["objective"] = solution["objective"]
    expanded["Success"] = solution["Success"]
    return expanded


def plot_state_groups(
    trajectories: list[tuple[str, dict[str, np.ndarray | float | bool | str]]],
    output_dir: Path,
) -> None:
    colors = {
        "original_full": "tab:blue",
        "bebop2_corrected": "tab:orange",
        "casadi_relaxed_position": "tab:green",
    }
    for group_name, keys in STATE_LABELS.items():
        fig, axes = plt.subplots(len(keys), 1, figsize=(10, 7.5), sharex=False)
        for ax, key in zip(np.atleast_1d(axes), keys):
            for label, traj in trajectories:
                ax.plot(get_time(traj), np.asarray(traj[key], dtype=float), label=label, linewidth=1.7, color=colors.get(label))
                ax.scatter(get_time(traj)[0], np.asarray(traj[key], dtype=float)[0], s=18, color=colors.get(label))
                ax.scatter(get_time(traj)[-1], np.asarray(traj[key], dtype=float)[-1], marker="x", s=32, color=colors.get(label))
            ax.set_title(key)
            ax.set_xlabel("time [s]")
            ax.grid(True, alpha=0.25)
        axes[0].legend(loc="best")
        fig.suptitle(f"State comparison: {group_name}")
        fig.tight_layout()
        fig.savefig(output_dir / f"states_{group_name}.png", dpi=160)
        plt.close(fig)


def plot_individual_states(label: str, traj: dict[str, np.ndarray | float | bool | str], output_dir: Path) -> None:
    fig, axes = plt.subplots(4, 3, figsize=(13, 9), sharex=False)
    t = get_time(traj)
    for ax, key in zip(axes.ravel(), STATE_KEYS):
        values = np.asarray(traj[key], dtype=float)
        ax.plot(t, values, linewidth=1.6)
        ax.scatter(t[0], values[0], s=18)
        ax.scatter(t[-1], values[-1], marker="x", s=35)
        ax.set_title(key)
        ax.grid(True, alpha=0.25)
    fig.suptitle(label)
    fig.tight_layout()
    fig.savefig(output_dir / f"{label}_states.png", dpi=160)
    plt.close(fig)


def plot_3d(trajectories: list[tuple[str, dict[str, np.ndarray | float | bool | str]]], output_dir: Path) -> None:
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    for label, traj in trajectories:
        dx = np.asarray(traj["dx"], dtype=float)
        dy = np.asarray(traj["dy"], dtype=float)
        dz = np.asarray(traj["dz"], dtype=float)
        ax.plot(dx, dy, dz, label=label, linewidth=2.0)
        ax.scatter(dx[0], dy[0], dz[0], marker="o", s=35)
        ax.scatter(dx[-1], dy[-1], dz[-1], marker="x", s=55)
    ax.set_xlabel("dx")
    ax.set_ylabel("dy")
    ax.set_zlabel("dz")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_dir / "position_3d_comparison.png", dpi=160)
    plt.close(fig)


def interpolate_to_unit_grid(traj: dict[str, np.ndarray | float | bool | str], grid: np.ndarray) -> np.ndarray:
    values = state_matrix(traj)
    local_grid = np.linspace(0.0, 1.0, values.shape[1])
    return np.vstack([np.interp(grid, local_grid, row) for row in values])


def group_norms(diff: np.ndarray) -> dict[str, float]:
    return {
        "position_l2": float(np.linalg.norm(diff[0:3])),
        "velocity_l2": float(np.linalg.norm(diff[3:6])),
        "attitude_l2": float(np.linalg.norm(diff[6:9])),
        "rates_l2": float(np.linalg.norm(diff[9:12])),
        "all_state_l2": float(np.linalg.norm(diff)),
        "all_state_max_abs": float(np.max(np.abs(diff))),
    }


def comparison_metrics(
    a: dict[str, np.ndarray | float | bool | str],
    b: dict[str, np.ndarray | float | bool | str],
) -> dict[str, object]:
    final_diff = final_state(b) - final_state(a)
    grid = np.linspace(0.0, 1.0, 199)
    curve_diff = interpolate_to_unit_grid(b, grid) - interpolate_to_unit_grid(a, grid)
    return {
        "final_diff_b_minus_a": {key: float(value) for key, value in zip(STATE_KEYS, final_diff)},
        "final_norms": group_norms(final_diff),
        "trajectory_rmse_by_state": {
            key: float(np.sqrt(np.mean(curve_diff[idx] ** 2))) for idx, key in enumerate(STATE_KEYS)
        },
        "trajectory_max_abs_by_state": {
            key: float(np.max(np.abs(curve_diff[idx]))) for idx, key in enumerate(STATE_KEYS)
        },
    }


def write_summary(
    output_dir: Path,
    source_idx: int,
    corrected_idx: int,
    trajectories: list[tuple[str, dict[str, np.ndarray | float | bool | str]]],
    metrics: dict[str, object],
) -> None:
    lines = [
        f"source_full_index: {source_idx}",
        f"corrected_test_index: {corrected_idx}",
        "",
        "Final states:",
    ]
    for label, traj in trajectories:
        values = final_state(traj)
        lines.append(f"{label}:")
        for key, value in zip(STATE_KEYS, values):
            lines.append(f"  {key}: {value:.12g}")
        lines.append(f"  tf: {float(traj['tf']):.12g}" if "tf" in traj else "  tf: missing")
        lines.append(f"  Success: {traj.get('Success', 'missing')}")
        lines.append("")

    lines.append("Pairwise metrics:")
    lines.append(json.dumps(metrics, indent=2, sort_keys=True))
    (output_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-full", type=Path, default=REPOSITORY_ROOT / "datasets" / "original_datasets" / "hover_dataset.npz")
    parser.add_argument("--corrected", type=Path, default=REPOSITORY_ROOT / "datasets" / "datasets_bebop2" / "hover_dataset_test_bebop2_corrected.npz")
    parser.add_argument("--source-index", type=int, default=52453)
    parser.add_argument("--corrected-index", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=REPOSITORY_ROOT / "dataset_analysis" / "results" / "relaxed_final_analysis")
    parser.add_argument("--ipopt-max-iter", type=int, default=1200)
    parser.add_argument("--zero-moments", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    original = load_dataset(args.original_full)
    corrected = load_dataset(args.corrected)

    original_traj = trajectory_from_dataset(original, args.source_index)
    corrected_traj = trajectory_from_dataset(corrected, args.corrected_index)
    relaxed_traj = solve_relaxed_position_case(
        original,
        args.source_index,
        ipopt_max_iter=args.ipopt_max_iter,
        use_source_moments=not args.zero_moments,
    )

    trajectories = [
        ("original_full", original_traj),
        ("bebop2_corrected", corrected_traj),
        ("casadi_relaxed_position", relaxed_traj),
    ]

    for label, traj in trajectories:
        plot_individual_states(label, traj, args.output_dir)
    plot_state_groups(trajectories, args.output_dir)
    plot_3d(trajectories, args.output_dir)

    metrics = {
        "corrected_vs_original": comparison_metrics(original_traj, corrected_traj),
        "relaxed_vs_original": comparison_metrics(original_traj, relaxed_traj),
        "relaxed_vs_corrected": comparison_metrics(corrected_traj, relaxed_traj),
    }
    write_summary(args.output_dir, args.source_index, args.corrected_index, trajectories, metrics)
    print(f"Saved analysis to {args.output_dir}")
    print(f"Relaxed solve success: {relaxed_traj['Success']}")
    print(f"Relaxed solve status: {relaxed_traj['status']}")


if __name__ == "__main__":
    main()
