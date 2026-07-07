"""Plot static trajectory comparisons from dataset .npz files."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ORIGINAL = REPOSITORY_ROOT / "datasets" / "original_datasets" / "hover_dataset.npz"
DEFAULT_GENERATED = REPOSITORY_ROOT / "datasets" / "datasets_bebop2" / "hover_dataset.npz"
DEFAULT_OUTPUT_DIR = REPOSITORY_ROOT / "dataset_analysis" / "results" / "visualization_plots"


def load_dataset(path: Path) -> np.lib.npyio.NpzFile:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return np.load(path, allow_pickle=True)


def trajectory_count(dataset: np.lib.npyio.NpzFile) -> int:
    return int(dataset["dx"].shape[0])


def get_time(dataset: np.lib.npyio.NpzFile, index: int) -> np.ndarray:
    if "t" in dataset.files:
        return np.asarray(dataset["t"][index], dtype=float)
    if "timegrid" in dataset.files:
        return np.asarray(dataset["timegrid"][index], dtype=float)
    return np.arange(dataset["dx"].shape[1], dtype=float)


def plot_group(
    axes: np.ndarray,
    datasets: list[tuple[str, np.lib.npyio.NpzFile]],
    index: int,
    keys: tuple[str, ...],
    title: str,
) -> None:
    for ax, key in zip(axes, keys):
        for label, dataset in datasets:
            t = get_time(dataset, index)
            values = np.asarray(dataset[key][index], dtype=float)
            ax.plot(t, values, label=label, linewidth=1.8)
        ax.set_title(key)
        ax.set_xlabel("time [s]")
        ax.grid(True, alpha=0.3)
    axes[0].figure.suptitle(title)
    axes[0].legend(loc="best")


def plot_controls(
    axes: np.ndarray,
    datasets: list[tuple[str, np.lib.npyio.NpzFile]],
    index: int,
    key: str,
    title: str,
) -> None:
    for motor_idx, ax in enumerate(axes):
        for label, dataset in datasets:
            if key not in dataset.files:
                continue
            t = get_time(dataset, index)
            values = np.asarray(dataset[key][index, :, motor_idx], dtype=float)
            ax.plot(t, values, label=label, linewidth=1.8)
        ax.set_title(f"{key}{motor_idx + 1}")
        ax.set_xlabel("time [s]")
        ax.grid(True, alpha=0.3)
    axes[0].figure.suptitle(title)
    axes[0].legend(loc="best")


def plot_3d(
    datasets: list[tuple[str, np.lib.npyio.NpzFile]],
    index: int,
    output_path: Path,
) -> None:
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    for label, dataset in datasets:
        dx = np.asarray(dataset["dx"][index], dtype=float)
        dy = np.asarray(dataset["dy"][index], dtype=float)
        dz = np.asarray(dataset["dz"][index], dtype=float)
        ax.plot(dx, dy, dz, label=label, linewidth=2.0)
        ax.scatter(dx[0], dy[0], dz[0], marker="o", s=40)
        ax.scatter(dx[-1], dy[-1], dz[-1], marker="x", s=60)
    ax.set_xlabel("dx")
    ax.set_ylabel("dy")
    ax.set_zlabel("dz")
    ax.set_title(f"Trajectory {index}")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_group_plot(
    datasets: list[tuple[str, np.lib.npyio.NpzFile]],
    index: int,
    keys: tuple[str, ...],
    title: str,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(len(keys), 1, figsize=(9, 2.8 * len(keys)), sharex=True)
    axes = np.atleast_1d(axes)
    plot_group(axes, datasets, index, keys, title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_control_plot(
    datasets: list[tuple[str, np.lib.npyio.NpzFile]],
    index: int,
    key: str,
    title: str,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
    plot_controls(axes, datasets, index, key, title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, default=DEFAULT_ORIGINAL)
    parser.add_argument("--generated", type=Path, default=DEFAULT_GENERATED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--indices", type=int, nargs="+", default=[0])
    parser.add_argument("--no-generated", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = [("Bebop1 original", load_dataset(args.original))]
    if not args.no_generated and args.generated.exists():
        datasets.append(("Bebop2 CasADi", load_dataset(args.generated)))

    min_count = min(trajectory_count(dataset) for _, dataset in datasets)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for index in args.indices:
        if index < 0 or index >= min_count:
            raise IndexError(f"Trajectory index {index} out of range 0..{min_count - 1}")
        prefix = args.output_dir / f"trajectory_{index:05d}"
        save_group_plot(datasets, index, ("dx", "dy", "dz"), f"Position error {index}", prefix.with_name(prefix.name + "_position.png"))
        save_group_plot(datasets, index, ("vx", "vy", "vz"), f"Velocity {index}", prefix.with_name(prefix.name + "_velocity.png"))
        save_group_plot(datasets, index, ("phi", "theta", "psi"), f"Euler angles {index}", prefix.with_name(prefix.name + "_attitude.png"))
        save_group_plot(datasets, index, ("p", "q", "r"), f"Angular rates {index}", prefix.with_name(prefix.name + "_rates.png"))
        save_control_plot(datasets, index, "u", f"Normalized motor commands {index}", prefix.with_name(prefix.name + "_controls.png"))
        save_control_plot(datasets, index, "omega", f"Rotor speeds {index}", prefix.with_name(prefix.name + "_omega.png"))
        plot_3d(datasets, index, prefix.with_name(prefix.name + "_3d.png"))
        print(f"Saved plots for trajectory {index} to {args.output_dir}")


if __name__ == "__main__":
    main()
