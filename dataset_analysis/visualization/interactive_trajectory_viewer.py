"""Create interactive 3D HTML trajectory views from dataset .npz files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import plotly.graph_objects as go


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ORIGINAL = REPOSITORY_ROOT / "datasets" / "original_datasets" / "hover_dataset.npz"
DEFAULT_GENERATED = REPOSITORY_ROOT / "datasets" / "datasets_bebop2" / "hover_dataset.npz"
DEFAULT_OUTPUT_DIR = REPOSITORY_ROOT / "dataset_analysis" / "results" / "visualization_html"


def load_dataset(path: Path) -> np.lib.npyio.NpzFile:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return np.load(path, allow_pickle=True)


def trajectory_count(dataset: np.lib.npyio.NpzFile) -> int:
    return int(dataset["dx"].shape[0])


def add_trajectory(fig: go.Figure, dataset: np.lib.npyio.NpzFile, index: int, label: str) -> None:
    dx = np.asarray(dataset["dx"][index], dtype=float)
    dy = np.asarray(dataset["dy"][index], dtype=float)
    dz = np.asarray(dataset["dz"][index], dtype=float)
    fig.add_trace(
        go.Scatter3d(
            x=dx,
            y=dy,
            z=dz,
            mode="lines",
            name=label,
            line={"width": 6},
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[dx[0]],
            y=[dy[0]],
            z=[dz[0]],
            mode="markers",
            name=f"{label} start",
            marker={"size": 6, "symbol": "circle"},
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[dx[-1]],
            y=[dy[-1]],
            z=[dz[-1]],
            mode="markers",
            name=f"{label} end",
            marker={"size": 6, "symbol": "x"},
        )
    )


def make_figure(datasets: list[tuple[str, np.lib.npyio.NpzFile]], index: int) -> go.Figure:
    fig = go.Figure()
    for label, dataset in datasets:
        add_trajectory(fig, dataset, index, label)
    fig.update_layout(
        title=f"Trajectory {index}",
        scene={
            "xaxis_title": "dx",
            "yaxis_title": "dy",
            "zaxis_title": "dz",
            "aspectmode": "data",
        },
        legend={"orientation": "h"},
        margin={"l": 0, "r": 0, "t": 50, "b": 0},
    )
    return fig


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
        output_path = args.output_dir / f"trajectory_{index:05d}.html"
        fig = make_figure(datasets, index)
        fig.write_html(output_path, include_plotlyjs="cdn")
        print(f"Saved interactive view: {output_path}")


if __name__ == "__main__":
    main()
