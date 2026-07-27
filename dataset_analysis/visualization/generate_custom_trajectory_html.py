"""Create a Plotly HTML view for one trajectory from a dataset .npz file."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = REPOSITORY_ROOT / "datasets" / "datasets_bebop2" / "custom_initial_1p5_m2_m0p5_zero_final.npz"
DEFAULT_OUTPUT_DIR = REPOSITORY_ROOT / "dataset_analysis" / "results" / "visualization_html"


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


def get_scalar(dataset: np.lib.npyio.NpzFile, key: str, index: int) -> float | None:
    if key not in dataset.files:
        return None
    values = np.asarray(dataset[key])
    if values.ndim == 0:
        return float(values)
    return float(values[index])


def add_trajectory(fig: go.Figure, dataset: np.lib.npyio.NpzFile, index: int, label: str, row: int = 1, col: int = 1) -> None:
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
        ),
        row=row,
        col=col,
    )
    fig.add_trace(
        go.Scatter3d(
            x=[dx[0]],
            y=[dy[0]],
            z=[dz[0]],
            mode="markers",
            name=f"{label} start",
            marker={"size": 6, "symbol": "circle"},
        ),
        row=row,
        col=col,
    )
    fig.add_trace(
        go.Scatter3d(
            x=[dx[-1]],
            y=[dy[-1]],
            z=[dz[-1]],
            mode="markers",
            name=f"{label} end",
            marker={"size": 6, "symbol": "x"},
        ),
        row=row,
        col=col,
    )


def add_rpm(fig: go.Figure, dataset: np.lib.npyio.NpzFile, index: int, row: int = 2, col: int = 1) -> None:
    if "omega" not in dataset.files:
        raise KeyError("Dataset does not contain 'omega'. Use --no-rpm to plot only the 3D trajectory.")
    time = get_time(dataset, index)
    omega = np.asarray(dataset["omega"][index], dtype=float)
    for motor_idx in range(omega.shape[1]):
        fig.add_trace(
            go.Scatter(
                x=time,
                y=omega[:, motor_idx],
                mode="lines",
                name=f"omega{motor_idx + 1}",
                line={"width": 2},
            ),
            row=row,
            col=col,
        )


def make_title(dataset: np.lib.npyio.NpzFile, index: int, requested_title: str | None) -> str:
    if requested_title:
        return requested_title
    tf = get_scalar(dataset, "tf", index)
    suffix = f", tf={tf:.6f}s" if tf is not None else ""
    return f"Trajectory {index}{suffix}"


def make_figure(
    dataset: np.lib.npyio.NpzFile,
    index: int,
    label: str,
    title: str | None,
    include_rpm: bool,
) -> go.Figure:
    if include_rpm:
        fig = make_subplots(
            rows=2,
            cols=1,
            specs=[[{"type": "scene"}], [{"type": "xy"}]],
            row_heights=[0.62, 0.38],
            vertical_spacing=0.08,
            subplot_titles=(f"Trajectory {index}", "Rotor speeds"),
        )
        add_trajectory(fig, dataset, index, label)
        add_rpm(fig, dataset, index)
        fig.update_xaxes(title_text="time [s]", row=2, col=1)
        fig.update_yaxes(title_text="rpm", row=2, col=1)
        height = 920
        top_margin = 80
    else:
        fig = make_subplots(rows=1, cols=1, specs=[[{"type": "scene"}]])
        add_trajectory(fig, dataset, index, label)
        height = 720
        top_margin = 60

    fig.update_layout(
        title=make_title(dataset, index, title),
        scene={
            "xaxis_title": "dx",
            "yaxis_title": "dy",
            "zaxis_title": "dz",
            "aspectmode": "data",
        },
        legend={"orientation": "h"},
        margin={"l": 0, "r": 0, "t": top_margin, "b": 0},
        height=height,
    )
    return fig


def output_path_from_args(args: argparse.Namespace) -> Path:
    if args.output is not None:
        return args.output
    stem = args.dataset.stem
    return DEFAULT_OUTPUT_DIR / f"{stem}_trajectory_{args.trajectory:05d}.html"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--trajectory", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--label", default="Bebop2 CasADi")
    parser.add_argument("--title")
    parser.add_argument("--no-rpm", action="store_true")
    parser.add_argument("--include-plotlyjs", default="cdn", choices=("cdn", "directory", "inline", "require", "none"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with load_dataset(args.dataset) as dataset:
        count = trajectory_count(dataset)
        if args.trajectory < 0 or args.trajectory >= count:
            raise IndexError(f"Trajectory index {args.trajectory} out of range 0..{count - 1}")
        fig = make_figure(
            dataset=dataset,
            index=args.trajectory,
            label=args.label,
            title=args.title,
            include_rpm=not args.no_rpm,
        )

    output_path = output_path_from_args(args)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(output_path, include_plotlyjs=args.include_plotlyjs)
    print(f"Saved interactive view: {output_path}")


if __name__ == "__main__":
    main()
