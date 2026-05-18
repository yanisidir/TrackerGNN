"""TrackML event visualization utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from trackergnn.data.load_trackml import load_event


def _require_columns(table: pd.DataFrame, columns: list[str], table_name: str) -> None:
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(f"{table_name} table is missing required columns: {', '.join(missing)}")


def _trajectory_coordinate_columns(truth: pd.DataFrame) -> tuple[str, str, str]:
    if {"tx", "ty", "tz"}.issubset(truth.columns):
        return "tx", "ty", "tz"
    return "x", "y", "z"


def _get_pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for TrackML event visualization. "
            "Install the TrackerGNN environment before running this script."
        ) from exc
    return plt


def select_representative_particles(
    truth: pd.DataFrame,
    max_particles: int = 8,
    min_hits: int = 8,
) -> list[int]:
    """Select truth particles with the largest number of associated hits."""
    if max_particles < 1:
        raise ValueError("max_particles must be at least 1")
    if min_hits < 1:
        raise ValueError("min_hits must be at least 1")

    _require_columns(truth, ["particle_id"], "truth")
    particle_counts = truth.loc[truth["particle_id"] != 0, "particle_id"].value_counts()
    selected = particle_counts[particle_counts >= min_hits].head(max_particles)
    return [int(particle_id) for particle_id in selected.index]


def build_particle_trajectories(
    hits: pd.DataFrame,
    truth: pd.DataFrame,
    particle_ids: list[int],
) -> dict[int, pd.DataFrame]:
    """Build ordered trajectory point tables for selected truth particles."""
    _require_columns(hits, ["hit_id", "x", "y", "z"], "hits")
    _require_columns(truth, ["hit_id", "particle_id"], "truth")

    merged = truth.merge(hits[["hit_id", "x", "y", "z"]], on="hit_id", how="inner")
    x_col, y_col, z_col = _trajectory_coordinate_columns(merged)

    trajectories: dict[int, pd.DataFrame] = {}
    for particle_id in particle_ids:
        points = merged.loc[merged["particle_id"] == particle_id, [x_col, y_col, z_col]].copy()
        if points.empty:
            continue

        points = points.rename(columns={x_col: "x", y_col: "y", z_col: "z"})
        points["r"] = (points["x"] ** 2 + points["y"] ** 2) ** 0.5
        trajectories[particle_id] = points.sort_values(["r", "z"]).reset_index(drop=True)

    return trajectories


def _prepare_hit_coordinates(hits: pd.DataFrame) -> pd.DataFrame:
    _require_columns(hits, ["x", "y", "z"], "hits")
    coordinates = hits[["x", "y", "z"]].copy()
    coordinates["r"] = (coordinates["x"] ** 2 + coordinates["y"] ** 2) ** 0.5
    return coordinates


def _style_detector_axes(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, color="0.9", linewidth=0.8)
    ax.tick_params(direction="in", top=True, right=True)


def plot_xy_view(
    hits: pd.DataFrame,
    trajectories: dict[int, pd.DataFrame],
    output_path: str | Path,
) -> Path:
    """Plot an x-y detector view for one TrackML event."""
    plt = _get_pyplot()
    hit_coordinates = _prepare_hit_coordinates(hits)

    fig, ax = plt.subplots(figsize=(7.5, 7.5), constrained_layout=True)
    ax.scatter(
        hit_coordinates["x"],
        hit_coordinates["y"],
        s=2,
        c="0.65",
        alpha=0.35,
        linewidths=0,
        label="Detector hits",
    )

    colors = plt.cm.tab10.colors
    for index, (particle_id, points) in enumerate(trajectories.items()):
        ax.plot(
            points["x"],
            points["y"],
            color=colors[index % len(colors)],
            linewidth=1.8,
            label=f"particle {particle_id}",
        )

    _style_detector_axes(ax, "TrackML event: x-y detector view", "x [mm]", "y [mm]")
    ax.set_aspect("equal", adjustable="box")
    if trajectories:
        ax.legend(loc="best", fontsize=8, frameon=False, markerscale=3)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_rz_view(
    hits: pd.DataFrame,
    trajectories: dict[int, pd.DataFrame],
    output_path: str | Path,
) -> Path:
    """Plot an r-z detector view for one TrackML event."""
    plt = _get_pyplot()
    hit_coordinates = _prepare_hit_coordinates(hits)

    fig, ax = plt.subplots(figsize=(9.0, 6.5), constrained_layout=True)
    ax.scatter(
        hit_coordinates["z"],
        hit_coordinates["r"],
        s=2,
        c="0.65",
        alpha=0.35,
        linewidths=0,
        label="Detector hits",
    )

    colors = plt.cm.tab10.colors
    for index, (particle_id, points) in enumerate(trajectories.items()):
        ax.plot(
            points["z"],
            points["r"],
            color=colors[index % len(colors)],
            linewidth=1.8,
            label=f"particle {particle_id}",
        )

    _style_detector_axes(ax, "TrackML event: r-z detector view", "z [mm]", "r [mm]")
    if trajectories:
        ax.legend(loc="best", fontsize=8, frameon=False, markerscale=3)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def visualize_event(
    event_prefix: str | Path,
    output_dir: str | Path = "figures",
    max_particles: int = 8,
    min_hits: int = 8,
) -> dict[str, object]:
    """Load one TrackML event and save x-y and r-z detector views."""
    event = load_event(event_prefix)
    hits = event["hits"]
    truth = event["truth"]

    particle_ids = select_representative_particles(
        truth=truth,
        max_particles=max_particles,
        min_hits=min_hits,
    )
    trajectories = build_particle_trajectories(hits=hits, truth=truth, particle_ids=particle_ids)

    output_dir = Path(output_dir)
    xy_path = plot_xy_view(hits=hits, trajectories=trajectories, output_path=output_dir / "event_xy.png")
    rz_path = plot_rz_view(hits=hits, trajectories=trajectories, output_path=output_dir / "event_rz.png")

    return {
        "xy_path": xy_path,
        "rz_path": rz_path,
        "plotted_particles": len(trajectories),
        "total_hits": len(hits),
        "particle_ids": list(trajectories),
    }
