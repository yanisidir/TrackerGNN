"""Build sparse TrackML hit graphs for edge classification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from trackergnn.data.load_trackml import load_event


def _get_torch_and_data():
    try:
        from torch_geometric.data import Data
        import torch
    except ImportError as exc:
        raise ImportError(
            "torch and torch_geometric are required to build TrackML graph tensors. "
            "Install the TrackerGNN environment before running this script."
        ) from exc
    return torch, Data


def _require_columns(table: pd.DataFrame, columns: list[str], table_name: str) -> None:
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(f"{table_name} table is missing required columns: {', '.join(missing)}")


def _wrap_delta_phi(delta_phi: np.ndarray) -> np.ndarray:
    return (delta_phi + np.pi) % (2 * np.pi) - np.pi


def _event_id_from_prefix(event_prefix: str | Path) -> str:
    return Path(event_prefix).name


def default_graph_path(event_prefix: str | Path, output_dir: str | Path = "data/processed") -> Path:
    """Return the default processed graph path for an event prefix."""
    event_id = _event_id_from_prefix(event_prefix)
    return Path(output_dir) / f"trackml_graph_{event_id}.pt"


def prepare_hits_for_graph(
    hits: pd.DataFrame,
    truth: pd.DataFrame,
    max_hits: int = 5000,
    min_particle_hits: int = 6,
    include_noise: bool = False,
) -> pd.DataFrame:
    """Merge hits with truth labels and apply the first graph-size filters."""
    if max_hits < 1:
        raise ValueError("max_hits must be at least 1")
    if min_particle_hits < 1:
        raise ValueError("min_particle_hits must be at least 1")

    _require_columns(hits, ["hit_id", "x", "y", "z"], "hits")
    _require_columns(truth, ["hit_id", "particle_id"], "truth")

    hit_truth = truth[["hit_id", "particle_id"]].drop_duplicates("hit_id")
    merged = hits.merge(hit_truth, on="hit_id", how="inner")

    signal_particle_ids = merged.loc[merged["particle_id"] != 0, "particle_id"]
    particle_hit_counts = signal_particle_ids.value_counts()
    selected_particles = particle_hit_counts[particle_hit_counts >= min_particle_hits].index

    keep_signal = merged["particle_id"].isin(selected_particles)
    keep_noise = include_noise & (merged["particle_id"] == 0)
    selected = merged.loc[keep_signal | keep_noise].copy()

    selected["r"] = (selected["x"] ** 2 + selected["y"] ** 2) ** 0.5
    selected["phi"] = np.arctan2(selected["y"], selected["x"])
    selected = selected.sort_values(["r", "z", "phi", "hit_id"]).head(max_hits)
    return selected.reset_index(drop=True)


def build_node_features(graph_hits: pd.DataFrame) -> np.ndarray:
    """Build roughly normalized node features: x, y, z, r, phi."""
    _require_columns(graph_hits, ["x", "y", "z", "r", "phi"], "graph_hits")
    features = graph_hits[["x", "y", "z", "r", "phi"]].to_numpy(dtype=np.float32)
    features[:, :4] /= 1000.0
    return features


def build_sparse_edges(
    graph_hits: pd.DataFrame,
    max_dr: float = 200.0,
    max_dphi: float = 0.2,
    max_dz: float = 300.0,
    max_neighbors: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Build outward sparse edges and binary truth labels."""
    if max_dr <= 0:
        raise ValueError("max_dr must be positive")
    if max_dphi <= 0:
        raise ValueError("max_dphi must be positive")
    if max_dz <= 0:
        raise ValueError("max_dz must be positive")
    if max_neighbors < 1:
        raise ValueError("max_neighbors must be at least 1")

    _require_columns(graph_hits, ["r", "phi", "z", "particle_id"], "graph_hits")

    r_values = graph_hits["r"].to_numpy(dtype=np.float64)
    phi_values = graph_hits["phi"].to_numpy(dtype=np.float64)
    z_values = graph_hits["z"].to_numpy(dtype=np.float64)
    particle_ids = graph_hits["particle_id"].to_numpy()

    sources: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    edge_labels: list[np.ndarray] = []

    for source_index in range(len(graph_hits)):
        stop_index = np.searchsorted(r_values, r_values[source_index] + max_dr, side="right")
        if stop_index <= source_index + 1:
            continue

        candidate_indices = np.arange(source_index + 1, stop_index)
        delta_phi = np.abs(_wrap_delta_phi(phi_values[candidate_indices] - phi_values[source_index]))
        delta_z = np.abs(z_values[candidate_indices] - z_values[source_index])
        delta_r = r_values[candidate_indices] - r_values[source_index]

        keep = (delta_phi <= max_dphi) & (delta_z <= max_dz)
        if not np.any(keep):
            continue

        candidate_indices = candidate_indices[keep]
        delta_phi = delta_phi[keep]
        delta_z = delta_z[keep]
        delta_r = delta_r[keep]

        if len(candidate_indices) > max_neighbors:
            scores = (delta_r / max_dr) ** 2 + (delta_phi / max_dphi) ** 2 + (delta_z / max_dz) ** 2
            candidate_indices = candidate_indices[np.argsort(scores)[:max_neighbors]]

        source_particle_id = particle_ids[source_index]
        candidate_particle_ids = particle_ids[candidate_indices]
        labels = (source_particle_id != 0) & (candidate_particle_ids == source_particle_id)

        sources.append(np.full(len(candidate_indices), source_index, dtype=np.int64))
        targets.append(candidate_indices.astype(np.int64))
        edge_labels.append(labels.astype(np.int64))

    if not sources:
        return np.empty((2, 0), dtype=np.int64), np.empty(0, dtype=np.int64)

    edge_index = np.vstack([np.concatenate(sources), np.concatenate(targets)])
    edge_y = np.concatenate(edge_labels)
    return edge_index, edge_y


def build_trackml_graph(
    event_prefix: str | Path,
    max_hits: int = 5000,
    min_particle_hits: int = 6,
    include_noise: bool = False,
    max_dr: float = 200.0,
    max_dphi: float = 0.2,
    max_dz: float = 300.0,
    max_neighbors: int = 16,
):
    """Load one TrackML event and build a PyTorch Geometric edge-label graph."""
    torch, Data = _get_torch_and_data()

    event = load_event(event_prefix)
    graph_hits = prepare_hits_for_graph(
        hits=event["hits"],
        truth=event["truth"],
        max_hits=max_hits,
        min_particle_hits=min_particle_hits,
        include_noise=include_noise,
    )

    node_features = build_node_features(graph_hits)
    edge_index, edge_y = build_sparse_edges(
        graph_hits=graph_hits,
        max_dr=max_dr,
        max_dphi=max_dphi,
        max_dz=max_dz,
        max_neighbors=max_neighbors,
    )

    return Data(
        x=torch.as_tensor(node_features, dtype=torch.float32),
        edge_index=torch.as_tensor(edge_index, dtype=torch.long),
        edge_y=torch.as_tensor(edge_y, dtype=torch.long),
        hit_id=torch.as_tensor(graph_hits["hit_id"].to_numpy(), dtype=torch.long),
        particle_id=torch.as_tensor(graph_hits["particle_id"].to_numpy(), dtype=torch.long),
    )


def graph_summary(data) -> dict[str, float | int]:
    """Return simple edge-class balance statistics for a graph."""
    num_nodes = int(data.x.shape[0])
    num_edges = int(data.edge_index.shape[1])
    positive_edges = int(data.edge_y.sum().item()) if num_edges else 0
    negative_edges = num_edges - positive_edges
    positive_fraction = positive_edges / num_edges if num_edges else 0.0
    return {
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "positive_edges": positive_edges,
        "negative_edges": negative_edges,
        "positive_fraction": positive_fraction,
    }


def save_graph(data, output_path: str | Path) -> Path:
    """Save a PyTorch Geometric graph object to disk."""
    torch, _ = _get_torch_and_data()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, output_path)
    return output_path
