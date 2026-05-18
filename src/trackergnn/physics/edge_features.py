"""Geometric edge features for TrackML edge-classification baselines."""

from __future__ import annotations

import numpy as np


EDGE_FEATURE_NAMES = [
    "dr",
    "abs_dphi",
    "dz",
    "distance_3d",
    "r_inner",
    "r_outer",
    "z_inner",
    "z_outer",
]


def _to_numpy(array_like) -> np.ndarray:
    if hasattr(array_like, "detach"):
        return array_like.detach().cpu().numpy()
    if hasattr(array_like, "cpu"):
        return array_like.cpu().numpy()
    return np.asarray(array_like)


def _wrap_delta_phi(delta_phi: np.ndarray) -> np.ndarray:
    return (delta_phi + np.pi) % (2 * np.pi) - np.pi


def extract_edge_features(data, coordinate_scale: float = 1000.0) -> tuple[np.ndarray, np.ndarray]:
    """Extract classical geometric features and labels from a PyG edge graph.

    The graph builder stores `x`, `y`, `z`, and `r` divided by 1000, while
    `phi` is left unchanged. The default `coordinate_scale` converts the
    coordinate-like features back to millimetres for interpretable baselines.
    """
    node_features = _to_numpy(data.x)
    edge_index = _to_numpy(data.edge_index).astype(np.int64)
    edge_y = _to_numpy(data.edge_y).astype(np.int64)

    if node_features.ndim != 2 or node_features.shape[1] < 5:
        raise ValueError("data.x must contain at least five node features: x, y, z, r, phi")
    if edge_index.shape[0] != 2:
        raise ValueError("data.edge_index must have shape [2, num_edges]")
    if edge_index.shape[1] != edge_y.shape[0]:
        raise ValueError("edge_index and edge_y disagree on the number of edges")
    if edge_index.shape[1] == 0:
        raise ValueError("graph contains no edges")

    x = node_features[:, 0] * coordinate_scale
    y = node_features[:, 1] * coordinate_scale
    z = node_features[:, 2] * coordinate_scale
    r = node_features[:, 3] * coordinate_scale
    phi = node_features[:, 4]

    source = edge_index[0]
    target = edge_index[1]

    source_is_inner = r[source] <= r[target]
    inner = np.where(source_is_inner, source, target)
    outer = np.where(source_is_inner, target, source)

    dx = x[outer] - x[inner]
    dy = y[outer] - y[inner]
    dz = z[outer] - z[inner]
    dr = r[outer] - r[inner]
    abs_dphi = np.abs(_wrap_delta_phi(phi[outer] - phi[inner]))
    distance_3d = np.sqrt(dx**2 + dy**2 + dz**2)

    features = np.column_stack(
        [
            dr,
            abs_dphi,
            dz,
            distance_3d,
            r[inner],
            r[outer],
            z[inner],
            z[outer],
        ]
    ).astype(np.float32)

    return features, edge_y
