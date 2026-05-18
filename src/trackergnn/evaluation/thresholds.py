"""Threshold scans for TrackML edge-classification models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_score, recall_score

from trackergnn.models.edge_gnn import EdgeGNN
from trackergnn.training.baseline_edges import load_graph
from trackergnn.training.train_edge_gnn import add_edge_split_masks


def load_edge_gnn_checkpoint(checkpoint_path: str | Path, device: torch.device) -> tuple[EdgeGNN, dict]:
    """Load a trained EdgeGNN checkpoint and return the model plus metadata."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing EdgeGNN checkpoint: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_config = checkpoint.get("model_config")
    if model_config is None:
        raise ValueError("checkpoint is missing model_config")

    model = EdgeGNN(**model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def apply_checkpoint_or_default_split(
    data,
    checkpoint: dict,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    random_state: int = 42,
):
    """Restore saved edge masks when available, otherwise rebuild the deterministic split."""
    mask_keys = ("edge_train_mask", "edge_val_mask", "edge_test_mask")
    if all(key in checkpoint for key in mask_keys):
        data.edge_train_mask = checkpoint["edge_train_mask"].bool()
        data.edge_val_mask = checkpoint["edge_val_mask"].bool()
        data.edge_test_mask = checkpoint["edge_test_mask"].bool()
        return data

    split_config = checkpoint.get("split_config", {})
    val_fraction = split_config.get("val_fraction", val_fraction)
    test_fraction = split_config.get("test_fraction", test_fraction)
    random_state = split_config.get("random_state", random_state)
    return add_edge_split_masks(
        data,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        random_state=random_state,
    )


@torch.no_grad()
def score_edge_gnn_test_edges(
    graph_path: str | Path,
    checkpoint_path: str | Path,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    random_state: int = 42,
    device_name: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Recompute test-set labels and EdgeGNN scores from a graph and checkpoint."""
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, checkpoint = load_edge_gnn_checkpoint(checkpoint_path, device)

    data = load_graph(graph_path)
    data = apply_checkpoint_or_default_split(
        data,
        checkpoint,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        random_state=random_state,
    ).to(device)

    test_mask = data.edge_test_mask
    edge_label_index = data.edge_index[:, test_mask]
    logits = model(data.x, data.edge_index, edge_label_index)
    y_score = torch.sigmoid(logits).detach().cpu().numpy()
    y_true = data.edge_y[test_mask].detach().cpu().numpy().astype(np.int64)
    return y_true, y_score


def scan_thresholds(
    y_true: np.ndarray,
    y_score: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Scan decision thresholds and compute precision, recall, F1, and edge counts."""
    if thresholds is None:
        thresholds = np.arange(0.01, 1.00, 0.01)

    rows = []
    for threshold in thresholds:
        y_pred = (y_score >= threshold).astype(np.int64)
        rows.append(
            {
                "threshold": float(threshold),
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred, zero_division=0),
                "f1": f1_score(y_true, y_pred, zero_division=0),
                "predicted_positive_edges": int(y_pred.sum()),
            }
        )

    return pd.DataFrame(rows)


def best_threshold_by_f1(scan: pd.DataFrame) -> pd.Series:
    """Return the scan row with the best F1 score."""
    if scan.empty:
        raise ValueError("threshold scan is empty")
    best_index = scan.sort_values(["f1", "precision", "recall"], ascending=False).index[0]
    return scan.loc[best_index]


def save_threshold_scan(scan: pd.DataFrame, output_path: str | Path) -> Path:
    """Save threshold scan results to CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scan.to_csv(output_path, index=False)
    return output_path


def plot_threshold_scan(scan: pd.DataFrame, output_path: str | Path) -> Path:
    """Save a clean threshold-scan summary plot."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("matplotlib is required to save the threshold scan plot.") from exc

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.0, 5.0), constrained_layout=True)
    ax.plot(scan["threshold"], scan["precision"], label="Precision", linewidth=1.8)
    ax.plot(scan["threshold"], scan["recall"], label="Recall", linewidth=1.8)
    ax.plot(scan["threshold"], scan["f1"], label="F1", linewidth=1.8)
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Metric value")
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, color="0.9", linewidth=0.8)
    ax.tick_params(direction="in", top=True, right=True)

    best = best_threshold_by_f1(scan)
    ax.axvline(best["threshold"], color="0.25", linestyle="--", linewidth=1.0)
    ax.set_title("EdgeGNN threshold scan")
    ax.legend(frameon=False, fontsize=9)

    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path
