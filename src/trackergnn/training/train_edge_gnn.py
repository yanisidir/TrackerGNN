"""Training utilities for the first TrackML edge-classification GNN."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from trackergnn.models.edge_gnn import EdgeGNN
from trackergnn.physics.edge_features import EDGE_FEATURE_NAMES, extract_edge_features
from trackergnn.training.baseline_edges import load_graph


EDGE_FEATURE_SCALES = np.array(
    [
        1000.0,  # dr
        1.0,  # abs(dphi)
        1000.0,  # dz
        1000.0,  # distance_3d
        1000.0,  # r_inner
        1000.0,  # r_outer
        1000.0,  # z_inner
        1000.0,  # z_outer
    ],
    dtype=np.float32,
)


@dataclass
class EdgeGNNResult:
    """Evaluation result for plotting and reporting."""

    name: str
    metrics: dict[str, float]
    y_test: np.ndarray
    y_score: np.ndarray
    y_pred: np.ndarray


def set_seed(seed: int) -> None:
    """Set the random seeds used by this small training script."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def add_edge_split_masks(
    data,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    random_state: int = 42,
):
    """Attach boolean train, validation, and test masks over graph edges."""
    if val_fraction <= 0 or test_fraction <= 0 or val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction and test_fraction must be positive and sum to less than 1")

    labels = data.edge_y.detach().cpu().numpy().astype(np.int64)
    edge_indices = np.arange(labels.shape[0])
    class_values, class_counts = np.unique(labels, return_counts=True)
    if len(class_values) != 2:
        raise ValueError("edge_y must contain both positive and negative classes")

    stratify = labels if class_counts.min() >= 2 else None
    train_indices, temp_indices = train_test_split(
        edge_indices,
        test_size=val_fraction + test_fraction,
        random_state=random_state,
        stratify=stratify,
    )

    temp_labels = labels[temp_indices]
    temp_stratify = temp_labels if np.unique(temp_labels, return_counts=True)[1].min() >= 2 else None
    relative_test_fraction = test_fraction / (val_fraction + test_fraction)
    val_indices, test_indices = train_test_split(
        temp_indices,
        test_size=relative_test_fraction,
        random_state=random_state,
        stratify=temp_stratify,
    )

    train_mask = torch.zeros(labels.shape[0], dtype=torch.bool)
    val_mask = torch.zeros(labels.shape[0], dtype=torch.bool)
    test_mask = torch.zeros(labels.shape[0], dtype=torch.bool)
    train_mask[torch.as_tensor(train_indices, dtype=torch.long)] = True
    val_mask[torch.as_tensor(val_indices, dtype=torch.long)] = True
    test_mask[torch.as_tensor(test_indices, dtype=torch.long)] = True

    data.edge_train_mask = train_mask
    data.edge_val_mask = val_mask
    data.edge_test_mask = test_mask
    return data


def compute_binary_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute binary edge-classification metrics from predicted probabilities."""
    y_pred = (y_score >= threshold).astype(np.int64)
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "average_precision": average_precision_score(y_true, y_score),
    }
    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = roc_auc_score(y_true, y_score)
    else:
        metrics["roc_auc"] = float("nan")
    return metrics


def add_normalized_edge_features(data):
    """Attach normalized geometric edge features aligned with `data.edge_index`."""
    edge_features, _ = extract_edge_features(data)
    normalized_features = edge_features / EDGE_FEATURE_SCALES
    data.edge_features = torch.as_tensor(normalized_features, dtype=torch.float32)
    data.edge_feature_names = EDGE_FEATURE_NAMES
    return data


@torch.no_grad()
def evaluate_edge_gnn(model: EdgeGNN, data, mask: torch.Tensor, device: torch.device) -> EdgeGNNResult:
    """Evaluate the edge GNN on one edge mask."""
    model.eval()
    data = data.to(device)
    mask = mask.to(device)

    edge_label_index = data.edge_index[:, mask]
    edge_features = data.edge_features[mask] if model.edge_feature_dim else None
    logits = model(data.x, data.edge_index, edge_label_index, edge_features=edge_features)
    probabilities = torch.sigmoid(logits).detach().cpu().numpy()
    y_true = data.edge_y[mask].detach().cpu().numpy().astype(np.int64)
    y_pred = (probabilities >= 0.5).astype(np.int64)
    metrics = compute_binary_metrics(y_true, probabilities)

    return EdgeGNNResult(
        name="EdgeGNN",
        metrics=metrics,
        y_test=y_true,
        y_score=probabilities,
        y_pred=y_pred,
    )


def _positive_class_weight(labels: torch.Tensor) -> torch.Tensor:
    positives = labels.sum()
    negatives = labels.numel() - positives
    if positives <= 0:
        raise ValueError("training labels contain no positive edges")
    return negatives / positives


def _sample_balanced_training_edges(data, negative_ratio: float) -> torch.Tensor:
    """Sample all positive train edges plus a multiple of negative train edges."""
    if negative_ratio <= 0:
        raise ValueError("negative_ratio must be positive")

    train_indices = torch.where(data.edge_train_mask)[0]
    train_labels = data.edge_y[train_indices]
    positive_indices = train_indices[train_labels == 1]
    negative_indices = train_indices[train_labels == 0]

    if positive_indices.numel() == 0:
        raise ValueError("training split contains no positive edges")
    if negative_indices.numel() == 0:
        raise ValueError("training split contains no negative edges")

    negative_count = int(round(float(negative_ratio) * positive_indices.numel()))
    negative_count = max(1, min(negative_count, negative_indices.numel()))
    sampled_negative_indices = negative_indices[
        torch.randperm(negative_indices.numel(), device=negative_indices.device)[:negative_count]
    ]

    epoch_indices = torch.cat([positive_indices, sampled_negative_indices])
    return epoch_indices[torch.randperm(epoch_indices.numel(), device=epoch_indices.device)]


def train_edge_gnn(
    graph_path: str | Path,
    epochs: int = 30,
    hidden_channels: int = 64,
    num_layers: int = 2,
    dropout: float = 0.1,
    learning_rate: float = 1.0e-3,
    weight_decay: float = 1.0e-4,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    random_state: int = 42,
    device_name: str | None = None,
    use_edge_features: bool = False,
    negative_ratio: float | None = None,
) -> tuple[EdgeGNN, object, list[dict[str, float]], EdgeGNNResult]:
    """Train an edge GNN and return the trained model, graph, history, and test result."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if negative_ratio is not None and negative_ratio <= 0:
        raise ValueError("negative_ratio must be positive when provided")

    set_seed(random_state)
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))

    data = load_graph(graph_path)
    if use_edge_features:
        data = add_normalized_edge_features(data)
    data = add_edge_split_masks(
        data,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        random_state=random_state,
    )
    data.split_config = {
        "val_fraction": val_fraction,
        "test_fraction": test_fraction,
        "random_state": random_state,
    }
    data.training_config = {
        "use_edge_features": use_edge_features,
        "negative_ratio": negative_ratio,
    }
    data = data.to(device)

    model = EdgeGNN(
        in_channels=data.x.shape[1],
        hidden_channels=hidden_channels,
        num_layers=num_layers,
        dropout=dropout,
        edge_feature_dim=data.edge_features.shape[1] if use_edge_features else 0,
    ).to(device)

    full_train_indices = torch.where(data.edge_train_mask)[0]
    full_train_labels = data.edge_y[full_train_indices].float()
    if negative_ratio is None:
        pos_weight = _positive_class_weight(full_train_labels)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        if negative_ratio is None:
            epoch_train_indices = full_train_indices
        else:
            epoch_train_indices = _sample_balanced_training_edges(data, negative_ratio)

        train_labels = data.edge_y[epoch_train_indices].float()
        train_edge_index = data.edge_index[:, epoch_train_indices]
        train_edge_features = data.edge_features[epoch_train_indices] if use_edge_features else None

        model.train()
        optimizer.zero_grad()
        logits = model(data.x, data.edge_index, train_edge_index, edge_features=train_edge_features)
        loss = criterion(logits, train_labels)
        loss.backward()
        optimizer.step()

        val_result = evaluate_edge_gnn(model, data, data.edge_val_mask, device)
        epoch_record = {
            "epoch": epoch,
            "train_loss": float(loss.item()),
            "val_precision": val_result.metrics["precision"],
            "val_recall": val_result.metrics["recall"],
            "val_f1": val_result.metrics["f1"],
            "val_average_precision": val_result.metrics["average_precision"],
            "train_edges": int(epoch_train_indices.numel()),
            "train_positive_edges": int(train_labels.sum().item()),
            "train_negative_edges": int(epoch_train_indices.numel() - train_labels.sum().item()),
        }
        history.append(epoch_record)
        print(
            f"Epoch {epoch:03d} | "
            f"train loss {epoch_record['train_loss']:.4f} | "
            f"val precision {epoch_record['val_precision']:.4f} | "
            f"val recall {epoch_record['val_recall']:.4f} | "
            f"val F1 {epoch_record['val_f1']:.4f} | "
            f"val AP {epoch_record['val_average_precision']:.4f}",
            flush=True,
        )

    test_result = evaluate_edge_gnn(model, data, data.edge_test_mask, device)
    return model, data, history, test_result


def save_edge_gnn_checkpoint(
    model: EdgeGNN,
    data,
    history: list[dict[str, float]],
    test_result: EdgeGNNResult,
    output_path: str | Path,
) -> Path:
    """Save the trained model weights and run metadata."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "in_channels": int(model.in_channels),
            "hidden_channels": int(model.hidden_channels),
            "num_layers": int(model.num_layers),
            "dropout": float(model.dropout),
            "edge_feature_dim": int(model.edge_feature_dim),
        },
        "history": history,
        "test_metrics": test_result.metrics,
        "use_edge_features": bool(model.edge_feature_dim),
    }
    if model.edge_feature_dim:
        checkpoint["edge_feature_names"] = list(EDGE_FEATURE_NAMES)
        checkpoint["edge_feature_scales"] = EDGE_FEATURE_SCALES.tolist()
    if hasattr(data, "split_config"):
        checkpoint["split_config"] = data.split_config
    if hasattr(data, "training_config"):
        checkpoint["training_config"] = data.training_config
        checkpoint["negative_ratio"] = data.training_config.get("negative_ratio")
    if all(hasattr(data, mask_name) for mask_name in ("edge_train_mask", "edge_val_mask", "edge_test_mask")):
        checkpoint["edge_train_mask"] = data.edge_train_mask.detach().cpu()
        checkpoint["edge_val_mask"] = data.edge_val_mask.detach().cpu()
        checkpoint["edge_test_mask"] = data.edge_test_mask.detach().cpu()

    torch.save(checkpoint, output_path)
    return output_path


def format_test_metrics(result: EdgeGNNResult) -> str:
    """Format final test metrics for CLI output."""
    metrics = result.metrics
    return "\n".join(
        [
            "Final test metrics",
            f"Accuracy: {metrics['accuracy']:.4f}",
            f"Precision: {metrics['precision']:.4f}",
            f"Recall: {metrics['recall']:.4f}",
            f"F1: {metrics['f1']:.4f}",
            f"ROC AUC: {metrics['roc_auc']:.4f}",
            f"Average precision: {metrics['average_precision']:.4f}",
        ]
    )
