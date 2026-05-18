"""Classical ML baselines for TrackML edge classification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from trackergnn.physics.edge_features import extract_edge_features


@dataclass
class BaselineResult:
    """Evaluation result for one classical edge classifier."""

    name: str
    estimator: object
    metrics: dict[str, float]
    y_test: np.ndarray
    y_score: np.ndarray
    y_pred: np.ndarray


def load_graph(graph_path: str | Path):
    """Load a saved PyTorch Geometric graph object."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError("torch is required to load a saved graph file.") from exc

    graph_path = Path(graph_path)
    if not graph_path.exists():
        raise FileNotFoundError(f"Missing graph file: {graph_path}")

    try:
        return torch.load(graph_path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(graph_path, map_location="cpu")


def build_baseline_models(random_state: int = 42) -> dict[str, object]:
    """Return the first set of classical edge-classification baselines."""
    return {
        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=random_state,
            ),
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingClassifier(random_state=random_state),
    }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Compute edge-classification metrics, including imbalance-aware scores."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "average_precision": average_precision_score(y_true, y_score),
    }


def _positive_scores(estimator, features: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(features)[:, 1]
    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(features)
    return estimator.predict(features)


def train_edge_baselines(
    graph_path: str | Path,
    test_size: float = 0.3,
    random_state: int = 42,
) -> list[BaselineResult]:
    """Load a graph, split edges, train baselines, and evaluate them."""
    data = load_graph(graph_path)
    features, labels = extract_edge_features(data)

    class_values, class_counts = np.unique(labels, return_counts=True)
    if len(class_values) != 2:
        raise ValueError("edge labels must contain both positive and negative classes")

    stratify = labels if class_counts.min() >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    results: list[BaselineResult] = []
    for name, estimator in build_baseline_models(random_state=random_state).items():
        estimator.fit(x_train, y_train)
        y_pred = estimator.predict(x_test)
        y_score = _positive_scores(estimator, x_test)
        results.append(
            BaselineResult(
                name=name,
                estimator=estimator,
                metrics=compute_metrics(y_test, y_pred, y_score),
                y_test=y_test,
                y_score=y_score,
                y_pred=y_pred,
            )
        )

    return results


def format_summary_table(results: list[BaselineResult]) -> str:
    """Format a compact text summary table for CLI output."""
    columns = [
        ("Model", "name"),
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1", "f1"),
        ("ROC AUC", "roc_auc"),
        ("Avg Precision", "average_precision"),
    ]

    rows = []
    for result in results:
        row = [result.name]
        row.extend(f"{result.metrics[key]:.4f}" for _, key in columns[1:])
        rows.append(row)

    widths = [
        max(len(header), *(len(row[index]) for row in rows))
        for index, (header, _) in enumerate(columns)
    ]

    header = "  ".join(header.ljust(widths[index]) for index, (header, _) in enumerate(columns))
    divider = "  ".join("-" * width for width in widths)
    body = "\n".join(
        "  ".join(value.ljust(widths[index]) for index, value in enumerate(row))
        for row in rows
    )
    return f"{header}\n{divider}\n{body}"
