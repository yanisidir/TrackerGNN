"""Plotting helpers for TrackerGNN evaluation outputs."""

from __future__ import annotations

from pathlib import Path

from sklearn.metrics import precision_recall_curve, roc_curve


def _get_pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required to save evaluation plots. "
            "Install the TrackerGNN environment before running this script."
        ) from exc
    return plt


def plot_edge_roc(
    results,
    output_path: str | Path,
    title: str = "TrackML edge baseline ROC",
) -> Path:
    """Save ROC curves for edge-classification baseline results."""
    plt = _get_pyplot()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.5, 5.5), constrained_layout=True)
    for result in results:
        fpr, tpr, _ = roc_curve(result.y_test, result.y_score)
        ax.plot(fpr, tpr, linewidth=1.8, label=f"{result.name} (AUC={result.metrics['roc_auc']:.3f})")

    ax.plot([0, 1], [0, 1], color="0.6", linestyle="--", linewidth=1.0, label="Random")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.grid(True, color="0.9", linewidth=0.8)
    ax.tick_params(direction="in", top=True, right=True)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_edge_precision_recall(
    results,
    output_path: str | Path,
    title: str = "TrackML edge baseline precision-recall",
) -> Path:
    """Save precision-recall curves for edge-classification baseline results."""
    plt = _get_pyplot()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.5, 5.5), constrained_layout=True)
    for result in results:
        precision, recall, _ = precision_recall_curve(result.y_test, result.y_score)
        label = f"{result.name} (AP={result.metrics['average_precision']:.3f})"
        ax.plot(recall, precision, linewidth=1.8, label=label)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.grid(True, color="0.9", linewidth=0.8)
    ax.tick_params(direction="in", top=True, right=True)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path
