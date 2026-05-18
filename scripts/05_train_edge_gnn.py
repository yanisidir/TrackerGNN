#!/usr/bin/env python
"""Train the first PyTorch Geometric edge GNN on one TrackML graph."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/trackergnn-matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/trackergnn-cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from trackergnn.evaluation.plots import plot_edge_precision_recall, plot_edge_roc  # noqa: E402
from trackergnn.training.train_edge_gnn import (  # noqa: E402
    format_test_metrics,
    save_edge_gnn_checkpoint,
    train_edge_gnn,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a simple GNN edge classifier.")
    parser.add_argument(
        "--graph-path",
        default="data/processed/trackml_graph_event000001080.pt",
        help="Path to a saved PyTorch Geometric graph.",
    )
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs.")
    parser.add_argument("--hidden-channels", type=int, default=64, help="Node embedding width.")
    parser.add_argument("--num-layers", type=int, default=2, help="Number of SAGEConv layers.")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout probability.")
    parser.add_argument("--learning-rate", type=float, default=1.0e-3, help="AdamW learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1.0e-4, help="AdamW weight decay.")
    parser.add_argument("--val-fraction", type=float, default=0.15, help="Fraction of edges for validation.")
    parser.add_argument("--test-fraction", type=float, default=0.15, help="Fraction of edges for testing.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", default=None, help="Torch device, for example cpu, cuda, or mps.")
    parser.add_argument(
        "--use-edge-features",
        action="store_true",
        help="Concatenate normalized geometric edge features into the edge classifier MLP.",
    )
    parser.add_argument(
        "--negative-ratio",
        type=float,
        default=None,
        help="Use all positive train edges and this many sampled negative train edges per positive edge.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    graph_path = Path(args.graph_path)
    if not graph_path.is_absolute():
        graph_path = REPO_ROOT / graph_path

    if args.negative_ratio is not None:
        checkpoint_path = REPO_ROOT / "models/edge_gnn_balanced_event000001080.pt"
        roc_output_path = REPO_ROOT / "figures/edge_gnn_balanced_roc.png"
        pr_output_path = REPO_ROOT / "figures/edge_gnn_balanced_pr.png"
        plot_title_prefix = "TrackML balanced edge GNN"
        if args.use_edge_features:
            plot_title_prefix = "TrackML balanced edge GNN with edge features"
    elif args.use_edge_features:
        checkpoint_path = REPO_ROOT / "models/edge_gnn_with_edge_features_event000001080.pt"
        roc_output_path = REPO_ROOT / "figures/edge_gnn_with_edge_features_roc.png"
        pr_output_path = REPO_ROOT / "figures/edge_gnn_with_edge_features_pr.png"
        plot_title_prefix = "TrackML edge GNN with edge features"
    else:
        checkpoint_path = REPO_ROOT / "models/edge_gnn_event000001080.pt"
        roc_output_path = REPO_ROOT / "figures/edge_gnn_roc.png"
        pr_output_path = REPO_ROOT / "figures/edge_gnn_pr.png"
        plot_title_prefix = "TrackML edge GNN"

    try:
        model, data, history, test_result = train_edge_gnn(
            graph_path=graph_path,
            epochs=args.epochs,
            hidden_channels=args.hidden_channels,
            num_layers=args.num_layers,
            dropout=args.dropout,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction,
            random_state=args.random_state,
            device_name=args.device,
            use_edge_features=args.use_edge_features,
            negative_ratio=args.negative_ratio,
        )
        roc_path = plot_edge_roc(
            [test_result],
            roc_output_path,
            title=f"{plot_title_prefix} ROC",
        )
        pr_path = plot_edge_precision_recall(
            [test_result],
            pr_output_path,
            title=f"{plot_title_prefix} precision-recall",
        )
        save_path = save_edge_gnn_checkpoint(model, data, history, test_result, checkpoint_path)
    except (FileNotFoundError, ImportError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(format_test_metrics(test_result))
    print("Reference comparison")
    print("Random Forest F1: 0.9737")
    print("Random Forest AP: 0.9959")
    print("Previous GNN F1: 0.1286")
    print("Previous GNN AP: 0.0682")
    print(f"Current GNN F1: {test_result.metrics['f1']:.4f}")
    print(f"Current GNN AP: {test_result.metrics['average_precision']:.4f}")
    print(f"Saved ROC plot: {roc_path}")
    print(f"Saved precision-recall plot: {pr_path}")
    print(f"Saved model checkpoint: {save_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
