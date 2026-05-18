#!/usr/bin/env python
"""Train classical edge-classification baselines on a saved TrackML graph."""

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
from trackergnn.training.baseline_edges import format_summary_table, train_edge_baselines  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train baseline classifiers for TrackML graph edges.")
    parser.add_argument(
        "--graph-path",
        default="data/processed/trackml_graph_event000001080.pt",
        help="Path to a saved PyTorch Geometric graph.",
    )
    parser.add_argument("--test-size", type=float, default=0.3, help="Fraction of edges used for testing.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for splitting and models.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    graph_path = Path(args.graph_path)
    if not graph_path.is_absolute():
        graph_path = REPO_ROOT / graph_path

    try:
        results = train_edge_baselines(
            graph_path=graph_path,
            test_size=args.test_size,
            random_state=args.random_state,
        )
        roc_path = plot_edge_roc(results, REPO_ROOT / "figures/baseline_edge_roc.png")
        pr_path = plot_edge_precision_recall(results, REPO_ROOT / "figures/baseline_edge_pr.png")
    except (FileNotFoundError, ImportError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("Baseline edge-classifier results")
    print(format_summary_table(results))
    print(f"Saved ROC plot: {roc_path}")
    print(f"Saved precision-recall plot: {pr_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
