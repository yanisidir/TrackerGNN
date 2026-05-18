#!/usr/bin/env python
"""Scan EdgeGNN decision thresholds and choose a better F1 operating point."""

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

from trackergnn.evaluation.thresholds import (  # noqa: E402
    best_threshold_by_f1,
    plot_threshold_scan,
    save_threshold_scan,
    scan_thresholds,
    score_edge_gnn_test_edges,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimize the EdgeGNN decision threshold.")
    parser.add_argument(
        "--graph-path",
        default="data/processed/trackml_graph_event000001080.pt",
        help="Path to the saved TrackML PyG graph.",
    )
    parser.add_argument(
        "--checkpoint-path",
        default="models/edge_gnn_event000001080.pt",
        help="Path to the trained EdgeGNN checkpoint.",
    )
    parser.add_argument("--device", default=None, help="Torch device, for example cpu, cuda, or mps.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    graph_path = Path(args.graph_path)
    checkpoint_path = Path(args.checkpoint_path)
    if not graph_path.is_absolute():
        graph_path = REPO_ROOT / graph_path
    if not checkpoint_path.is_absolute():
        checkpoint_path = REPO_ROOT / checkpoint_path

    scan_csv_path = REPO_ROOT / "data/processed/edge_gnn_threshold_scan.csv"
    scan_plot_path = REPO_ROOT / "figures/edge_gnn_threshold_scan.png"

    try:
        y_true, y_score = score_edge_gnn_test_edges(
            graph_path=graph_path,
            checkpoint_path=checkpoint_path,
            device_name=args.device,
        )
        scan = scan_thresholds(y_true, y_score)
        save_threshold_scan(scan, scan_csv_path)
        plot_threshold_scan(scan, scan_plot_path)
        best = best_threshold_by_f1(scan)
    except (FileNotFoundError, ImportError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Best threshold: {best['threshold']:.2f}")
    print(f"Precision: {best['precision']:.4f}")
    print(f"Recall: {best['recall']:.4f}")
    print(f"F1: {best['f1']:.4f}")
    print(f"Predicted positives: {int(best['predicted_positive_edges'])}")
    print(f"Saved threshold scan: {scan_csv_path}")
    print(f"Saved threshold plot: {scan_plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
