#!/usr/bin/env python
"""Build a sparse TrackML graph for edge classification."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from trackergnn.graphs.build_graph import (  # noqa: E402
    build_trackml_graph,
    default_graph_path,
    graph_summary,
    save_graph,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build one sparse TrackML PyG graph.")
    parser.add_argument(
        "--event-prefix",
        default="data/raw/train_100_events/event000001080",
        help="Event path without suffix, for example data/raw/train_100_events/event000001080",
    )
    parser.add_argument("--max-hits", type=int, default=5000, help="Maximum number of selected hits.")
    parser.add_argument(
        "--min-particle-hits",
        type=int,
        default=6,
        help="Minimum truth-linked hits required for a non-noise particle.",
    )
    parser.add_argument(
        "--include-noise",
        action="store_true",
        help="Include hits with particle_id == 0 after selecting reconstructable particles.",
    )
    parser.add_argument("--max-dr", type=float, default=200.0, help="Maximum outward radial separation in mm.")
    parser.add_argument("--max-dphi", type=float, default=0.2, help="Maximum wrapped azimuth separation.")
    parser.add_argument("--max-dz", type=float, default=300.0, help="Maximum absolute z separation in mm.")
    parser.add_argument(
        "--max-neighbors",
        type=int,
        default=16,
        help="Maximum outgoing candidate edges per hit.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    event_prefix = Path(args.event_prefix)
    if not event_prefix.is_absolute():
        event_prefix = REPO_ROOT / event_prefix
    output_path = REPO_ROOT / default_graph_path(event_prefix)

    try:
        data = build_trackml_graph(
            event_prefix=event_prefix,
            max_hits=args.max_hits,
            min_particle_hits=args.min_particle_hits,
            include_noise=args.include_noise,
            max_dr=args.max_dr,
            max_dphi=args.max_dphi,
            max_dz=args.max_dz,
            max_neighbors=args.max_neighbors,
        )
        save_graph(data, output_path)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        print(
            "Expected TrackML files with suffixes "
            "-hits.csv, -particles.csv, -truth.csv, and -cells.csv.",
            file=sys.stderr,
        )
        return 1
    except (ImportError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    summary = graph_summary(data)
    print(f"Number of nodes: {summary['num_nodes']}")
    print(f"Number of edges: {summary['num_edges']}")
    print(f"Number of positive edges: {summary['positive_edges']}")
    print(f"Number of negative edges: {summary['negative_edges']}")
    print(f"Positive edge fraction: {summary['positive_fraction']:.6f}")
    print(f"Saved graph: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
