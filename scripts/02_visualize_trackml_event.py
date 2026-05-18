#!/usr/bin/env python
"""Visualize detector hits and truth trajectories for one TrackML event."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from trackergnn.evaluation.visualize_event import visualize_event  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize one TrackML event.")
    parser.add_argument(
        "--event-prefix",
        default="data/raw/event000001000",
        help="Event path without suffix, for example data/raw/event000001000",
    )
    parser.add_argument(
        "--max-particles",
        type=int,
        default=8,
        help="Maximum number of truth particles to overlay.",
    )
    parser.add_argument(
        "--min-hits",
        type=int,
        default=8,
        help="Minimum number of truth-linked hits required for a particle.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        summary = visualize_event(
            event_prefix=Path(args.event_prefix),
            output_dir=REPO_ROOT / "figures",
            max_particles=args.max_particles,
            min_hits=args.min_hits,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        print(
            "Expected TrackML files with suffixes "
            "-hits.csv, -particles.csv, -truth.csv, and -cells.csv.",
            file=sys.stderr,
        )
        return 1
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except ImportError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Number of plotted particles: {summary['plotted_particles']}")
    print(f"Total hits shown: {summary['total_hits']}")
    print(f"Saved x-y view: {summary['xy_path']}")
    print(f"Saved r-z view: {summary['rz_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
