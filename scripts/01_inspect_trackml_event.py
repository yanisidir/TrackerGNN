#!/usr/bin/env python
"""Inspect the basic contents of one TrackML-style event."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from trackergnn.data.load_trackml import load_event  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect TrackML event CSV files.")
    parser.add_argument(
        "--event-prefix",
        default="data/raw/event000001000",
        help="Event path without suffix, for example data/raw/event000001000",
    )
    return parser.parse_args()


def print_coordinate_summary(hits) -> None:
    missing_columns = [column for column in ("x", "y", "z") if column not in hits.columns]
    if missing_columns:
        print(f"Cannot summarize hit coordinates; missing columns: {', '.join(missing_columns)}")
        return

    coordinates = hits[["x", "y", "z"]].copy()
    coordinates["r"] = (coordinates["x"] ** 2 + coordinates["y"] ** 2) ** 0.5

    print("\nBasic hit coordinate summary:")
    print(coordinates[["x", "y", "z", "r"]].describe().to_string())


def main() -> int:
    args = parse_args()
    event_prefix = Path(args.event_prefix)

    try:
        event = load_event(event_prefix)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        print(
            "Expected files like "
            f"{event_prefix}-hits.csv, {event_prefix}-particles.csv, "
            f"{event_prefix}-truth.csv, and {event_prefix}-cells.csv.",
            file=sys.stderr,
        )
        return 1

    hits = event["hits"]
    particles = event["particles"]
    truth = event["truth"]

    print(f"Event prefix: {event_prefix}")
    print(f"Number of hits: {len(hits)}")
    print(f"Number of particles: {len(particles)}")
    print(f"Number of truth rows: {len(truth)}")
    print(f"Hit columns: {', '.join(hits.columns)}")
    print(f"Truth columns: {', '.join(truth.columns)}")

    print_coordinate_summary(hits)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
