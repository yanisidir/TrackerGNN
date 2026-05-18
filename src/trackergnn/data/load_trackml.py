"""Utilities for loading TrackML-style event CSV files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


EVENT_FILE_SUFFIXES = {
    "hits": "-hits.csv",
    "particles": "-particles.csv",
    "truth": "-truth.csv",
    "cells": "-cells.csv",
}


def _load_csv(path: str | Path, table_name: str) -> pd.DataFrame:
    """Load one TrackML CSV table with a clear missing-file error."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing TrackML {table_name} file: {csv_path}")
    return pd.read_csv(csv_path)


def load_hits(path: str | Path) -> pd.DataFrame:
    """Load an event hits CSV file."""
    return _load_csv(path, "hits")


def load_particles(path: str | Path) -> pd.DataFrame:
    """Load an event particles CSV file."""
    return _load_csv(path, "particles")


def load_truth(path: str | Path) -> pd.DataFrame:
    """Load an event truth CSV file."""
    return _load_csv(path, "truth")


def load_cells(path: str | Path) -> pd.DataFrame:
    """Load an event cells CSV file."""
    return _load_csv(path, "cells")


def event_file_path(event_prefix: str | Path, table_name: str) -> Path:
    """Return the expected CSV path for one table in a TrackML event."""
    try:
        suffix = EVENT_FILE_SUFFIXES[table_name]
    except KeyError as exc:
        valid_names = ", ".join(sorted(EVENT_FILE_SUFFIXES))
        raise ValueError(f"Unknown TrackML table '{table_name}'. Expected one of: {valid_names}") from exc
    return Path(f"{event_prefix}{suffix}")


def load_event(event_prefix: str | Path) -> dict[str, pd.DataFrame]:
    """Load hits, particles, truth, and cells tables for one TrackML event.

    Parameters
    ----------
    event_prefix:
        Event path without the TrackML table suffix. For example,
        ``data/raw/event000001000``.
    """
    return {
        "hits": load_hits(event_file_path(event_prefix, "hits")),
        "particles": load_particles(event_file_path(event_prefix, "particles")),
        "truth": load_truth(event_file_path(event_prefix, "truth")),
        "cells": load_cells(event_file_path(event_prefix, "cells")),
    }
