"""Reading the raw event log."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import REQUIRED_COLUMNS


def load_events(path: str | Path, nrows: int | None = None) -> pd.DataFrame:
    """Read the raw events file (``.csv``, ``.csv.gz`` or a single-file ``.zip``).

    Only validates the schema; all cleaning lives in :mod:`cohort_cltv.cleaning`.
    """
    path = Path(path)
    header = pd.read_csv(path, nrows=0)
    missing = [c for c in REQUIRED_COLUMNS if c not in header.columns]
    if missing:
        raise ValueError(
            f"{path.name} is missing expected column(s): {missing}. "
            f"Found: {list(header.columns)}. Expected the Kaggle "
            "'ecommerce-events-history-in-electronics-store' schema."
        )
    return pd.read_csv(
        path,
        usecols=REQUIRED_COLUMNS,
        nrows=nrows,
        dtype={
            "event_type": "string",
            "category_code": "string",
            "brand": "string",
            "user_session": "string",
            "event_time": "string",
        },
    )
