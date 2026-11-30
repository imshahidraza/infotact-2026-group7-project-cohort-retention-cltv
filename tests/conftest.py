import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cohort_cltv.cleaning import build_orders, build_transactions, clean_events  # noqa: E402
from cohort_cltv.synthetic import generate_synthetic_events  # noqa: E402


@pytest.fixture(scope="session")
def small_raw_events() -> pd.DataFrame:
    """A small synthetic event log (same schema as the Kaggle file)."""
    return generate_synthetic_events(n_buyers=1500, n_browsers=2500, seed=3)


@pytest.fixture(scope="session")
def small_clean(small_raw_events):
    events, report = clean_events(small_raw_events)
    orders = build_orders(events)
    txn = build_transactions(orders)
    return events, report, orders, txn


def make_txn(rows):
    """rows: iterable of (user_id, 'YYYY-MM-DD', revenue) -> transactions frame."""
    df = pd.DataFrame(rows, columns=["user_id", "txn_date", "revenue"])
    df["txn_date"] = pd.to_datetime(df["txn_date"])
    df["n_orders"] = 1
    df["n_items"] = 1
    return df
