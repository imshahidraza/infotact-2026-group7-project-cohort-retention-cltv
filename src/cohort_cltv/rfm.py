"""RFM segmentation (recency, frequency, monetary value).

Scoring is built to cope with the heavy ties in e-commerce data (most customers buy
once): recency and monetary value use quintile scores computed from the quantile edges
themselves (so tied values always get the same score), while frequency uses fixed,
interpretable levels. Segments are then assigned by explicit rules, so each customer
lands in exactly one segment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEGMENT_ORDER = [
    "Champions",
    "Loyal",
    "At Risk",
    "New Customers",
    "Need Attention",
    "Hibernating",
]

SEGMENT_DEFINITIONS = {
    "Champions": "Bought recently (R score 4-5) and have bought 3+ times",
    "Loyal": "Bought recently-ish (R score 3-5) and have bought 2+ times (not Champions)",
    "At Risk": "Bought 2+ times but not recently (R score 1-2)",
    "New Customers": "Single purchase, and recent (R score 4-5)",
    "Need Attention": "Single purchase, medium recency (R score 3)",
    "Hibernating": "Single purchase, long ago (R score 1-2)",
}


def _quintile_score(values: pd.Series, higher_is_better: bool) -> pd.Series:
    """1-5 score from the 20/40/60/80th percentiles; tied values share a score.

    ``score = 1 + (number of percentile edges strictly below the value)``, so every
    customer with the same value gets the same score (no arbitrary tie-breaking). For
    "lower is better" measures such as recency the values are negated first.
    """
    x = values.to_numpy(dtype=float)
    if not higher_is_better:
        x = -x
    edges = np.unique(np.quantile(x, [0.2, 0.4, 0.6, 0.8]))
    return pd.Series(np.searchsorted(edges, x, side="left") + 1, index=values.index).astype(int)


def _frequency_score(freq: pd.Series) -> pd.Series:
    bins = [0, 1, 2, 3, 5, np.inf]  # 1 | 2 | 3 | 4-5 | 6+
    return pd.cut(freq, bins=bins, labels=[1, 2, 3, 4, 5]).astype(int)


def assign_segment(r: int, f: int) -> str:
    if f >= 3 and r >= 4:
        return "Champions"
    if f >= 2 and r >= 3:
        return "Loyal"
    if f >= 2:
        return "At Risk"
    if r >= 4:
        return "New Customers"
    if r == 3:
        return "Need Attention"
    return "Hibernating"


def rfm_table(transactions: pd.DataFrame, snapshot: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per customer with R, F, M, scores and segment."""
    snapshot = snapshot if snapshot is not None else transactions["txn_date"].max() + pd.Timedelta(days=1)
    g = transactions.groupby("user_id")
    rfm = pd.DataFrame(
        {
            "recency_days": (snapshot - g["txn_date"].max()).dt.days,
            "frequency": g.size(),
            "monetary": g["revenue"].sum(),
        }
    )
    rfm["r_score"] = _quintile_score(rfm["recency_days"], higher_is_better=False)
    rfm["f_score"] = _frequency_score(rfm["frequency"])
    rfm["m_score"] = _quintile_score(rfm["monetary"], higher_is_better=True)
    rfm["segment"] = [assign_segment(r, f) for r, f in zip(rfm["r_score"], rfm["f_score"])]
    rfm["segment"] = pd.Categorical(rfm["segment"], categories=SEGMENT_ORDER, ordered=True)
    return rfm


def segment_summary(rfm: pd.DataFrame, extra: pd.DataFrame | None = None) -> pd.DataFrame:
    """Customers, revenue share and averages per segment (all segments listed)."""
    df = rfm.copy()
    if extra is not None:
        df = df.join(extra)
    agg = df.groupby("segment", observed=False).agg(
        customers=("monetary", "size"),
        revenue=("monetary", "sum"),
        avg_recency_days=("recency_days", "mean"),
        avg_orders=("frequency", "mean"),
        avg_revenue=("monetary", "mean"),
    )
    agg["pct_customers"] = agg["customers"] / agg["customers"].sum()
    agg["pct_revenue"] = agg["revenue"] / agg["revenue"].sum()
    return agg
