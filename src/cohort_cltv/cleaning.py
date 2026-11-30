"""Week 1 - data cleaning and wrangling.

``clean_events`` turns the raw log into an analysis-ready event table and records how
many rows each rule removed. ``build_orders`` and ``build_transactions`` then reshape
the purchase events into the two tables the rest of the project works with.

Modelling conventions (see README for the reasoning):

* The log has one row per *event*, and a purchase event is one **line item** (no
  quantity or order id). A shopping **order** is therefore every purchase event that
  shares a ``user_session`` for one user.
* A **transaction** is a customer-day: all of one customer's orders on a calendar day
  are collapsed into one row. Cohorts, RFM and the BG/NBD model all use transactions.
* Revenue is the sum of ``price`` on purchase events (quantity assumed to be 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import EVENT_TYPES


@dataclass
class CleaningReport:
    """Row counts removed / flagged by each cleaning rule."""

    rows_in: int
    steps: list[tuple[str, int]] = field(default_factory=list)
    flags: list[tuple[str, int]] = field(default_factory=list)
    rows_out: int = 0

    def add(self, description: str, removed: int) -> None:
        self.steps.append((description, int(removed)))

    def flag(self, description: str, count: int) -> None:
        self.flags.append((description, int(count)))

    def to_frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self.steps, columns=["rule", "rows_removed"])
        df["pct_of_input"] = (df["rows_removed"] / max(self.rows_in, 1) * 100).round(3)
        return df

    def to_markdown(self) -> str:
        lines = [
            "| Cleaning rule | Rows removed | % of raw rows |",
            "|---|---:|---:|",
        ]
        for _, row in self.to_frame().iterrows():
            lines.append(f"| {row['rule']} | {row['rows_removed']:,} | {row['pct_of_input']:.3f}% |")
        lines.append(f"| **Rows in -> rows kept** | **{self.rows_in:,} -> {self.rows_out:,}** | |")
        if self.flags:
            lines += ["", "Flagged but kept:", ""]
            lines += [f"- {d}: {c:,}" for d, c in self.flags]
        return "\n".join(lines)


def clean_events(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean the raw event log. Returns ``(clean_events, report)``."""
    report = CleaningReport(rows_in=len(raw))
    df = raw.copy()

    # 1. timestamps -> naive UTC datetimes
    ts = pd.to_datetime(df["event_time"], utc=True, errors="coerce")
    bad_ts = ts.isna()
    report.add("Unparseable event_time", bad_ts.sum())
    df = df.loc[~bad_ts].copy()
    df["event_time"] = ts.loc[~bad_ts].dt.tz_localize(None).astype("datetime64[ns]")

    # 2. identifiers that every analysis needs
    missing_ids = df[["user_id", "product_id", "event_type"]].isna().any(axis=1)
    report.add("Missing user_id / product_id / event_type", missing_ids.sum())
    df = df.loc[~missing_ids].copy()
    df["user_id"] = df["user_id"].astype("int64")
    df["product_id"] = df["product_id"].astype("int64")

    # 3. event types
    df["event_type"] = df["event_type"].astype("string").str.strip().str.lower()
    unknown = ~df["event_type"].isin(EVENT_TYPES)
    report.add("Unknown event_type", unknown.sum())
    df = df.loc[~unknown].copy()

    # 4. exact duplicates (same event logged more than once)
    dup = df.duplicated(keep="first")
    report.add("Exact duplicate rows", dup.sum())
    df = df.loc[~dup].copy()

    # 5. prices
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    is_purchase = df["event_type"] == "purchase"
    bad_price = is_purchase & ~(df["price"] > 0)
    report.add("Purchases with missing, zero or negative price", bad_price.sum())
    df = df.loc[~bad_price].copy()
    df.loc[~(df["price"] > 0), "price"] = np.nan  # non-purchase rows: price unusable

    # 6. categorical tidy-up (kept, not dropped)
    for col in ("brand", "category_code"):
        df[col] = df[col].astype("string").str.strip().str.lower()
    report.flag("Rows with missing brand (set to 'unknown')", df["brand"].isna().sum())
    report.flag("Rows with missing category_code (set to 'unknown')", df["category_code"].isna().sum())
    df["brand"] = df["brand"].fillna("unknown")
    df["category_code"] = df["category_code"].fillna("unknown")
    parts = df["category_code"].str.split(".", n=2, expand=True).reindex(columns=[0, 1])  # codes may be dotless
    df["category_main"] = parts[0]
    df["category_sub"] = parts[1].astype("string").fillna("(none)")
    report.flag("Rows with missing user_session", df["user_session"].isna().sum())

    # 7. extreme purchase prices: flagged, not removed
    purchase_price = df.loc[df["event_type"] == "purchase", "price"]
    if len(purchase_price):
        lp = np.log(purchase_price)
        q1, q3 = lp.quantile([0.25, 0.75])
        fence = q3 + 3 * (q3 - q1)
        report.flag("Purchase lines above log-price Tukey fence (3 x IQR)", (lp > fence).sum())

    df = df.sort_values("event_time", kind="stable").reset_index(drop=True)
    report.rows_out = len(df)
    return df, report


def build_orders(events: pd.DataFrame) -> pd.DataFrame:
    """One row per order: ``user_id, order_time, revenue, n_items``.

    An order is the set of purchase events sharing a ``user_session``; when the session
    is missing the customer's calendar day stands in for it.
    """
    p = events.loc[events["event_type"] == "purchase", ["user_id", "user_session", "event_time", "price"]].copy()
    day_key = p["event_time"].dt.strftime("%Y-%m-%d")
    p["order_key"] = p["user_session"].astype("string").fillna("day-" + day_key)
    orders = (
        p.groupby(["user_id", "order_key"], sort=False)
        .agg(order_time=("event_time", "min"), revenue=("price", "sum"), n_items=("price", "size"))
        .reset_index()
        .drop(columns="order_key")
        .sort_values(["user_id", "order_time"], kind="stable")
        .reset_index(drop=True)
    )
    return orders


def build_transactions(orders: pd.DataFrame) -> pd.DataFrame:
    """Collapse orders to customer-days: ``user_id, txn_date, revenue, n_orders, n_items``."""
    o = orders.copy()
    o["txn_date"] = o["order_time"].dt.normalize()
    txn = (
        o.groupby(["user_id", "txn_date"], sort=True)
        .agg(revenue=("revenue", "sum"), n_orders=("revenue", "size"), n_items=("n_items", "sum"))
        .reset_index()
    )
    return txn
