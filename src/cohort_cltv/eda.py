"""Exploratory summaries used by the notebooks, charts and insights."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .cohorts import month_coverage


def event_overview(events: pd.DataFrame) -> dict:
    return {
        "events": int(len(events)),
        "users": int(events["user_id"].nunique()),
        "products": int(events["product_id"].nunique()),
        "start": events["event_time"].min(),
        "end": events["event_time"].max(),
        "by_type": events["event_type"].value_counts().to_dict(),
    }


def funnel(events: pd.DataFrame) -> pd.DataFrame:
    """User-level funnel with *nested* stages: viewed -> also added to cart -> also purchased."""
    viewed = set(events.loc[events["event_type"] == "view", "user_id"])
    carted = viewed & set(events.loc[events["event_type"] == "cart", "user_id"])
    bought = carted & set(events.loc[events["event_type"] == "purchase", "user_id"])
    df = pd.DataFrame(
        {"stage": ["Viewed a product", "...and added to cart", "...and purchased"], "users": [len(viewed), len(carted), len(bought)]}
    )
    df["pct_of_viewers"] = df["users"] / max(df["users"].iloc[0], 1)
    df["step_conversion"] = df["users"] / df["users"].shift(1)
    return df


def cart_abandonment(events: pd.DataFrame) -> dict:
    """Session-level: of sessions that added something to the cart, how many never purchased?"""
    e = events.dropna(subset=["user_session"])
    carts = set(e.loc[e["event_type"] == "cart", "user_session"])
    buys = set(e.loc[e["event_type"] == "purchase", "user_session"])
    n = len(carts)
    return {
        "cart_sessions": n,
        "cart_sessions_with_purchase": len(carts & buys),
        "abandonment_rate": float(1 - len(carts & buys) / n) if n else np.nan,
    }


def monthly_summary(transactions: pd.DataFrame, data_start: pd.Timestamp, data_end: pd.Timestamp) -> pd.DataFrame:
    """Revenue and active customers per month, split into new vs returning customers."""
    t = transactions.copy()
    t["month"] = t["txn_date"].dt.to_period("M")
    first_month = t.groupby("user_id")["month"].transform("min")
    t["kind"] = np.where(t["month"] == first_month, "new", "returning")
    rev = t.pivot_table(index="month", columns="kind", values="revenue", aggfunc="sum", fill_value=0.0)
    cust = t.groupby(["month", "kind"])["user_id"].nunique().unstack(fill_value=0)
    for frame in (rev, cust):
        for col in ("new", "returning"):
            if col not in frame:
                frame[col] = 0
    cov = month_coverage(data_start, data_end).set_index("month")
    out = pd.DataFrame(
        {
            "revenue_new": rev["new"],
            "revenue_returning": rev["returning"],
            "customers_new": cust["new"],
            "customers_returning": cust["returning"],
        }
    ).reindex(cov.index, fill_value=0)
    out["revenue"] = out["revenue_new"] + out["revenue_returning"]
    out["complete"] = cov["complete"]
    out["pct_revenue_returning"] = out["revenue_returning"] / out["revenue"].replace(0, np.nan)
    return out


def top_categories(events: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Top ``n`` product categories by purchase revenue."""
    p = events[events["event_type"] == "purchase"]
    g = p.groupby("category_code").agg(revenue=("price", "sum"), items=("price", "size"))
    g["pct_revenue"] = g["revenue"] / g["revenue"].sum()
    return g.sort_values("revenue", ascending=False).head(n)


def top_brands(events: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    p = events[events["event_type"] == "purchase"]
    g = p.groupby("brand").agg(revenue=("price", "sum"), items=("price", "size"))
    g["pct_revenue"] = g["revenue"] / g["revenue"].sum()
    return g.sort_values("revenue", ascending=False).head(n)
