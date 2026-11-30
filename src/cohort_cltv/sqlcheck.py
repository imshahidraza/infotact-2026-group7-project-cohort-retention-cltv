"""Run the SQL versions of the analyses on an in-memory SQLite database.

Used both as a demonstration of the SQL half of the tech stack and as an independent
cross-check: the SQL cohort matrix must equal the pandas one.
"""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from .config import SQL_DIR
from .cohorts import CohortResult


def _connect(transactions: pd.DataFrame) -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    tx = transactions[["user_id", "txn_date", "revenue"]].copy()
    tx["txn_date"] = tx["txn_date"].dt.strftime("%Y-%m-%d")
    tx.to_sql("transactions", con, index=False)
    return con


def sql_cohort_retention(transactions: pd.DataFrame, last_complete_month: pd.Period) -> pd.DataFrame:
    """Execute ``sql/cohort_retention.sql`` and return its result."""
    query = (SQL_DIR / "cohort_retention.sql").read_text()
    con = _connect(transactions)
    try:
        return pd.read_sql_query(query, con, params={"last_complete_month": str(last_complete_month)})
    finally:
        con.close()


def sql_spend_deciles(transactions: pd.DataFrame) -> pd.DataFrame:
    """Execute ``sql/customer_value.sql`` and return its result."""
    query = (SQL_DIR / "customer_value.sql").read_text()
    con = _connect(transactions)
    try:
        return pd.read_sql_query(query, con)
    finally:
        con.close()


def compare_sql_with_pandas(transactions: pd.DataFrame, res: CohortResult) -> dict:
    """Return a dict describing whether the SQL and pandas cohort matrices agree."""
    sql = sql_cohort_retention(transactions, res.last_complete_month)
    pivot = sql.pivot(index="cohort_month", columns="month_index", values="active_customers")
    pivot.index = pd.PeriodIndex(pivot.index, freq="M")
    pandas_counts = res.counts.reindex(index=pivot.index, columns=pivot.columns)
    observed = pandas_counts.notna()
    diff = (pivot.where(observed) - pandas_counts.where(observed)).abs()
    rev_sql = sql.pivot(index="cohort_month", columns="month_index", values="revenue")
    rev_sql.index = pd.PeriodIndex(rev_sql.index, freq="M")
    rev_pd = res.revenue.reindex(index=rev_sql.index, columns=rev_sql.columns)
    rev_diff = (rev_sql.where(observed) - rev_pd.where(observed)).abs()
    return {
        "cells_compared": int(observed.to_numpy().sum()),
        "max_abs_customer_diff": float(np.nanmax(diff.to_numpy())),
        "max_abs_revenue_diff": float(np.nanmax(rev_diff.to_numpy())),
        "match": bool(np.nanmax(diff.to_numpy()) == 0 and np.nanmax(rev_diff.to_numpy()) < 0.01),
        "sql_result": sql,
    }
