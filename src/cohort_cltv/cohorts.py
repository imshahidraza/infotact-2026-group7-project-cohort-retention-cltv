"""Week 2 - cohort retention matrix.

Definitions
-----------
* **Customer**: a user with at least one purchase in the data.
* **Cohort**: the calendar month of a customer's first purchase in the data.
* **Month index k**: whole months since the cohort month (k = 0 is the acquisition month).
* **Retained in month k**: the customer made at least one purchase in month ``cohort + k``.
  Retention is therefore "came back to buy in that month", not "has not churned" - a
  customer who skips month 2 and returns in month 3 counts as retained only in month 3.

Partial months
--------------
An incomplete month would understate activity, so months the dataset covers by less than
``min_coverage`` of their days are handled explicitly:

* a partial **last** month is excluded from the matrix (and customers first seen in it do
  not form a cohort);
* a partial **first** month is kept but flagged ``left_censored``: its "new" customers
  may really be returning customers whose earlier purchases pre-date the file.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class CohortResult:
    counts: pd.DataFrame  # cohort x month index -> active customers
    retention: pd.DataFrame  # same shape, share of cohort size (0-1)
    revenue: pd.DataFrame  # cohort x month index -> revenue
    cum_revenue_per_customer: pd.DataFrame  # cumulative revenue / cohort size
    sizes: pd.Series  # cohort -> customers
    coverage: pd.DataFrame  # month coverage table
    left_censored: list[pd.Period]
    excluded_months: list[pd.Period]
    customer_cohort: pd.Series  # user_id -> cohort Period

    @property
    def last_complete_month(self) -> pd.Period:
        return self.coverage.loc[self.coverage["complete"], "month"].max()

    def pooled_retention(self) -> pd.Series:
        """Size-weighted retention at each month index (only cohorts observed at k)."""
        observed = self.counts.notna()
        num = self.counts.where(observed).sum()
        den = observed.mul(self.sizes, axis=0).sum()
        return (num / den).rename("pooled_retention")


def month_coverage(start: pd.Timestamp, end: pd.Timestamp, min_coverage: float = 0.95) -> pd.DataFrame:
    """Share of each calendar month's days that lies inside ``[start, end]``."""
    start_d, end_d = start.normalize(), end.normalize()
    rows = []
    for m in pd.period_range(start_d.to_period("M"), end_d.to_period("M"), freq="M"):
        m_start, m_end = m.start_time.normalize(), m.end_time.normalize()
        lo, hi = max(m_start, start_d), min(m_end, end_d)
        covered = (hi - lo).days + 1
        total = m.days_in_month
        rows.append((m, covered, total, covered / total))
    cov = pd.DataFrame(rows, columns=["month", "days_covered", "days_in_month", "coverage"])
    cov["complete"] = cov["coverage"] >= min_coverage
    return cov


def _month_index(month: pd.Series, cohort: pd.Series) -> pd.Series:
    """Whole months between two Period[M] series."""
    return (month.dt.year - cohort.dt.year) * 12 + (month.dt.month - cohort.dt.month)


def cohort_analysis(
    transactions: pd.DataFrame,
    data_start: pd.Timestamp | None = None,
    data_end: pd.Timestamp | None = None,
    min_coverage: float = 0.95,
) -> CohortResult:
    """Build the cohort matrices from a transactions table."""
    txn = transactions[["user_id", "txn_date", "revenue"]].copy()
    data_start = data_start if data_start is not None else txn["txn_date"].min()
    data_end = data_end if data_end is not None else txn["txn_date"].max()
    cov = month_coverage(data_start, data_end, min_coverage)

    txn["month"] = txn["txn_date"].dt.to_period("M")
    first = txn.groupby("user_id")["month"].min().rename("cohort")

    if not cov["complete"].any():
        raise ValueError(
            "The data does not cover any calendar month completely; cohort retention needs "
            "at least one full month."
        )
    complete = set(cov.loc[cov["complete"], "month"])
    first_complete = cov.loc[cov["complete"], "month"].min()
    excluded = [m for m in cov["month"] if m not in complete and m > first_complete]
    left_censored = [m for m in cov["month"] if m not in complete and m < first_complete]
    # first partial month: users first seen there are kept as a flagged cohort
    keep_months = complete | set(left_censored)
    first_in_scope = first[first.isin(keep_months)]

    txn = txn[txn["user_id"].isin(first_in_scope.index) & txn["month"].isin(keep_months)]
    txn = txn.join(first_in_scope, on="user_id")
    txn["k"] = _month_index(txn["month"], txn["cohort"])

    active = (
        txn.groupby(["cohort", "k"])
        .agg(active=("user_id", "nunique"), revenue=("revenue", "sum"))
        .reset_index()
    )
    sizes = first_in_scope.value_counts().sort_index().rename("cohort_size")
    sizes.index.name = "cohort"

    last_month = max(keep_months)
    max_k = (last_month.year - min(keep_months).year) * 12 + (last_month.month - min(keep_months).month)
    cohorts = list(sizes.index)
    counts = (
        active.pivot(index="cohort", columns="k", values="active")
        .reindex(index=cohorts, columns=range(max_k + 1))
        .fillna(0)
    )
    revenue = (
        active.pivot(index="cohort", columns="k", values="revenue")
        .reindex(index=cohorts, columns=range(max_k + 1))
        .fillna(0.0)
    )
    # mask cells that lie beyond the last complete month (not yet observable)
    for c in cohorts:
        observable = (last_month.year - c.year) * 12 + (last_month.month - c.month)
        counts.loc[c, counts.columns > observable] = np.nan
        revenue.loc[c, revenue.columns > observable] = np.nan

    retention = counts.div(sizes, axis=0)
    cum_rev = revenue.cumsum(axis=1).where(revenue.notna()).div(sizes, axis=0)
    counts.columns.name = revenue.columns.name = retention.columns.name = cum_rev.columns.name = "month_index"

    return CohortResult(
        counts=counts,
        retention=retention,
        revenue=revenue,
        cum_revenue_per_customer=cum_rev,
        sizes=sizes,
        coverage=cov,
        left_censored=[m for m in left_censored if m in set(sizes.index)],
        excluded_months=excluded,
        customer_cohort=first_in_scope,
    )


def repeat_purchase_stats(transactions: pd.DataFrame, windows=(30, 60, 90)) -> dict:
    """Repeat-purchase behaviour that is robust to right-censoring.

    ``repeat_within_N`` only counts customers whose first purchase is at least N days
    before the end of the data, so recent customers are not unfairly counted as
    "never came back".
    """
    t = transactions.sort_values(["user_id", "txn_date"])
    t["rank"] = t.groupby("user_id").cumcount()
    first = t[t["rank"] == 0].set_index("user_id")["txn_date"]
    second = t[t["rank"] == 1].set_index("user_id")["txn_date"]
    end = t["txn_date"].max()
    days_to_second = (second - first.reindex(second.index)).dt.days

    out: dict = {
        "customers": int(first.size),
        "repeat_customers": int(second.size),
        "repeat_rate_overall": float(second.size / first.size),
        "median_days_to_second_purchase_among_repeaters": float(days_to_second.median()) if len(days_to_second) else np.nan,
    }
    for n in windows:
        eligible = first[first <= end - pd.Timedelta(days=n)]
        got = days_to_second.reindex(eligible.index).le(n).fillna(False)
        out[f"repeat_within_{n}d"] = float(got.mean()) if len(eligible) else np.nan
        out[f"eligible_for_{n}d"] = int(len(eligible))
    out["days_to_second_purchase"] = days_to_second
    return out


def average_retention_by_month(res: CohortResult) -> pd.Series:
    """Simple (unweighted) mean of cohort retention at each month index."""
    return res.retention.mean(axis=0, skipna=True).rename("mean_retention")
