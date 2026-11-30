import numpy as np
import pandas as pd

from cohort_cltv.cohorts import cohort_analysis, month_coverage, repeat_purchase_stats
from conftest import make_txn

ROWS = [
    ("A", "2020-01-10", 100), ("A", "2020-02-05", 100), ("A", "2020-03-20", 100),
    ("B", "2020-01-15", 100),
    ("C", "2020-02-02", 100), ("C", "2020-03-02", 100),
    ("D", "2020-03-10", 100),
]


def test_retention_matrix_matches_hand_calculation():
    res = cohort_analysis(make_txn(ROWS), pd.Timestamp("2020-01-01"), pd.Timestamp("2020-03-31"))
    jan, feb, mar = (pd.Period(m, "M") for m in ("2020-01", "2020-02", "2020-03"))
    assert res.sizes.to_dict() == {jan: 2, feb: 1, mar: 1}
    r = res.retention
    assert list(r.loc[jan]) == [1.0, 0.5, 0.5]
    assert r.loc[feb, 0] == 1.0 and r.loc[feb, 1] == 1.0 and np.isnan(r.loc[feb, 2])
    assert r.loc[mar, 0] == 1.0 and r.loc[mar].iloc[1:].isna().all()
    assert res.revenue.loc[jan, 0] == 200 and res.revenue.loc[jan, 1] == 100
    # cumulative revenue per customer: Jan cohort = 200/2, then +100/2, +100/2
    assert list(res.cum_revenue_per_customer.loc[jan]) == [100.0, 150.0, 200.0]
    pooled = res.pooled_retention()
    assert pooled[1] == (1 + 1) / (2 + 1)  # Jan (1 of 2) + Feb (1 of 1) over 3 customers
    assert pooled[2] == 1 / 2


def test_partial_last_month_is_excluded():
    res = cohort_analysis(make_txn(ROWS), pd.Timestamp("2020-01-01"), pd.Timestamp("2020-03-12"))
    assert res.excluded_months == [pd.Period("2020-03", "M")]
    assert list(res.sizes.index) == [pd.Period("2020-01", "M"), pd.Period("2020-02", "M")]
    assert res.retention.loc[pd.Period("2020-01", "M")].iloc[2:].isna().all()  # March not observable
    assert res.last_complete_month == pd.Period("2020-02", "M")


def test_partial_first_month_is_flagged_not_dropped():
    rows = [("A", "2020-01-25", 50), ("A", "2020-02-10", 50), ("B", "2020-02-03", 80)]
    res = cohort_analysis(make_txn(rows), pd.Timestamp("2020-01-20"), pd.Timestamp("2020-02-29"))
    jan = pd.Period("2020-01", "M")
    assert res.left_censored == [jan]
    assert res.sizes[jan] == 1 and res.retention.loc[jan, 1] == 1.0


def test_month_coverage():
    cov = month_coverage(pd.Timestamp("2020-01-16"), pd.Timestamp("2020-03-10"))
    assert list(cov["complete"]) == [False, True, False]
    assert cov.loc[0, "days_covered"] == 16


def test_repeat_stats_ignore_customers_without_time_to_return():
    rows = [
        ("A", "2020-01-01", 1), ("A", "2020-01-11", 1),   # returns after 10 days
        ("B", "2020-01-01", 1),                           # never returns
        ("C", "2020-03-25", 1),                           # too recent to judge a 30-day window
        ("D", "2020-03-31", 1),
    ]
    s = repeat_purchase_stats(make_txn(rows), windows=(30,))
    assert s["customers"] == 4 and s["repeat_customers"] == 1
    assert s["eligible_for_30d"] == 2  # only A and B had 30 days of history
    assert s["repeat_within_30d"] == 0.5
    assert s["median_days_to_second_purchase_among_repeaters"] == 10


def test_cohorts_on_synthetic_data(small_clean):
    _, _, _, txn = small_clean
    res = cohort_analysis(txn)
    assert (res.retention.iloc[:, 0].dropna() == 1.0).all()
    assert (res.retention.stack().dropna() <= 1.0).all()
    assert res.sizes.sum() <= txn["user_id"].nunique()
