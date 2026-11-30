import pandas as pd

from cohort_cltv.rfm import SEGMENT_ORDER, assign_segment, rfm_table, segment_summary


def test_segment_rules():
    assert assign_segment(5, 3) == "Champions"
    assert assign_segment(3, 2) == "Loyal"
    assert assign_segment(1, 4) == "At Risk"
    assert assign_segment(5, 1) == "New Customers"
    assert assign_segment(3, 1) == "Need Attention"
    assert assign_segment(2, 1) == "Hibernating"


def test_every_rule_combination_gets_exactly_one_known_segment():
    for r in range(1, 6):
        for f in range(1, 6):
            assert assign_segment(r, f) in SEGMENT_ORDER


def test_rfm_table_on_synthetic_data(small_clean):
    _, _, _, txn = small_clean
    rfm = rfm_table(txn)
    assert len(rfm) == txn["user_id"].nunique()
    assert rfm["segment"].notna().all()
    assert rfm[["r_score", "f_score", "m_score"]].min().min() >= 1
    assert rfm[["r_score", "f_score", "m_score"]].max().max() <= 5
    # recency is "better" for smaller values: the most recent customers must score at least as high
    best, worst = rfm["recency_days"].idxmin(), rfm["recency_days"].idxmax()
    assert rfm.loc[best, "r_score"] >= rfm.loc[worst, "r_score"]
    seg = segment_summary(rfm)
    assert list(seg.index) == SEGMENT_ORDER
    assert abs(seg["pct_customers"].sum() - 1) < 1e-9 and abs(seg["pct_revenue"].sum() - 1) < 1e-9
    assert seg["customers"].sum() == len(rfm)


def test_tied_values_share_a_score():
    txn = pd.DataFrame(
        {
            "user_id": list(range(10)),
            "txn_date": pd.to_datetime(["2020-01-01"] * 10),
            "revenue": [50.0] * 10,
        }
    )
    rfm = rfm_table(txn)
    assert rfm["m_score"].nunique() == 1 and rfm["r_score"].nunique() == 1
