import numpy as np
import pandas as pd
import pytest

from cohort_cltv.cleaning import build_orders, build_transactions, clean_events

COLS = ["event_time", "event_type", "product_id", "category_id", "category_code", "brand", "price", "user_id", "user_session"]


def raw(rows):
    return pd.DataFrame(rows, columns=COLS).astype(
        {"event_time": "string", "event_type": "string", "category_code": "string", "brand": "string", "user_session": "string"}
    )


def test_each_cleaning_rule_removes_exactly_what_it_should():
    rows = [
        ("2020-09-01 10:00:00 UTC", "view", 1, 9, "a.b", "x", 10.0, 1, "s1"),
        ("2020-09-01 10:00:00 UTC", "view", 1, 9, "a.b", "x", 10.0, 1, "s1"),  # exact duplicate
        ("not a time", "view", 1, 9, "a.b", "x", 10.0, 1, "s1"),  # bad timestamp
        ("2020-09-01 10:05:00 UTC", "refund", 1, 9, "a.b", "x", 10.0, 1, "s1"),  # unknown event type
        ("2020-09-01 10:06:00 UTC", "purchase", 1, 9, "a.b", "x", 0.0, 1, "s1"),  # zero-price purchase
        ("2020-09-01 10:07:00 UTC", "purchase", 1, 9, "a.b", "x", -5.0, 1, "s1"),  # negative-price purchase
        ("2020-09-01 10:08:00 UTC", "purchase", 1, 9, None, None, 25.0, 1, "s1"),  # valid, missing brand/category
        ("2020-09-01 10:09:00 UTC", "view", 2, 9, "a.b", "x", 0.0, np.nan, "s2"),  # missing user
    ]
    clean, rep = clean_events(raw(rows))
    removed = dict(rep.steps)
    assert removed["Unparseable event_time"] == 1
    assert removed["Missing user_id / product_id / event_type"] == 1
    assert removed["Unknown event_type"] == 1
    assert removed["Exact duplicate rows"] == 1
    assert removed["Purchases with missing, zero or negative price"] == 2
    assert rep.rows_in == 8 and rep.rows_out == len(clean) == 2
    kept_purchase = clean[clean["event_type"] == "purchase"].iloc[0]
    assert kept_purchase["brand"] == "unknown" and kept_purchase["category_code"] == "unknown"
    assert clean["event_time"].is_monotonic_increasing
    assert str(clean["event_time"].dtype).startswith("datetime64")


def test_orders_group_lines_by_session_and_transactions_by_day():
    rows = [
        # user 1: one session with two lines -> one order of 2 items, 30.0
        ("2020-09-01 10:00:00 UTC", "purchase", 1, 9, "a", "x", 10.0, 1, "sA"),
        ("2020-09-01 10:00:05 UTC", "purchase", 2, 9, "a", "x", 20.0, 1, "sA"),
        # same user, different session, same day -> second order, same transaction day
        ("2020-09-01 18:00:00 UTC", "purchase", 3, 9, "a", "x", 5.0, 1, "sB"),
        # same user, next day
        ("2020-09-02 09:00:00 UTC", "purchase", 3, 9, "a", "x", 7.0, 1, "sC"),
        # a view must not become an order
        ("2020-09-02 09:00:00 UTC", "view", 3, 9, "a", "x", 7.0, 1, "sC"),
    ]
    clean, _ = clean_events(raw(rows))
    orders = build_orders(clean)
    assert len(orders) == 3
    assert sorted(orders["n_items"]) == [1, 1, 2]
    txn = build_transactions(orders)
    assert len(txn) == 2
    day1 = txn[txn["txn_date"] == "2020-09-01"].iloc[0]
    assert day1["revenue"] == 35.0 and day1["n_orders"] == 2 and day1["n_items"] == 3
    assert txn["revenue"].sum() == orders["revenue"].sum() == 42.0


def test_dotless_category_codes_do_not_break_cleaning():
    rows = [("2020-09-01 10:00:00 UTC", "view", 1, 9, "accessories", "x", 10.0, 1, "s1")]
    clean, _ = clean_events(raw(rows))
    assert clean.loc[0, "category_main"] == "accessories" and clean.loc[0, "category_sub"] == "(none)"


def test_missing_session_falls_back_to_customer_day():
    rows = [
        ("2020-09-01 10:00:00 UTC", "purchase", 1, 9, "a", "x", 10.0, 1, None),
        ("2020-09-01 11:00:00 UTC", "purchase", 2, 9, "a", "x", 20.0, 1, None),
        ("2020-09-02 11:00:00 UTC", "purchase", 2, 9, "a", "x", 20.0, 1, None),
    ]
    clean, _ = clean_events(raw(rows))
    orders = build_orders(clean)
    assert len(orders) == 2  # one per calendar day


def test_synthetic_cleaning_is_lossless_on_valid_rows(small_raw_events, small_clean):
    events, report, orders, txn = small_clean
    assert report.rows_in == len(small_raw_events)
    assert report.rows_out == len(events)
    assert report.rows_in - sum(r for _, r in report.steps) == report.rows_out
    assert (events.loc[events["event_type"] == "purchase", "price"] > 0).all()
    assert not events.duplicated().any()
    assert txn["revenue"].sum() == pytest.approx(orders["revenue"].sum())
