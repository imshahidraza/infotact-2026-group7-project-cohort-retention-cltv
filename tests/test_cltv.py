import numpy as np
import pandas as pd
import pytest

from cohort_cltv.cltv import (
    classic_formula_cltv,
    concentration,
    fit_models,
    holdout_validation,
    lorenz_curve,
    predict_clv,
    summary_data,
)
from conftest import make_txn


def test_summary_data_by_hand():
    txn = make_txn([("A", "2020-01-01", 10), ("A", "2020-01-15", 30), ("A", "2020-02-12", 20), ("B", "2020-02-05", 40)])
    sd = summary_data(txn, pd.Timestamp("2020-02-12"))
    a, b = sd.loc["A"], sd.loc["B"]
    assert a["frequency"] == 2 and a["n_txn"] == 3
    assert a["recency"] == 42 / 7 and a["T"] == 42 / 7
    assert a["revenue"] == 60 and a["mean_value"] == 20
    assert b["frequency"] == 0 and b["recency"] == 0 and b["T"] == 7 / 7


def test_concentration_and_lorenz():
    v = pd.Series([100, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    c = concentration(v)
    assert c["top_10pct_share"] == 1.0 and c["gini"] == pytest.approx(0.9)
    flat = concentration(pd.Series([5.0] * 10))
    assert flat["gini"] == pytest.approx(0.0, abs=1e-12) and flat["top_20pct_share"] == pytest.approx(0.2)
    x, y = lorenz_curve(pd.Series([1.0, 2.0, 3.0, 4.0]))
    assert x[0] == y[0] == 0 and x[-1] == y[-1] == 1 and y[1] == 0.4  # richest customer holds 4/10


def test_classic_formula_by_hand():
    txn = make_txn([("A", "2020-01-01", 100), ("A", "2020-01-05", 100), ("B", "2020-01-02", 100), ("C", "2020-01-03", 100)])
    r = classic_formula_cltv(txn, margin=0.25)
    assert r["aov"] == 100 and r["purchase_frequency"] == pytest.approx(4 / 3)
    assert r["repeat_rate"] == pytest.approx(1 / 3) and r["churn_rate"] == pytest.approx(2 / 3)
    assert r["lifespan_windows"] == pytest.approx(1.5)
    assert r["cltv_revenue"] == pytest.approx(100 * 4 / 3 * 1.5) and r["cltv_profit"] == pytest.approx(r["cltv_revenue"] * 0.25)


def test_predictions_on_synthetic_data(small_clean):
    events, _, _, txn = small_clean
    end = events["event_time"].max()
    sd = summary_data(txn, end)
    models = fit_models(sd)
    assert models.bgf.converged_ and models.ggf.converged_
    clv = predict_clv(sd, models, horizon_months=6, margin=0.2)
    assert len(clv) == len(sd) and np.isfinite(clv.to_numpy()).all()
    assert (clv["clv_revenue_6m"] >= 0).all()
    assert np.allclose(clv["clv_profit_6m"], clv["clv_revenue_6m"] * 0.2)
    # a longer horizon can only add value
    longer = predict_clv(sd, models, horizon_months=12, margin=0.2)
    assert (longer["clv_revenue_12m"] >= clv["clv_revenue_6m"] - 1e-9).all()
    # repeat customers are forecast to buy more than one-time customers
    rep = clv.loc[sd["frequency"] >= 2, "pred_txns_6m"].mean()
    one = clv.loc[sd["frequency"] == 0, "pred_txns_6m"].mean()
    assert rep > one


def test_holdout_validation_runs_and_beats_a_constant_guess(small_clean):
    events, _, _, txn = small_clean
    hv = holdout_validation(txn, events["event_time"].max(), holdout_weeks=6)
    assert hv["customers_scored"] > 100 and hv["holdout_weeks"] == 6
    assert hv["model"]["corr"] > 0.1  # the forecast actually ranks customers
    assert np.isnan(hv["baseline_population_mean"]["corr"])  # a constant forecast cannot
    assert hv["model"]["rmse"] <= hv["baseline_population_mean"]["rmse"] * 1.05
    assert set(hv["by_frequency"].columns) == {"customers", "predicted", "actual"}
    assert len(hv["by_decile"]) == 10


def test_holdout_needs_enough_history():
    txn = make_txn([("A", "2020-01-01", 10), ("A", "2020-01-20", 10)])
    with pytest.raises(ValueError):
        holdout_validation(txn, pd.Timestamp("2020-01-31"))
