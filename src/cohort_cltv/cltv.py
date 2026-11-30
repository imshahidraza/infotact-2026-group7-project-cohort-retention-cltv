"""Week 3 - customer lifetime value.

Three complementary views, from simplest to most predictive:

1. **Historical CLTV** - what each customer has actually spent so far.
2. **Classic formula CLTV** - ``AOV x purchase frequency x expected lifespan`` using
   window-level averages. A transparent rule-of-thumb benchmark, *not* a forecast.
3. **Predictive CLTV** - BG/NBD (expected purchases) x Gamma-Gamma (expected order value),
   discounted and converted to profit with a gross-margin assumption. Validated on a
   time-based holdout against naive baselines before being trusted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .models import BGNBD, GammaGamma

WEEKS_PER_MONTH = 52.0 / 12.0


# ---------------------------------------------------------------------------------------
# 1. Historical
# ---------------------------------------------------------------------------------------
def summary_data(transactions: pd.DataFrame, observation_end: pd.Timestamp) -> pd.DataFrame:
    """Per-customer inputs for BG/NBD and Gamma-Gamma (time in weeks)."""
    g = transactions.groupby("user_id")
    first, last = g["txn_date"].min(), g["txn_date"].max()
    n = g.size()
    revenue = g["revenue"].sum()
    out = pd.DataFrame(
        {
            "first_purchase": first,
            "last_purchase": last,
            "n_txn": n,
            "frequency": n - 1,
            "recency": (last - first).dt.days / 7.0,
            "T": (observation_end.normalize() - first).dt.days / 7.0,
            "revenue": revenue,
            "mean_value": revenue / n,
        }
    )
    return out


def historical_cltv(summary: pd.DataFrame, margin: float) -> pd.DataFrame:
    out = summary[["first_purchase", "last_purchase", "n_txn", "revenue", "mean_value"]].copy()
    out["tenure_days"] = (out["last_purchase"] - out["first_purchase"]).dt.days
    out["historical_profit"] = out["revenue"] * margin
    return out


def concentration(values: pd.Series, top_shares=(0.01, 0.10, 0.20)) -> dict:
    """Share of the total held by the top x% of customers, plus the Gini coefficient."""
    v = np.sort(values.to_numpy(dtype=float))[::-1]
    total = v.sum()
    out = {f"top_{int(s * 100)}pct_share": float(v[: max(1, int(np.ceil(len(v) * s)))].sum() / total) for s in top_shares}
    asc = np.sort(v)
    cum = np.cumsum(asc)
    out["gini"] = float((len(asc) + 1 - 2 * (cum.sum() / cum[-1])) / len(asc))
    return out


def lorenz_curve(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """(share of customers, share of value) with customers sorted richest first."""
    v = np.sort(values.to_numpy(dtype=float))[::-1]
    x = np.concatenate([[0.0], np.arange(1, len(v) + 1) / len(v)])
    y = np.concatenate([[0.0], np.cumsum(v) / v.sum()])
    return x, y


# ---------------------------------------------------------------------------------------
# 2. Classic formula
# ---------------------------------------------------------------------------------------
def classic_formula_cltv(transactions: pd.DataFrame, margin: float) -> dict:
    """``CLTV = AOV x purchase frequency x lifespan x margin`` from window averages.

    * AOV: revenue per transaction.
    * Purchase frequency: transactions per customer *in the observation window*.
    * Churn: 1 - share of customers with a repeat purchase; lifespan = 1 / churn,
      measured in observation windows.

    A coarse benchmark: it ignores timing and right-censoring (recent customers had no
    time to repeat), so it tends to understate lifespan. Compare it with the predictive
    figure, do not rely on it alone.
    """
    customers = transactions["user_id"].nunique()
    n_txn = len(transactions)
    revenue = transactions["revenue"].sum()
    per_customer = transactions.groupby("user_id").size()
    repeat_rate = float((per_customer >= 2).mean())
    churn = 1.0 - repeat_rate
    aov = revenue / n_txn
    freq = n_txn / customers
    lifespan = 1.0 / churn if churn > 0 else np.inf
    return {
        "aov": float(aov),
        "purchase_frequency": float(freq),
        "repeat_rate": repeat_rate,
        "churn_rate": float(churn),
        "lifespan_windows": float(lifespan),
        "cltv_revenue": float(aov * freq * lifespan),
        "cltv_profit": float(aov * freq * lifespan * margin),
    }


# ---------------------------------------------------------------------------------------
# 3. Predictive
# ---------------------------------------------------------------------------------------
@dataclass
class FittedModels:
    bgf: BGNBD
    ggf: GammaGamma
    freq_value_corr: float  # Gamma-Gamma assumes ~0


def fit_models(summary: pd.DataFrame, winsor: float = 0.99, penalizer: float = 0.0) -> FittedModels:
    """Fit BG/NBD on all customers and Gamma-Gamma on mean order value.

    Mean order value is winsorised at ``winsor`` so a handful of extreme baskets cannot
    dominate the Gamma-Gamma fit.
    """
    bgf = BGNBD(penalizer=penalizer).fit(summary["frequency"], summary["recency"], summary["T"])
    cap = summary["mean_value"].quantile(winsor)
    mv = summary["mean_value"].clip(upper=cap)
    ggf = GammaGamma(penalizer=penalizer).fit(summary["n_txn"], mv)
    repeaters = summary["frequency"] > 0
    corr = float(np.corrcoef(summary.loc[repeaters, "frequency"], mv[repeaters])[0, 1]) if repeaters.sum() > 2 else np.nan
    return FittedModels(bgf, ggf, corr)


def predict_clv(
    summary: pd.DataFrame,
    models: FittedModels,
    horizon_months: int = 6,
    annual_discount: float = 0.10,
    margin: float = 0.20,
    winsor: float = 0.99,
) -> pd.DataFrame:
    """Forecast purchases, order value and discounted CLTV over the next ``horizon_months``."""
    x, tx, T = summary["frequency"], summary["recency"], summary["T"]
    cap = summary["mean_value"].quantile(winsor)
    mv = summary["mean_value"].clip(upper=cap)
    exp_value = models.ggf.expected_value(summary["n_txn"], mv)

    monthly_rate = (1 + annual_discount) ** (1 / 12) - 1
    cum_prev = np.zeros(len(summary))
    discounted_txns = np.zeros(len(summary))
    for m in range(1, horizon_months + 1):
        cum = models.bgf.expected_purchases(m * WEEKS_PER_MONTH, x, tx, T)
        discounted_txns += (cum - cum_prev) / (1 + monthly_rate) ** m
        cum_prev = cum

    out = pd.DataFrame(index=summary.index)
    out["p_alive"] = models.bgf.prob_alive(x, tx, T)
    out[f"pred_txns_{horizon_months}m"] = cum_prev
    out["pred_order_value"] = exp_value
    out[f"clv_revenue_{horizon_months}m"] = discounted_txns * exp_value
    out[f"clv_profit_{horizon_months}m"] = out[f"clv_revenue_{horizon_months}m"] * margin
    return out


def holdout_validation(
    transactions: pd.DataFrame,
    observation_end: pd.Timestamp,
    holdout_weeks: int | None = None,
    winsor: float = 0.99,
) -> dict:
    """Fit on the calibration period, forecast the holdout, compare with what happened.

    ``holdout_weeks`` defaults to roughly the last quarter of the data (4-12 weeks).
    Only customers first seen in the calibration period are scored. Baselines:

    * *naive rate*: purchases per week of customer age so far, extended over the holdout;
    * *population mean*: everybody gets the average holdout purchases of the calibration
      customers' (so no individual information at all).
    """
    start = transactions["txn_date"].min()
    span_weeks = (observation_end.normalize() - start).days / 7.0
    if holdout_weeks is None:
        holdout_weeks = int(np.clip(round(span_weeks / 4), 4, 12))
    cal_end = observation_end.normalize() - pd.Timedelta(weeks=holdout_weeks)
    if cal_end <= start + pd.Timedelta(weeks=8):
        raise ValueError("Not enough history for a holdout validation (need > holdout + 8 weeks).")

    cal = transactions[transactions["txn_date"] <= cal_end]
    sd = summary_data(cal, cal_end)
    fut = transactions[transactions["txn_date"] > cal_end].groupby("user_id").agg(
        actual_txns=("txn_date", "size"), actual_revenue=("revenue", "sum")
    )
    sd = sd.join(fut).fillna({"actual_txns": 0, "actual_revenue": 0.0})

    models = fit_models(sd, winsor=winsor)
    pred_txns = models.bgf.expected_purchases(holdout_weeks, sd["frequency"], sd["recency"], sd["T"])
    cap = sd["mean_value"].quantile(winsor)
    value = models.ggf.expected_value(sd["n_txn"], sd["mean_value"].clip(upper=cap))
    pred_rev = pred_txns * value

    naive = np.where(sd["T"] > 0, sd["frequency"] / sd["T"].replace(0, np.nan), 0.0) * holdout_weeks
    naive = np.nan_to_num(naive)
    pop_mean = np.full(len(sd), sd["frequency"].sum() / sd["T"].sum() * holdout_weeks)

    actual = sd["actual_txns"].to_numpy()
    def metrics(pred) -> dict:
        pred = np.asarray(pred, dtype=float)
        k = max(1, int(round(len(pred) * 0.10)))
        top = np.argsort(-pred, kind="stable")[:k]
        informative = np.ptp(pred) > 1e-9  # a constant forecast cannot rank customers
        return {
            "total_predicted": float(pred.sum()),
            "mae": float(np.mean(np.abs(pred - actual))),
            "rmse": float(np.sqrt(np.mean((pred - actual) ** 2))),
            "corr": float(np.corrcoef(pred, actual)[0, 1]) if informative and np.std(actual) > 0 else np.nan,
            "top_decile_capture": float(actual[top].sum() / actual.sum()) if informative and actual.sum() > 0 else np.nan,
        }

    sd["pred_txns"] = pred_txns
    sd["pred_revenue"] = pred_rev
    bucket = pd.cut(sd["frequency"], [-1, 0, 1, 2, np.inf], labels=["0 repeats", "1 repeat", "2 repeats", "3+ repeats"])
    by_freq = sd.groupby(bucket, observed=True).agg(
        customers=("pred_txns", "size"), predicted=("pred_txns", "mean"), actual=("actual_txns", "mean")
    )
    sd["pred_decile"] = pd.qcut(sd["pred_txns"].rank(method="first"), 10, labels=False) + 1
    by_decile = sd.groupby("pred_decile").agg(
        predicted=("pred_txns", "mean"), actual=("actual_txns", "mean")
    )
    return {
        "calibration_end": cal_end,
        "holdout_weeks": holdout_weeks,
        "customers_scored": int(len(sd)),
        "actual_total_txns": float(actual.sum()),
        "actual_total_revenue": float(sd["actual_revenue"].sum()),
        "predicted_total_revenue": float(pred_rev.sum()),
        "model": metrics(pred_txns),
        "baseline_naive_rate": metrics(naive),
        "baseline_population_mean": metrics(pop_mean),
        "by_frequency": by_freq,
        "by_decile": by_decile,
        "bgnbd_params": models.bgf.params_,
        "gamma_gamma_params": models.ggf.params_,
    }
