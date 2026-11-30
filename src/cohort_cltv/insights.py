"""Week 4 - strategic insights.

All numbers in the generated text are computed from the data that was just analysed;
nothing is hard-coded. Recommendations are rule-based: each one fires only when a
measured value crosses a stated threshold, and is written as evidence + suggested action
(hypotheses to test, not proven causes).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .cltv import concentration
from .config import Dataset

CURRENCY = "$"


def _m(x: float) -> str:
    return f"{CURRENCY}{x:,.0f}"


def _pct(x: float, d: int = 1) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{d}%}"


def df_to_markdown(df: pd.DataFrame, floatfmt: str = "{:,.2f}", index: bool = True) -> str:
    """Tiny dependency-free DataFrame -> GitHub markdown table (numbers right-aligned, text left)."""
    d = df.reset_index() if index else df.copy()
    cols = [str(c) for c in d.columns]
    numeric = [pd.api.types.is_numeric_dtype(d[c]) and i > 0 for i, c in enumerate(d.columns)]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---:" if n else "---" for n in numeric) + "|"]
    for row in d.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, (bool, np.bool_)):
                cells.append(str(v))
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{v:,}")
            elif isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def format_mixed(values: dict, floatfmt: str = "{:,.3f}") -> pd.DataFrame:
    """One-column table where whole numbers print as integers and the rest use ``floatfmt``."""
    out = {}
    for k, v in values.items():
        if isinstance(v, (int, np.integer)) or (isinstance(v, (float, np.floating)) and np.isfinite(v) and float(v).is_integer() and abs(v) >= 2):
            out[k] = f"{int(v):,}"
        elif isinstance(v, (float, np.floating)):
            out[k] = "" if not np.isfinite(v) else floatfmt.format(v)
        else:
            out[k] = str(v)
    return pd.DataFrame({"value": out})


def compute_metrics(
    *,
    events_overview: dict,
    transactions: pd.DataFrame,
    funnel: pd.DataFrame,
    abandonment: dict,
    cohort_res,
    repeat: dict,
    monthly: pd.DataFrame,
    rfm: pd.DataFrame,
    seg_summary: pd.DataFrame,
    summary: pd.DataFrame,
    clv: pd.DataFrame,
    holdout: dict,
    classic: dict,
    horizon: int,
    margin: float,
) -> dict:
    ret = cohort_res.retention
    pooled = cohort_res.pooled_retention()
    clv_col = f"clv_revenue_{horizon}m"
    m1 = ret[1].dropna() if 1 in ret.columns else pd.Series(dtype=float)
    complete_months = monthly[monthly["complete"]]
    seg_clv = clv.join(rfm["segment"]).groupby("segment", observed=False)[clv_col].agg(["mean", "sum", "size"])

    metrics = {
        "period_start": events_overview["start"],
        "period_end": events_overview["end"],
        "events": events_overview["events"],
        "users": events_overview["users"],
        "customers": int(transactions["user_id"].nunique()),
        "transactions": int(len(transactions)),
        "revenue": float(transactions["revenue"].sum()),
        "aov": float(transactions["revenue"].sum() / len(transactions)),
        "revenue_per_customer": float(transactions["revenue"].sum() / transactions["user_id"].nunique()),
        "view_to_purchase": float(funnel["pct_of_viewers"].iloc[-1]),
        "cart_to_purchase": float(funnel["step_conversion"].iloc[-1]),
        "cart_abandonment": abandonment["abandonment_rate"],
        "repeat_rate": repeat["repeat_rate_overall"],
        "repeat_within_30d": repeat.get("repeat_within_30d", np.nan),
        "repeat_within_60d": repeat.get("repeat_within_60d", np.nan),
        "repeat_within_90d": repeat.get("repeat_within_90d", np.nan),
        "median_days_to_second": repeat["median_days_to_second_purchase_among_repeaters"],
        "pooled_retention": {int(k): float(v) for k, v in pooled.items() if k > 0 and np.isfinite(v)},
        "m1_best": (str(m1.idxmax()), float(m1.max())) if len(m1) else None,
        "m1_worst": (str(m1.idxmin()), float(m1.min())) if len(m1) else None,
        "m1_pooled": float(pooled.get(1, np.nan)),
        "returning_revenue_share": float(
            complete_months["revenue_returning"].sum() / complete_months["revenue"].sum()
        ) if len(complete_months) and complete_months["revenue"].sum() > 0 else np.nan,
        "segments": seg_summary,
        "segment_clv": seg_clv,
        "clv_horizon": horizon,
        "clv_total": float(clv[clv_col].sum()),
        "clv_mean": float(clv[clv_col].mean()),
        "clv_profit_total": float(clv[f"clv_profit_{horizon}m"].sum()),
        "clv_concentration": concentration(clv[clv_col]),
        "revenue_concentration": concentration(summary["revenue"]),
        "classic": classic,
        "holdout": holdout,
        "margin": margin,
    }
    return metrics


def render_insights(metrics: dict, dataset: Dataset) -> str:
    """Markdown report: headline numbers, findings, recommendations, caveats."""
    k = metrics
    h = k["clv_horizon"]
    out: list[str] = ["# Strategic insights", ""]
    if dataset.is_synthetic:
        out += [f"> **WARNING - {dataset.banner}**", ""]
    else:
        out += [f"_Source: {dataset.path.name}_", ""]

    out += [
        "## Headline numbers",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Period covered | {k['period_start']:%Y-%m-%d} to {k['period_end']:%Y-%m-%d} |",
        f"| Events analysed | {k['events']:,} |",
        f"| Purchasing customers | {k['customers']:,} |",
        f"| Transactions (customer-days) | {k['transactions']:,} |",
        f"| Revenue | {_m(k['revenue'])} |",
        f"| Average order value | {_m(k['aov'])} |",
        f"| Revenue per customer | {_m(k['revenue_per_customer'])} |",
        f"| Customers who bought again | {_pct(k['repeat_rate'])} |",
        f"| Repeat within 90 days (customers with 90d of history) | {_pct(k['repeat_within_90d'])} |",
        f"| Month-1 retention (all cohorts) | {_pct(k['m1_pooled'])} |",
        f"| Viewer -> purchaser conversion | {_pct(k['view_to_purchase'], 2)} |",
        f"| Cart-session abandonment | {_pct(k['cart_abandonment'])} |",
        f"| Predicted {h}-month revenue (all customers) | {_m(k['clv_total'])} |",
        "",
        "## Findings",
        "",
    ]

    # 1. repeat behaviour
    out.append(
        f"1. **Repeat purchasing.** {_pct(k['repeat_rate'])} of customers bought more than once. "
        f"Of customers with at least 90 days of history, {_pct(k['repeat_within_30d'])} came back within 30 days, "
        f"{_pct(k['repeat_within_60d'])} within 60 and {_pct(k['repeat_within_90d'])} within 90. "
        f"Among customers who did return, the median gap to the second purchase was {k['median_days_to_second']:.0f} days "
        "(this median ignores customers who have not returned yet, so it is optimistic)."
    )
    # 2. retention
    pooled = k["pooled_retention"]
    if pooled:
        curve = ", ".join(f"M{i}: {_pct(v)}" for i, v in list(pooled.items())[:4])
        out.append(f"2. **Cohort retention.** Share of a cohort buying in month k after the first purchase - {curve}.")
    if k["m1_best"] and k["m1_worst"] and k["m1_best"][0] != k["m1_worst"][0]:
        gap = (k["m1_best"][1] - k["m1_worst"][1]) * 100
        out.append(
            f"3. **Cohort spread.** Month-1 retention ranges from {_pct(k['m1_worst'][1])} (cohort {k['m1_worst'][0]}) "
            f"to {_pct(k['m1_best'][1])} (cohort {k['m1_best'][0]}) - a gap of {gap:.1f} percentage points."
        )
    # 4. returning vs new revenue
    if np.isfinite(k["returning_revenue_share"]):
        out.append(
            f"4. **Revenue mix.** In complete months, returning customers generated {_pct(k['returning_revenue_share'])} of revenue."
        )
    # 5. concentration
    cc, rc = k["clv_concentration"], k["revenue_concentration"]
    out.append(
        f"5. **Concentration.** The top 20% of customers hold {_pct(rc['top_20pct_share'])} of historical revenue and are "
        f"predicted to deliver {_pct(cc['top_20pct_share'])} of the next {h} months' revenue (Gini {cc['gini']:.2f})."
    )
    # 6. segments
    seg = k["segments"]
    risk = seg.loc["At Risk"] if "At Risk" in seg.index else None
    hib = seg.loc["Hibernating"] if "Hibernating" in seg.index else None
    champ = seg.loc[["Champions", "Loyal"]] if {"Champions", "Loyal"} <= set(seg.index) else None
    parts = []
    if champ is not None:
        parts.append(f"Champions + Loyal are {_pct(champ['pct_customers'].sum())} of customers and {_pct(champ['pct_revenue'].sum())} of revenue")
    if risk is not None:
        parts.append(f"{int(risk['customers']):,} repeat buyers are At Risk ({_pct(risk['pct_revenue'])} of revenue)")
    if hib is not None:
        parts.append(f"{int(hib['customers']):,} one-time buyers are Hibernating ({_pct(hib['pct_customers'])} of customers)")
    if parts:
        out.append("6. **Segments.** " + "; ".join(parts) + ".")
    # 7. funnel
    out.append(
        f"7. **Funnel.** {_pct(k['view_to_purchase'], 2)} of users who viewed a product went on to add to cart *and* purchase; "
        f"{_pct(k['cart_abandonment'])} of sessions that reached the cart ended without a purchase."
    )
    # 8. model
    ho = k["holdout"]
    mdl, naive = ho["model"], ho["baseline_naive_rate"]
    ratio = mdl["total_predicted"] / ho["actual_total_txns"] if ho["actual_total_txns"] else np.nan
    out.append(
        f"8. **Forecast quality.** On a {ho['holdout_weeks']}-week holdout (fit on data up to {ho['calibration_end']:%Y-%m-%d}), "
        f"BG/NBD predicted {mdl['total_predicted']:,.0f} purchases vs {ho['actual_total_txns']:,.0f} actual "
        f"({ratio:.2f}x). Per-customer RMSE {mdl['rmse']:.3f} vs {naive['rmse']:.3f} for the naive rate baseline; "
        f"the top predicted decile captured {_pct(mdl['top_decile_capture'])} of holdout purchases."
    )

    out += ["", "## Recommendations", "", "_Rule-based: each fires only when its trigger is met by this run's numbers._", ""]
    recs: list[str] = []
    r90 = k["repeat_within_90d"]
    if np.isfinite(r90) and r90 < 0.35:
        recs.append(
            f"- **Win the second purchase.** Only {_pct(r90)} of customers return within 90 days. Put a post-purchase journey "
            f"(accessory / consumable cross-sell, review request, replenishment reminder) in front of customers inside the first "
            f"{max(7, int(round(k['median_days_to_second'])))} days, the typical return gap."
        )
    elif np.isfinite(r90):
        recs.append(f"- **Protect repeat behaviour.** {_pct(r90)} of customers return within 90 days; focus on raising order value of repeat buyers rather than on the first re-purchase.")
    if k["m1_best"] and k["m1_worst"] and (k["m1_best"][1] - k["m1_worst"][1]) >= 0.02:
        recs.append(
            f"- **Investigate the weakest cohort.** Cohort {k['m1_worst'][0]} retains {_pct(k['m1_worst'][1])} in month 1 versus "
            f"{_pct(k['m1_pooled'])} overall. Check which channels, promotions or products acquired it; if it was a discount-led "
            "campaign, cap acquisition spend at the lower expected value (correlation, not proof of cause)."
        )
    if cc["top_20pct_share"] >= 0.5:
        recs.append(
            f"- **Build a VIP programme.** The top 20% of customers drive {_pct(cc['top_20pct_share'])} of predicted value. "
            "Early access, priority support and replenishment offers for this group protect most of the forward revenue."
        )
    if risk is not None and risk["customers"] > 0:
        seg_clv = k["segment_clv"]
        if "At Risk" in seg_clv.index and seg_clv.loc["At Risk", "size"] > 0:
            mean_profit = seg_clv.loc["At Risk", "mean"] * k["margin"]
            recs.append(
                f"- **Win back At-Risk repeat buyers.** {int(risk['customers']):,} customers who bought 2+ times have gone quiet. "
                f"Their predicted {h}-month profit is about {_m(mean_profit)} each (at an assumed {k['margin']:.0%} margin), "
                "which is the ceiling for any per-customer incentive that still pays back."
            )
    if np.isfinite(k["cart_abandonment"]) and k["cart_abandonment"] >= 0.5:
        recs.append(
            f"- **Recover abandoned carts.** {_pct(k['cart_abandonment'])} of cart sessions end without a purchase: cart-reminder "
            "emails / retargeting and clearer delivery and returns messaging at checkout are the first tests to run."
        )
    if mdl["total_predicted"] > 0 and ho["actual_total_txns"] > 0 and abs(ratio - 1) > 0.10:
        side = "over" if ratio > 1 else "under"
        recs.append(
            f"- **Treat CLTV as a ranking, not a budget.** The model {side}-predicted holdout purchases by {abs(ratio - 1):.0%}. "
            "It has no seasonality term, so use it to rank and segment customers and re-fit regularly rather than to book revenue."
        )
    if not recs:
        recs.append("- No threshold-based recommendation fired on this run; review the findings above.")
    out += recs

    out += [
        "",
        "## Caveats",
        "",
        "- Orders are reconstructed from purchase *lines* sharing a user session, and a transaction is a customer-day; quantity is assumed to be 1.",
        "- Cohorts use the first purchase **in this file**. If the file starts after the store opened, early cohorts mix new and existing customers.",
        f"- The {k['margin']:.0%} gross margin used for profit figures is an assumption, not a measurement; replace it with the store's margin (`--margin`).",
        "- BG/NBD assigns P(alive) = 1 to customers with no repeat purchase by construction, so P(alive) is only informative for repeat buyers.",
        "- The classic-formula CLTV "
        f"({_m(k['classic']['cltv_revenue'])} revenue per customer) is a window-average benchmark and is not directly comparable to the {h}-month forecast "
        f"({_m(k['clv_mean'])} per customer).",
    ]
    if dataset.is_synthetic:
        out += ["", f"> **{dataset.banner}**"]
    return "\n".join(out) + "\n"
