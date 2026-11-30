"""End-to-end pipeline: raw events -> cleaned tables -> cohorts -> CLTV -> charts + reports.

Usage::

    python -m cohort_cltv.pipeline                      # real data/events.csv if present, else the demo
    python -m cohort_cltv.pipeline --data path/to/events.csv
    python -m cohort_cltv.pipeline --margin 0.18 --horizon 12

Outputs go to ``reports/real`` (or ``reports/demo`` for the synthetic stand-in): PNG charts,
``summary.md``, ``insights.md`` and ``metrics.json``. Customer-level tables are written to
``outputs/`` (git-ignored).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import viz
from .cleaning import CleaningReport, build_orders, build_transactions, clean_events
from .cltv import (
    FittedModels,
    classic_formula_cltv,
    concentration,
    fit_models,
    historical_cltv,
    holdout_validation,
    predict_clv,
    summary_data,
)
from .cohorts import CohortResult, average_retention_by_month, cohort_analysis, repeat_purchase_stats
from .config import Dataset, resolve_dataset
from .eda import cart_abandonment, event_overview, funnel, monthly_summary, top_categories
from .insights import compute_metrics, df_to_markdown, format_mixed, render_insights
from .loading import load_events
from .rfm import SEGMENT_DEFINITIONS, rfm_table, segment_summary
from .sqlcheck import compare_sql_with_pandas, sql_spend_deciles


@dataclass
class PipelineResults:
    dataset: Dataset
    events: pd.DataFrame
    cleaning: CleaningReport
    orders: pd.DataFrame
    transactions: pd.DataFrame
    overview: dict
    funnel: pd.DataFrame
    abandonment: dict
    monthly: pd.DataFrame
    cohort: CohortResult
    repeat: dict
    sql_check: dict
    rfm: pd.DataFrame
    segments: pd.DataFrame
    summary: pd.DataFrame
    models: FittedModels
    clv: pd.DataFrame
    historical: pd.DataFrame
    classic: dict
    holdout: dict
    metrics: dict
    horizon: int
    margin: float


def prepare_transactions(dataset: Dataset, nrows: int | None = None, log=print):
    """Load and clean the events and build the orders / transactions tables.

    Returns ``(events, cleaning_report, orders, transactions)``.
    """
    log(f"Loading {dataset.path.name} ({dataset.mode})")
    raw = load_events(dataset.path, nrows=nrows)
    events, cleaning = clean_events(raw)
    orders = build_orders(events)
    return events, cleaning, orders, build_transactions(orders)


def run_analysis(
    dataset: Dataset,
    horizon: int = 6,
    margin: float = 0.20,
    annual_discount: float = 0.10,
    holdout_weeks: int | None = None,
    nrows: int | None = None,
    log=print,
) -> PipelineResults:
    """Run every analysis step in memory (no files written)."""
    log(f"[1/6] Loading and cleaning {dataset.path} ({dataset.mode})")
    events, cleaning, orders, txn = prepare_transactions(dataset, nrows, log=lambda *_: None)
    if txn.empty:
        raise ValueError("No purchase events found after cleaning - nothing to analyse.")
    start, end = events["event_time"].min(), events["event_time"].max()

    log("[2/6] Exploratory summaries")
    overview = event_overview(events)
    fun = funnel(events)
    aband = cart_abandonment(events)
    monthly = monthly_summary(txn, start, end)

    log("[3/6] Cohort retention (+ SQL cross-check)")
    cohort = cohort_analysis(txn, start, end)
    repeat = repeat_purchase_stats(txn)
    sql_check = compare_sql_with_pandas(txn, cohort)
    if not sql_check["match"]:
        log("  WARNING: SQL and pandas cohort matrices differ!")

    log("[4/6] RFM segmentation")
    rfm = rfm_table(txn)
    segments = segment_summary(rfm)

    log("[5/6] CLTV: historical, classic formula, BG/NBD + Gamma-Gamma")
    summary = summary_data(txn, end)
    models = fit_models(summary)
    clv = predict_clv(summary, models, horizon_months=horizon, annual_discount=annual_discount, margin=margin)
    hist = historical_cltv(summary, margin)
    classic = classic_formula_cltv(txn, margin)
    ho = holdout_validation(txn, end, holdout_weeks=holdout_weeks)

    log("[6/6] Metrics")
    metrics = compute_metrics(
        events_overview=overview, transactions=txn, funnel=fun, abandonment=aband, cohort_res=cohort,
        repeat=repeat, monthly=monthly, rfm=rfm, seg_summary=segments, summary=summary, clv=clv,
        holdout=ho, classic=classic, horizon=horizon, margin=margin,
    )
    return PipelineResults(
        dataset, events, cleaning, orders, txn, overview, fun, aband, monthly, cohort, repeat, sql_check,
        rfm, segments, summary, models, clv, hist, classic, ho, metrics, horizon, margin,
    )


# ---------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------
def make_figures(res: PipelineResults, out_dir: Path | None = None) -> dict[str, Path]:
    out_dir = Path(out_dir or res.dataset.report_dir / "figures")
    f = res.dataset.footer
    h = res.horizon
    clv_col = f"clv_revenue_{h}m"
    seg_clv = (
        res.clv.join(res.rfm["segment"]).groupby("segment", observed=False)[clv_col]
        .agg(mean_clv="mean", total_clv="sum")
    )
    windows = {n: res.repeat.get(f"repeat_within_{n}d", np.nan) for n in (30, 60, 90)}
    specs = [
        ("01_funnel", viz.plot_funnel(res.funnel)),
        ("02_monthly_revenue_and_customers", viz.plot_monthly_trend(res.monthly)),
        ("03_top_categories", viz.plot_top_categories(top_categories(res.events))),
        ("04_cohort_retention_heatmap", viz.plot_retention_heatmap(res.cohort)),
        ("05_retention_curves", viz.plot_retention_curves(res.cohort)),
        ("06_retention_vs_average", viz.plot_retention_vs_average(res.cohort)),
        ("07_cohort_revenue_per_customer", viz.plot_cohort_ltv_curves(res.cohort)),
        ("08_time_to_second_purchase", viz.plot_time_to_second(res.repeat["days_to_second_purchase"], windows)),
        ("09_rfm_segments", viz.plot_rfm_segments(res.segments)),
        ("10_clv_distribution", viz.plot_clv_distribution(res.clv[clv_col], f"Predicted revenue over the next {h} months")),
        ("11_value_concentration", viz.plot_concentration(res.summary["revenue"], res.clv[clv_col])),
        ("12_clv_by_segment", viz.plot_clv_by_segment(seg_clv, h)),
        ("13_model_holdout_validation", viz.plot_model_validation(
            res.holdout["by_frequency"], res.holdout["by_decile"], res.holdout["holdout_weeks"])),
    ]
    return {name: viz.save(fig, name, out_dir, f) for name, fig in specs}


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (pd.Timestamp, pd.Period)):
        return str(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (pd.DataFrame, pd.Series)):
        return None  # tables are written to summary.md instead
    if isinstance(o, Path):
        return str(o)
    return o


def render_summary(res: PipelineResults, figures: dict[str, Path]) -> str:
    ds, h, k = res.dataset, res.horizon, res.metrics
    c = res.cohort
    clv_col = f"clv_revenue_{h}m"
    L: list[str] = ["# Analysis summary", ""]
    L += [f"> **{ds.banner}**" if ds.is_synthetic else f"_Source: {ds.path.name}_", ""]
    L += ["## 1. Data cleaning", "", res.cleaning.to_markdown(), ""]
    L += ["## 2. Cohort retention", ""]
    L += [f"Months used: {', '.join(str(m) for m in c.coverage.loc[c.coverage['complete'], 'month'])}"
          + (f". Excluded as partial: {', '.join(map(str, c.excluded_months))}." if c.excluded_months else ".")
          + (f" Left-censored (partial first month) cohort: {', '.join(map(str, c.left_censored))}." if c.left_censored else ""), ""]
    ret = (c.retention * 100).round(1)
    ret.columns = [f"M{j}" for j in ret.columns]
    ret.insert(0, "customers", c.sizes)
    ret.index = ret.index.astype(str)
    L += ["Retention (% of cohort purchasing in month k):", "", df_to_markdown(ret, "{:.1f}"), ""]
    L += [f"SQL cross-check (`sql/cohort_retention.sql` on SQLite): **{'MATCH' if res.sql_check['match'] else 'MISMATCH'}** "
          f"across {res.sql_check['cells_compared']} cohort cells.", ""]
    rp = {k_: v for k_, v in res.repeat.items() if k_ != "days_to_second_purchase"}
    L += ["Repeat purchasing:", "", df_to_markdown(format_mixed(rp)), ""]
    L += ["## 3. RFM segments", ""]
    seg = res.segments.copy()
    seg["definition"] = [SEGMENT_DEFINITIONS[s] for s in seg.index.astype(str)]
    seg.index = seg.index.astype(str)
    L += [df_to_markdown(seg[["customers", "pct_customers", "pct_revenue", "avg_recency_days", "avg_orders", "avg_revenue", "definition"]], "{:,.3f}"), ""]
    L += ["## 4. CLTV", ""]
    models = res.models
    L += [f"* BG/NBD parameters: " + ", ".join(f"{a}={b:.3f}" for a, b in models.bgf.params_.items()) + f" (converged: {models.bgf.converged_})",
          f"* Gamma-Gamma parameters: " + ", ".join(f"{a}={b:.3f}" for a, b in models.ggf.params_.items()) + f" (converged: {models.ggf.converged_})",
          f"* Correlation of purchase count with mean order value among repeat buyers: {models.freq_value_corr:.3f} (Gamma-Gamma assumes ~0)",
          f"* Margin assumption for profit figures: {res.margin:.0%}", ""]
    seg_clv = res.clv.join(res.rfm["segment"]).groupby("segment", observed=False)[[clv_col, f"clv_profit_{h}m"]].agg(["mean", "sum"])
    seg_clv.columns = [f"{a}_{b}" for a, b in seg_clv.columns]
    seg_clv.index = seg_clv.index.astype(str)
    L += [f"Predicted {h}-month value by RFM segment:", "", df_to_markdown(seg_clv, "{:,.0f}"), ""]
    coh = res.clv.join(c.customer_cohort).dropna(subset=["cohort"]).groupby("cohort")[clv_col].mean().rename(f"mean_clv_{h}m")
    coh.index = coh.index.astype(str)
    L += [f"Mean predicted {h}-month value by acquisition cohort:", "", df_to_markdown(coh.to_frame(), "{:,.0f}"), ""]
    cl = pd.DataFrame({"value": res.classic})
    L += ["Classic formula (AOV x frequency x lifespan) benchmark:", "", df_to_markdown(cl, "{:,.3f}"), ""]
    ho = res.holdout
    comp = pd.DataFrame({"BG/NBD": ho["model"], "Naive rate": ho["baseline_naive_rate"], "Population mean": ho["baseline_population_mean"]}).T
    L += [f"Holdout validation - fit through {ho['calibration_end']:%Y-%m-%d}, forecast the next {ho['holdout_weeks']} weeks "
          f"({ho['customers_scored']:,} customers; actual purchases {ho['actual_total_txns']:,.0f}):", "",
          df_to_markdown(comp, "{:,.3f}"), ""]
    L += ["Revenue concentration:", "", df_to_markdown(pd.DataFrame({"historical revenue": k["revenue_concentration"], f"predicted {h}m CLTV": k["clv_concentration"]}), "{:.3f}"), ""]
    L += ["Spend deciles (SQL, `sql/customer_value.sql`):", "", df_to_markdown(sql_spend_deciles(res.transactions).set_index("spend_decile"), "{:,.2f}"), ""]
    L += ["## 5. Figures", ""]
    L += [f"![{n}](figures/{p.name})" for n, p in figures.items()]
    if ds.is_synthetic:
        L += ["", f"> **{ds.banner}**"]
    return "\n".join(L) + "\n"


def write_outputs(res: PipelineResults, log=print) -> dict:
    ds = res.dataset
    rep_dir, out_dir = ds.report_dir, ds.output_dir
    rep_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = make_figures(res, rep_dir / "figures")
    (rep_dir / "insights.md").write_text(render_insights(res.metrics, ds))
    (rep_dir / "summary.md").write_text(render_summary(res, figures))
    scalar_metrics = {k: v for k, v in res.metrics.items() if k not in ("segments", "segment_clv")}
    scalar_metrics["data_mode"] = ds.mode
    scalar_metrics["cleaning_rows_in"] = res.cleaning.rows_in
    scalar_metrics["cleaning_rows_out"] = res.cleaning.rows_out
    scalar_metrics["sql_matches_pandas"] = res.sql_check["match"]
    (rep_dir / "metrics.json").write_text(json.dumps(_jsonable(scalar_metrics), indent=2))
    # customer-level tables: kept out of git (outputs/ is ignored)
    customers = res.summary.join(res.rfm[["recency_days", "r_score", "f_score", "m_score", "segment"]]).join(res.clv)
    customers.to_csv(out_dir / "customers.csv")
    log(f"Reports  -> {rep_dir}")
    log(f"Customer table -> {out_dir / 'customers.csv'}")
    return figures


def main(argv=None) -> PipelineResults:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="Path to events.csv (default: data/events.csv, else the synthetic demo)")
    ap.add_argument("--mode", choices=["real", "synthetic"], help="Override real/synthetic detection")
    ap.add_argument("--horizon", type=int, default=6, help="CLTV forecast horizon in months (default 6)")
    ap.add_argument("--margin", type=float, default=0.20, help="Gross margin assumption for profit CLTV (default 0.20)")
    ap.add_argument("--discount", type=float, default=0.10, help="Annual discount rate (default 0.10)")
    ap.add_argument("--holdout-weeks", type=int, default=None, help="Weeks held out for model validation (default: auto)")
    ap.add_argument("--nrows", type=int, default=None, help="Read only the first N rows (quick tests)")
    args = ap.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")  # the CLI only writes files
    ds = resolve_dataset(args.data, args.mode)
    if ds.is_synthetic:
        print("=" * 90 + f"\n{ds.banner}\n" + "=" * 90)
    res = run_analysis(ds, args.horizon, args.margin, args.discount, args.holdout_weeks, args.nrows)
    write_outputs(res)
    print("\nDone.")
    return res


if __name__ == "__main__":  # pragma: no cover
    main()
