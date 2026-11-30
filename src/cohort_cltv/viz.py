"""Charts.

Colour follows the validated data-viz palette used across this project:

* categorical series use fixed slots in a fixed order (blue, orange, aqua, yellow,
  magenta, green, violet, red) - a cohort keeps its colour in every chart;
* magnitude (heatmaps) uses a single-hue blue ramp, light -> dark;
* polarity (above / below average) uses blue <-> red around a neutral grey;
* one measure per axis (no dual-axis charts), thin marks, hairline recessive grid.

Every function returns a ``matplotlib`` figure; :func:`save` writes it as a PNG and
stamps the "SYNTHETIC DEMO DATA" footer when the figures come from the demo run.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, PercentFormatter

from .cltv import lorenz_curve
from .cohorts import CohortResult

CURRENCY = "$"  # the Kaggle file does not state its currency; USD assumed for display

# --- palette tokens (light surface) -----------------------------------------------------
SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE = CAT[0], CAT[1]
SEQ_BLUE = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
            "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
DIV_CMAP = LinearSegmentedColormap.from_list("div_red_blue", ["#ec4647", "#efefef", "#257de0"])
ORDINAL_BLUE = ["#84b9f3", "#338ced", "#1757ac"]  # funnel stages (>= step 250 on light)
NEUTRAL = "#9c9c9c"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.titlesize": 12.5,
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "text.color": INK,
            "font.size": 10,
            "legend.frameon": False,
            "legend.labelcolor": INK_2,
            "lines.linewidth": 2.0,
            "figure.dpi": 100,
        }
    )


apply_style()


def cohort_color(cohort_position: int) -> str:
    return CAT[cohort_position % len(CAT)]


def money(x: float, _=None) -> str:
    if abs(x) >= 1e6:
        return f"{CURRENCY}{x / 1e6:.1f}M"
    if abs(x) >= 1e3:
        return f"{CURRENCY}{(f'{x / 1e3:.1f}').rstrip('0').rstrip('.')}k"
    return f"{CURRENCY}{x:,.0f}"


def _subtitle(fig, text: str, y: float = 0.915) -> None:
    fig.text(0.012, y, text, fontsize=9.5, color=INK_2, ha="left", va="top")


def _title(fig, text: str, sub: str | None = None) -> None:
    fig.text(0.012, 0.985, text, fontsize=13.5, fontweight="bold", color=INK, ha="left", va="top")
    if sub:
        _subtitle(fig, sub, 0.992 - 0.045)


def save(fig, name: str, out_dir: str | Path, footer: str = "") -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if footer:  # placed just below the figure; bbox_inches="tight" keeps it in the PNG
        fig.text(0.012, -0.012, footer, fontsize=8.5, color=INK_2, ha="left", va="top", fontweight="bold")
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return path


def show(fig, footer: str = "") -> None:
    """Display a figure inline (notebooks), with the same footer that :func:`save` stamps."""
    if footer:
        fig.text(0.012, -0.012, footer, fontsize=8.5, color=INK_2, ha="left", va="top", fontweight="bold")
    plt.show()


def _style_ticks(ax) -> None:
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


# ---------------------------------------------------------------------------------------
# Week 1 - data understanding
# ---------------------------------------------------------------------------------------
def plot_funnel(funnel: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8.2, 3.3))
    y = np.arange(len(funnel))[::-1]
    ax.barh(y, funnel["users"], height=0.56, color=ORDINAL_BLUE[: len(funnel)])
    ax.set_yticks(y, funnel["stage"])
    ax.set_xlim(0, funnel["users"].max() * 1.32)
    for yi, (u, pv, step) in zip(y, funnel[["users", "pct_of_viewers", "step_conversion"]].itertuples(index=False)):
        label = f"{u:,.0f} users"
        label += f"  ({pv:.1%} of viewers)" if yi != y[0] else ""
        ax.text(u + funnel["users"].max() * 0.015, yi, label, va="center", fontsize=9.5, color=INK)
    ax.grid(False)
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.tick_params(length=0, labelsize=10)
    ax.set_title("Shopping funnel (users)")
    fig.tight_layout()
    return fig


def plot_monthly_trend(monthly: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
    labels = [str(m) + ("" if c else "\n(partial)") for m, c in zip(monthly.index, monthly["complete"])]
    x = np.arange(len(monthly))
    for ax, (a, b), title, fmt in (
        (axes[0], ("revenue_new", "revenue_returning"), "Monthly revenue", FuncFormatter(money)),
        (axes[1], ("customers_new", "customers_returning"), "Purchasing customers per month", FuncFormatter(lambda v, _: f"{v:,.0f}")),
    ):
        ax.bar(x, monthly[a], width=0.62, color=BLUE, label="New customers", edgecolor=SURFACE, linewidth=1.5)
        ax.bar(x, monthly[b], width=0.62, bottom=monthly[a], color=ORANGE, label="Returning customers",
               edgecolor=SURFACE, linewidth=1.5)
        ax.set_xticks(x, labels, fontsize=8.5)
        ax.yaxis.set_major_formatter(fmt)
        ax.set_title(title)
        _style_ticks(ax)
    axes[0].legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    return fig


def plot_top_categories(cats: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    d = cats.iloc[::-1]
    ax.barh(range(len(d)), d["revenue"], height=0.62, color=BLUE)
    ax.set_yticks(range(len(d)), d.index, fontsize=9)
    for i, (rev, pct) in enumerate(zip(d["revenue"], d["pct_revenue"])):
        ax.text(rev + d["revenue"].max() * 0.012, i, f"{money(rev)}  ({pct:.0%})", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, d["revenue"].max() * 1.28)
    ax.grid(False)
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Top product categories by purchase revenue")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------
# Week 2 - cohorts
# ---------------------------------------------------------------------------------------
def _cohort_labels(res: CohortResult) -> list[str]:
    out = []
    for c, n in res.sizes.items():
        star = "*" if c in res.left_censored else ""
        out.append(f"{c}{star}  (n={n:,})")
    return out


def plot_retention_heatmap(res: CohortResult):
    ret = res.retention
    n_rows, n_cols = ret.shape
    fig, ax = plt.subplots(figsize=(1.15 * n_cols + 3.4, 0.62 * n_rows + 2.0))
    vals = ret.to_numpy(dtype=float)
    shown = vals.copy()
    shown[:, 0] = np.nan  # month 0 is always 100%; keep it out of the colour scale
    vmax = np.nanmax(shown) if np.isfinite(shown).any() else 1
    ax.imshow(np.ma.masked_invalid(shown), cmap=SEQ_CMAP, vmin=0, vmax=vmax, aspect="auto")
    for i in range(n_rows):
        for j in range(n_cols):
            v = vals[i, j]
            if np.isnan(v):
                continue
            if j == 0:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="#efefef", lw=0))
                ax.text(j, i, "100%", ha="center", va="center", fontsize=9, color=INK_2)
                continue
            frac = v / vmax if vmax else 0
            ax.text(j, i, f"{v:.1%}", ha="center", va="center", fontsize=9.5,
                    color="#ffffff" if frac > 0.55 else INK)
    ax.set_xticks(range(n_cols), [f"M{j}" for j in range(n_cols)])
    ax.set_yticks(range(n_rows), _cohort_labels(res))
    ax.xaxis.tick_top()
    ax.set_ylabel("Cohort (month of first purchase)")
    ax.grid(False)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0)
    # 2px surface gaps between cells
    for k in range(1, n_cols):
        ax.axvline(k - 0.5, color=SURFACE, lw=2)
    for k in range(1, n_rows):
        ax.axhline(k - 0.5, color=SURFACE, lw=2)
    if res.left_censored:
        ax.text(-0.5, n_rows - 0.15, "* first month is partial: its 'new' customers may include earlier customers",
                fontsize=8.5, color=INK_2, va="top")
    ax.set_title("Cohort retention: share of each cohort buying again in month k (M = months since first purchase)", pad=14)
    fig.tight_layout()
    return fig


def plot_retention_curves(res: CohortResult):
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    pooled = res.pooled_retention()
    cohorts = list(res.retention.index)
    for pos, c in enumerate(cohorts):
        r = res.retention.loc[c].dropna().iloc[1:]  # month 0 is always 100%
        if r.empty:
            continue
        ax.plot(r.index, r.values, color=cohort_color(pos), marker="o", ms=6, mec=SURFACE, mew=1.5,
                label=f"{c}  (n={res.sizes[c]:,})")
    p = pooled.iloc[1:].dropna()
    ax.plot(p.index, p.values, color=INK_2, lw=3, alpha=0.55, label="All cohorts (customer-weighted)", zorder=0)
    ax.set_xticks(sorted(res.retention.columns[1:]), [f"M{k}" for k in sorted(res.retention.columns[1:])])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, None)
    ax.set_xlabel("Months since first purchase")
    ax.set_ylabel("Share of cohort purchasing")
    ax.set_title("Retention curves by acquisition cohort")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5)
    _style_ticks(ax)
    fig.tight_layout()
    return fig


def plot_retention_vs_average(res: CohortResult):
    """Diverging heatmap: each cohort's retention minus the all-cohort average at that month."""
    pooled = res.pooled_retention()
    diff = (res.retention - pooled).iloc[:, 1:] * 100  # percentage points
    comparable = res.retention.iloc[:, 1:].notna().sum(axis=0) >= 2  # a lone cohort equals the average
    diff = diff.loc[:, comparable].dropna(how="all")
    n_rows, n_cols = diff.shape
    fig, ax = plt.subplots(figsize=(1.15 * max(n_cols, 3) + 3.4, 0.62 * n_rows + 2.0))
    v = diff.to_numpy(dtype=float)
    lim = np.nanmax(np.abs(v)) if np.isfinite(v).any() else 1
    ax.imshow(np.ma.masked_invalid(v), cmap=DIV_CMAP, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(n_rows):
        for j in range(n_cols):
            if np.isfinite(v[i, j]):
                ax.text(j, i, f"{v[i, j]:+.1f}", ha="center", va="center", fontsize=9.5,
                        color="#ffffff" if abs(v[i, j]) / lim > 0.75 else INK)
    ax.set_xticks(range(n_cols), [f"M{k}" for k in diff.columns])
    ax.set_yticks(range(n_rows), [str(c) for c in diff.index])
    ax.xaxis.tick_top()
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    for k in range(1, n_cols):
        ax.axvline(k - 0.5, color=SURFACE, lw=2)
    for k in range(1, n_rows):
        ax.axhline(k - 0.5, color=SURFACE, lw=2)
    ax.set_title("Retention vs average, percentage points (blue = above average, red = below)", pad=14)
    fig.tight_layout()
    return fig


def plot_cohort_ltv_curves(res: CohortResult):
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for pos, c in enumerate(res.cum_revenue_per_customer.index):
        r = res.cum_revenue_per_customer.loc[c].dropna()
        ax.plot(r.index, r.values, color=cohort_color(pos), marker="o", ms=6, mec=SURFACE, mew=1.5,
                label=f"{c}  (n={res.sizes[c]:,})")
    ax.yaxis.set_major_formatter(FuncFormatter(money))
    cols = list(res.cum_revenue_per_customer.columns)
    ax.set_xticks(cols, [f"M{k}" for k in cols])
    ax.set_ylim(0, None)
    ax.set_xlabel("Months since first purchase")
    ax.set_ylabel("Cumulative revenue per acquired customer")
    ax.set_title("Cohort revenue per customer builds over time")
    ax.legend(loc="upper left", fontsize=8.5)
    _style_ticks(ax)
    fig.tight_layout()
    return fig


def plot_time_to_second(days: pd.Series, windows: dict[int, float]):
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    d = days.dropna()
    cap = int(np.ceil(d.quantile(0.98) / 10) * 10) if len(d) else 60
    bins = np.arange(0, cap + 7, 7)
    ax.hist(d.clip(upper=cap), bins=bins, color=BLUE, edgecolor=SURFACE, linewidth=1.5)
    med = d.median()
    ax.axvline(med, color=INK_2, lw=1.5)
    ax.text(med + cap * 0.01, ax.get_ylim()[1] * 0.93, f"median {med:.0f} days", color=INK, fontsize=9.5, va="top")
    ax.set_xlabel("Days from first to second purchase (repeat customers only)")
    ax.set_ylabel("Customers")
    ax.set_title("How long until customers come back?")
    txt = "\n".join(f"back within {n} days: {v:.1%}" for n, v in windows.items() if np.isfinite(v))
    ax.text(0.97, 0.93, "Share of customers who return\n(customers with enough history)\n" + txt, transform=ax.transAxes,
            fontsize=9, color=INK_2, ha="right", va="top")
    _style_ticks(ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------
# Week 3/4 - segments & CLTV
# ---------------------------------------------------------------------------------------
def plot_rfm_segments(seg: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), sharey=True)
    y = np.arange(len(seg))[::-1]
    for ax, col, color, title in (
        (axes[0], "pct_customers", BLUE, "Share of customers"),
        (axes[1], "pct_revenue", ORANGE, "Share of historical revenue"),
    ):
        ax.barh(y, seg[col], height=0.58, color=color)
        for yi, v in zip(y, seg[col]):
            ax.text(v + 0.006, yi, f"{v:.1%}", va="center", fontsize=9.5, color=INK)
        ax.set_xlim(0, max(seg[["pct_customers", "pct_revenue"]].max()) * 1.2)
        ax.grid(False)
        ax.xaxis.set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(title)
    axes[0].set_yticks(y, seg.index.astype(str))
    fig.tight_layout()
    return fig


def plot_clv_distribution(clv: pd.Series, label: str):
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    c = clv.clip(lower=0)
    hi = c.quantile(0.995)
    ax.hist(c[c <= hi], bins=60, color=BLUE, edgecolor=SURFACE, linewidth=0.6)
    for q, txt in ((0.5, "median"), (0.9, "90th pct")):
        v = c.quantile(q)
        ax.axvline(v, color=INK_2, lw=1.5)
        ax.text(v + hi * 0.008, ax.get_ylim()[1] * (0.96 if q == 0.5 else 0.84), f"{txt}: {money(v)}",
                fontsize=9.5, color=INK, va="top")
    ax.xaxis.set_major_formatter(FuncFormatter(money))
    ax.set_xlabel(f"{label} (highest 0.5% of customers not shown)")
    ax.set_ylabel("Customers")
    ax.set_title("Distribution of predicted customer value")
    _style_ticks(ax)
    fig.tight_layout()
    return fig


def plot_concentration(historical: pd.Series, predicted: pd.Series):
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1.5)
    ax.text(0.52, 0.45, "equal share", color=INK_2, fontsize=9, rotation=34, ha="center")
    for series, color, name in ((historical, BLUE, "Historical revenue"), (predicted, ORANGE, "Predicted CLTV")):
        x, y = lorenz_curve(series)
        ax.plot(x, y, color=color, label=name)
        k = int(round(len(series) * 0.2))
        ax.plot([0.2], [y[k]], "o", color=color, ms=7, mec=SURFACE, mew=1.5)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Customers, highest value first")
    ax.set_ylabel("Cumulative share of total value")
    ax.set_title("How concentrated is customer value? (dots = top 20%)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=9)
    _style_ticks(ax)
    fig.tight_layout()
    return fig


def plot_clv_by_segment(seg_clv: pd.DataFrame, horizon: int):
    """``seg_clv`` columns: mean_clv, total_clv (indexed by segment)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), sharey=True)
    y = np.arange(len(seg_clv))[::-1]
    for ax, col, color, title in (
        (axes[0], "mean_clv", BLUE, f"Average predicted {horizon}-month revenue per customer"),
        (axes[1], "total_clv", ORANGE, f"Total predicted {horizon}-month revenue"),
    ):
        ax.barh(y, seg_clv[col], height=0.58, color=color)
        for yi, v in zip(y, seg_clv[col]):
            ax.text(v + seg_clv[col].max() * 0.012, yi, money(v), va="center", fontsize=9.5, color=INK)
        ax.set_xlim(0, seg_clv[col].max() * 1.2)
        ax.grid(False)
        ax.xaxis.set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=11)
    axes[0].set_yticks(y, seg_clv.index.astype(str))
    fig.tight_layout()
    return fig


def plot_model_validation(by_freq: pd.DataFrame, by_decile: pd.DataFrame, holdout_weeks: int):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    x = np.arange(len(by_freq))
    w = 0.36
    ax.bar(x - w / 2, by_freq["predicted"], width=w - 0.04, color=BLUE, label="Predicted")
    ax.bar(x + w / 2, by_freq["actual"], width=w - 0.04, color=ORANGE, label="Actual")
    ax.set_xticks(x, by_freq.index.astype(str))
    ax.set_xlabel("Repeat purchases in calibration period")
    ax.set_ylabel(f"Avg purchases in next {holdout_weeks} weeks")
    ax.set_title("Holdout check by purchase history")
    ax.legend(fontsize=9)
    _style_ticks(ax)
    ax = axes[1]
    ax.plot(by_decile.index, by_decile["predicted"], color=BLUE, marker="o", ms=6, mec=SURFACE, mew=1.5, label="Predicted")
    ax.plot(by_decile.index, by_decile["actual"], color=ORANGE, marker="o", ms=6, mec=SURFACE, mew=1.5, label="Actual")
    ax.set_xticks(by_decile.index)
    ax.set_xlabel("Customers grouped by predicted purchases (1 = lowest, 10 = highest)")
    ax.set_ylabel(f"Avg purchases in next {holdout_weeks} weeks")
    ax.set_title("Holdout check by predicted decile")
    ax.legend(fontsize=9, loc="upper left")
    _style_ticks(ax)
    fig.tight_layout()
    return fig
