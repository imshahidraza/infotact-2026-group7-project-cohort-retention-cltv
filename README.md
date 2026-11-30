# Cohort Retention & CLTV Analysis

[![tests](https://github.com/imshahidraza/infotact-2026-group7-project-cohort-retention-cltv/actions/workflows/ci.yml/badge.svg)](https://github.com/imshahidraza/infotact-2026-group7-project-cohort-retention-cltv/actions/workflows/ci.yml)

**Infotact Data Analytics Internship 2026 - Group 7**

### Team Members
- Shahid (Team Lead)
- Srimati
- Mayan

> ### Read this first: what is real and what is a demo
> The analysis pipeline, notebooks, SQL, tests and charts are **complete and working**.
> The raw Kaggle dataset is **not in this repository** (Infotact guidelines, see
> [Dataset instructions](#dataset-instructions)), so every result committed here -
> `reports/demo/` and the saved notebook outputs - was produced on a **synthetic stand-in**
> with the same columns as the Kaggle file. Every chart, table and notebook is stamped
> *SYNTHETIC DEMO DATA*. **Those numbers are not findings about real customers.**
>
> To get real results, put the Kaggle `events.csv` in `data/` and run `make run`
> (see [Run it on the real dataset](#run-it-on-the-real-dataset)). Nothing else changes:
> the same code recomputes every table, chart and written insight, and the demo markings disappear.

## Project overview

Given the event log of an electronics store (views, carts, purchases), answer:

1. **Retention** - of the customers acquired in a month, how many come back in the months after, and do some cohorts behave differently?
2. **Value** - how much is each customer worth today, and how much are they likely to be worth over the next months?
3. **Action** - which customer groups should marketing retain, win back, or stop spending on?

## Internship timeline - deliverables

| Week | Topic | Deliverable |
|---|---|---|
| 1 | Data cleaning & wrangling | [`notebooks/01_data_cleaning_wrangling.ipynb`](notebooks/01_data_cleaning_wrangling.ipynb), [`src/cohort_cltv/cleaning.py`](src/cohort_cltv/cleaning.py) |
| 2 | Cohort retention matrix | [`notebooks/02_cohort_retention.ipynb`](notebooks/02_cohort_retention.ipynb), [`src/cohort_cltv/cohorts.py`](src/cohort_cltv/cohorts.py), [`sql/cohort_retention.sql`](sql/cohort_retention.sql) |
| 3 | CLTV calculation | [`notebooks/03_cltv_calculation.ipynb`](notebooks/03_cltv_calculation.ipynb), [`src/cohort_cltv/cltv.py`](src/cohort_cltv/cltv.py), [`src/cohort_cltv/models.py`](src/cohort_cltv/models.py), [`src/cohort_cltv/rfm.py`](src/cohort_cltv/rfm.py) |
| 4 | Visualisation & strategic insights | [`notebooks/04_visualization_strategic_insights.ipynb`](notebooks/04_visualization_strategic_insights.ipynb), [`src/cohort_cltv/viz.py`](src/cohort_cltv/viz.py), [`src/cohort_cltv/insights.py`](src/cohort_cltv/insights.py) |

## What the project does

| Stage | What | Where |
|---|---|---|
| Clean | 5 counted rules (bad timestamps, unknown event types, duplicates, non-positive purchase prices, missing ids); missing brand/category standardised, extreme prices flagged | `cleaning.py` |
| Reshape | purchase lines -> **orders** (per user session) -> **transactions** (per customer-day) | `cleaning.py` |
| Cohorts | monthly first-purchase cohorts, retention %, revenue per customer, repeat-purchase timing; partial months handled explicitly | `cohorts.py` |
| SQL | the cohort matrix and a spend-decile query in plain SQL (SQLite), cross-checked cell by cell against pandas | `sql/`, `sqlcheck.py` |
| Segment | RFM scores and six rule-based segments (Champions, Loyal, At Risk, New, Need Attention, Hibernating) | `rfm.py` |
| CLTV | historical value; the classic `AOV x frequency x lifespan` benchmark; **BG/NBD + Gamma-Gamma** predictive CLTV (discounted, margin-adjusted) | `cltv.py`, `models.py` |
| Validate | time-based holdout: fit on the past, forecast the future, compare with reality **and with naive baselines** | `cltv.py` |
| Explain | 13 charts and a generated findings/recommendations report whose every number is computed, not typed | `viz.py`, `insights.py` |

### Methodology in brief

* **Order / transaction.** The log has one row per event and no order id or quantity, so an order is every purchase line of one user in one `user_session`, and a transaction is one customer-day. Revenue is the sum of `price` on purchase lines (quantity assumed 1).
* **Cohort & retention.** Cohort = month of a customer's first purchase in the file. Retention at month *k* = share of the cohort that bought in month `cohort + k` (so it is "came back to buy", not "never churned"). A partial last month is excluded; a partial first month is kept but flagged because its "new" customers may be returning ones.
* **Repeat rates without right-censoring bias.** `repeat_within_N_days` only counts customers who had at least N days of history.
* **BG/NBD** (Fader, Hardie & Lee 2005) forecasts purchase counts; **Gamma-Gamma** (Fader & Hardie 2013) forecasts order value with shrinkage toward the population mean. Both are implemented from the papers in numpy/scipy (no unmaintained dependency) and **unit-tested by recovering known parameters from simulated data** (see `tests/test_models.py`).
* **Honest validation.** Predictions are scored on a holdout window against two baselines (naive rate, population mean). The model has no seasonality term, so a holdout in a different season is over- or under-predicted in total; the report states the over/under-prediction instead of hiding it, and recommends using CLTV for ranking rather than revenue booking.

## Repository structure

```
.
├── README.md
├── Makefile                  make demo | run | notebooks | test
├── pyproject.toml, requirements.txt
├── data/                     (git-ignored) put events.csv here
├── notebooks/                01..04 weekly notebooks, outputs saved (demo data)
├── sql/                      cohort_retention.sql, customer_value.sql
├── src/cohort_cltv/          config, loading, cleaning, cohorts, rfm, models, cltv,
│                             eda, viz, insights, sqlcheck, synthetic, pipeline
├── tests/                    33 tests (pytest)
├── reports/
│   └── demo/                 summary.md, insights.md, metrics.json, figures/  (SYNTHETIC)
└── outputs/                  (git-ignored) customer-level tables
```

## Quick start

```bash
git clone https://github.com/imshahidraza/infotact-2026-group7-project-cohort-retention-cltv
cd infotact-2026-group7-project-cohort-retention-cltv
make install        # or: pip install -r requirements.txt && pip install -e .

make demo           # full pipeline on the synthetic data -> reports/demo/ (about 10 seconds)
make test           # 33 tests
```

Requires Python 3.10+ (tested with pandas 2.2 and 3.0).

### Run it on the real dataset

1. Download the dataset from Kaggle (link below) and unzip it.
2. Put `events.csv` in the `data/` folder (create the folder if needed).
3. `make run` - writes charts, `summary.md`, `insights.md` and `metrics.json` to `reports/real/`, and a customer-level table to `outputs/real/` (git-ignored).
4. Refresh the notebooks so their saved outputs are real too: `make notebooks`. With `data/events.csv` present they pick the real file automatically and the banner at the top of each notebook changes from the synthetic warning to the real file name.
5. Commit `reports/real/` and the notebooks; delete `reports/demo/` if you do not want to keep the demo.

Options: `python -m cohort_cltv.pipeline --help` (`--margin` for the real gross margin, `--horizon` for CLTV months, `--holdout-weeks`, `--data` for another path).

## Demo results (SYNTHETIC DATA - illustrative only)

Full tables: [`reports/demo/summary.md`](reports/demo/summary.md) - generated insights: [`reports/demo/insights.md`](reports/demo/insights.md).

| | |
|---|---|
| ![Cohort retention heatmap](reports/demo/figures/04_cohort_retention_heatmap.png) | ![Retention curves](reports/demo/figures/05_retention_curves.png) |
| ![RFM segments](reports/demo/figures/09_rfm_segments.png) | ![Predicted CLTV by segment](reports/demo/figures/12_clv_by_segment.png) |
| ![Value concentration](reports/demo/figures/11_value_concentration.png) | ![Model holdout validation](reports/demo/figures/13_model_holdout_validation.png) |

## Quality checks

* **33 automated tests** - hand-calculated cohort matrices, partial-month handling, cleaning rules, RFM rules, concentration/Gini, BG/NBD and Gamma-Gamma parameter recovery on simulated data, forecast accuracy against a simulated future, SQL-vs-pandas equality, and an end-to-end pipeline run. CI runs them on every push.
* **Independent SQL cross-check** - the SQL cohort matrix equals the pandas matrix cell for cell, on every pipeline run.
* **Integrity assertions** in the Week 1 notebook - revenue is conserved from events to orders to transactions.
* **Charts** use a colour-vision-safe categorical palette, one measure per axis, and a visible demo/real marker.

## Assumptions and limitations

* Orders are reconstructed from purchase lines + sessions; quantity is assumed to be 1; a transaction is a customer-day.
* "First purchase" means first purchase *in the file*; if the file starts after the store opened, early cohorts mix new and existing customers.
* The **20% gross margin** used for profit CLTV is a placeholder assumption - pass the real value with `--margin`. The sensitivity table in notebook 03 shows how much the answer moves.
* The Kaggle file does not state its currency; charts use `$` for display (change `CURRENCY` in `viz.py` / `insights.py`).
* BG/NBD gives P(alive) = 1 to customers with no repeat purchase by construction, so P(alive) is only meaningful for repeat buyers.
* Recommendations in `insights.md` are rule-based hypotheses to test (A/B), not causal conclusions.

## Dataset instructions

This project uses the **ecommerce-events-history-in-electronics-store** dataset from Kaggle.

As per Infotact's GitHub guidelines, the raw dataset is **not included in this repository** to maintain proper data handling practices.

### Dataset source

Kaggle dataset:
https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-electronics-store

Expected columns: `event_time, event_type, product_id, category_id, category_code, brand, price, user_id, user_session`.

### How to use

1. Download the dataset from the Kaggle link above.
2. Create a local `data/` folder if it does not already exist.
3. Place the downloaded dataset file (`events.csv`) inside the `data/` directory.
4. Run `make run` and the notebooks using the local dataset copy.

### Note

The dataset is intentionally excluded from GitHub using `.gitignore` in compliance with Infotact Technical Internship guidelines, which prohibit uploading raw datasets to public or private repositories. Only aggregated reports and charts are committed - never customer-level rows.

## Tech stack

- Python (pandas, NumPy, SciPy)
- Jupyter Notebook
- SQL (SQLite, run from Python)
- Matplotlib
- pytest, GitHub Actions
- Git & GitHub
