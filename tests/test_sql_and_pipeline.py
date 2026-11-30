import json

import pandas as pd
import pytest

import cohort_cltv.config as config
from cohort_cltv.cohorts import cohort_analysis
from cohort_cltv.config import Dataset, resolve_dataset
from cohort_cltv.eda import cart_abandonment, funnel
from cohort_cltv.pipeline import run_analysis, write_outputs
from cohort_cltv.sqlcheck import compare_sql_with_pandas, sql_spend_deciles


def test_sql_cohort_matrix_equals_pandas(small_clean):
    _, _, _, txn = small_clean
    res = cohort_analysis(txn)
    out = compare_sql_with_pandas(txn, res)
    assert out["match"], out
    assert out["cells_compared"] >= 6


def test_sql_spend_deciles_partition_revenue(small_clean):
    _, _, _, txn = small_clean
    d = sql_spend_deciles(txn)
    assert list(d["spend_decile"]) == list(range(1, 11))
    assert d["customers"].sum() == txn["user_id"].nunique()
    assert d["revenue"].sum() == pytest.approx(txn["revenue"].sum(), rel=1e-6)
    assert d["revenue"].is_monotonic_decreasing


def test_funnel_is_nested_and_abandonment_is_a_rate(small_clean):
    events, *_ = small_clean
    f = funnel(events)
    assert f["users"].is_monotonic_decreasing and f["pct_of_viewers"].iloc[0] == 1.0
    a = cart_abandonment(events)
    assert 0 <= a["abandonment_rate"] <= 1


def test_resolve_dataset_prefers_explicit_path_and_flags_synthetic(tmp_path):
    p = tmp_path / "synthetic_events.csv"
    p.write_text("x\n")
    ds = resolve_dataset(p)
    assert ds.is_synthetic and ds.path == p
    q = tmp_path / "events.csv"
    q.write_text("x\n")
    assert resolve_dataset(q).mode == "real"
    with pytest.raises(FileNotFoundError):
        resolve_dataset(tmp_path / "missing.csv")


def test_loader_rejects_wrong_schema(tmp_path):
    from cohort_cltv.loading import load_events

    bad = tmp_path / "events.csv"
    bad.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="missing expected column"):
        load_events(bad)


def test_pipeline_end_to_end(tmp_path, monkeypatch, small_raw_events):
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(config, "OUTPUTS_DIR", tmp_path / "outputs")
    csv = tmp_path / "synthetic_events.csv"
    small_raw_events.to_csv(csv, index=False)
    res = run_analysis(Dataset(csv, "synthetic"), log=lambda *_: None)
    assert res.sql_check["match"]
    figures = write_outputs(res, log=lambda *_: None)
    rep = tmp_path / "reports" / "demo"
    assert len(figures) == 13 and all(p.exists() and p.stat().st_size > 5_000 for p in figures.values())
    insights = (rep / "insights.md").read_text()
    assert "SYNTHETIC DEMO DATA" in insights and "## Recommendations" in insights
    assert "SYNTHETIC DEMO DATA" in (rep / "summary.md").read_text()
    metrics = json.loads((rep / "metrics.json").read_text())
    assert metrics["data_mode"] == "synthetic" and metrics["sql_matches_pandas"] is True
    assert (tmp_path / "outputs" / "demo" / "customers.csv").exists()


def test_real_mode_has_no_synthetic_marking(tmp_path, monkeypatch, small_raw_events):
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(config, "OUTPUTS_DIR", tmp_path / "outputs")
    csv = tmp_path / "events.csv"
    small_raw_events.to_csv(csv, index=False)
    res = run_analysis(Dataset(csv, "real"), log=lambda *_: None)
    write_outputs(res, log=lambda *_: None)
    rep = tmp_path / "reports" / "real"
    assert "SYNTHETIC" not in (rep / "insights.md").read_text()
    assert "SYNTHETIC" not in (rep / "summary.md").read_text()
