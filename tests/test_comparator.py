import numpy as np
import pandas as pd
import pytest

import comparator
from comparator import align_close_prices, compute_comparison, fetch_multiple_closes


def test_align_handles_misaligned_dates_and_tz():
    d1 = pd.bdate_range("2024-01-01", periods=45, tz="US/Eastern")
    d2 = pd.bdate_range("2024-01-03", periods=45)
    # Remove one holiday from d2 so dates differ
    d2 = d2.delete(5)
    s1 = pd.Series(np.linspace(100.0, 120.0, len(d1)), index=d1)
    s2 = pd.Series(np.linspace(200.0, 230.0, len(d2)), index=d2)

    aligned = align_close_prices({"AAPL": s1, "RELIANCE.NS": s2})
    assert aligned.index.tz is None
    assert list(aligned.columns) == ["AAPL", "RELIANCE.NS"]
    expected_dates = d1.tz_localize(None).intersection(d2)
    assert len(aligned) == len(expected_dates)
    assert len(aligned) >= 30


def test_align_rejects_insufficient_data():
    d = pd.bdate_range("2024-01-01", periods=40)
    s1 = pd.Series(np.linspace(100.0, 110.0, 40), index=d)
    with pytest.raises(ValueError, match="2 valid price series"):
        align_close_prices({"AAPL": s1})

    d_short = pd.bdate_range("2024-01-01", periods=20)
    s_short_1 = pd.Series(np.linspace(100.0, 105.0, 20), index=d_short)
    s_short_2 = pd.Series(np.linspace(200.0, 210.0, 20), index=d_short)
    with pytest.raises(ValueError, match="30 overlapping"):
        align_close_prices({"A": s_short_1, "B": s_short_2})


def test_comparison_metrics_and_growth_of_100():
    dates = pd.bdate_range("2024-01-01", periods=60)
    up = pd.Series(100.0 * np.cumprod(np.full(60, 1.005)), index=dates)
    up.iloc[0] = 100.0
    down = pd.Series(200.0 * np.cumprod(np.full(60, 0.995)), index=dates)
    down.iloc[0] = 200.0
    # Add a dip in up so max drawdown is negative
    up.iloc[30] = up.iloc[29] * 0.92

    df = align_close_prices({"UP": up, "DOWN": down})
    comp = compute_comparison(df)

    assert np.allclose(comp["normalized"].iloc[0].to_numpy(), 100.0)
    metrics = comp["metrics"].set_index("Ticker")
    assert metrics.loc["UP", "Total Return (%)"] > 0.0
    assert metrics.loc["DOWN", "Total Return (%)"] < 0.0
    assert metrics.loc["UP", "Max Drawdown (%)"] < 0.0
    assert metrics.loc["DOWN", "Max Drawdown (%)"] < 0.0
    assert np.isfinite(metrics["CAGR (%)"]).all()
    assert np.isfinite(metrics["Sharpe"]).all()


def test_correlation_and_diversification_buckets():
    dates = pd.bdate_range("2024-01-01", periods=80)
    rng = np.random.default_rng(7)
    r1 = rng.normal(0.0005, 0.01, len(dates))
    r2 = r1 + rng.normal(0.0, 0.0005, len(dates))
    s1 = pd.Series(100.0 * np.exp(np.cumsum(r1)), index=dates)
    s2 = pd.Series(150.0 * np.exp(np.cumsum(r2)), index=dates)

    high_comp = compute_comparison(align_close_prices({"A": s1, "B": s2}))
    assert high_comp["diversification"]["label"] == "High Overlap"
    assert high_comp["diversification"]["avg_corr"] > 0.90

    # Opposing returns give negative correlation -> Distinct Movers
    s_neg = pd.Series(100.0 * np.exp(np.cumsum(-r1)), index=dates)
    distinct_comp = compute_comparison(align_close_prices({"A": s1, "C": s_neg}))
    assert distinct_comp["diversification"]["label"] == "Distinct Movers"
    assert distinct_comp["diversification"]["avg_corr"] < 0.30


def test_fetch_multiple_closes_error_resilience(monkeypatch):
    def _raise_download(*args, **kwargs):
        raise RuntimeError("429")

    monkeypatch.setattr(comparator.yf, "download", _raise_download)
    pmap, errs = fetch_multiple_closes(["AAPL", "MSFT"], "2024-01-01")
    assert pmap == {}
    assert "ALL" in errs and "RuntimeError" in errs["ALL"]

    dates = pd.bdate_range("2024-01-01", periods=40)
    cols = pd.MultiIndex.from_tuples([("AAPL", "Close"), ("BAD", "Close")])
    partial_df = pd.DataFrame(
        {
            ("AAPL", "Close"): np.linspace(100.0, 120.0, 40),
            ("BAD", "Close"): [np.nan] * 40,
        },
        index=dates,
        columns=cols,
    )
    monkeypatch.setattr(comparator.yf, "download", lambda *a, **kw: partial_df)
    pmap2, errs2 = fetch_multiple_closes(["AAPL", "BAD", "MISSING"], "2024-01-01")
    assert "AAPL" in pmap2 and len(pmap2["AAPL"]) == 40
    assert "BAD" in errs2
    assert "MISSING" in errs2
