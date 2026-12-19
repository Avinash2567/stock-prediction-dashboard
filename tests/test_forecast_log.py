from datetime import date
import numpy as np
import pandas as pd
import pytest

from forecast_log import (
    check_db_status,
    compute_track_record,
    extract_forecast_record,
    log_forecast,
    resolve_pending_forecasts,
)
from ml_core import engineer, normalize_ohlcv, train_and_evaluate


def _sample_ohlcv(n=650):
    rng = np.random.default_rng(42)
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
    opening = prices * (1.0 + rng.normal(0.0, 0.002, n))
    return pd.DataFrame(
        {
            "Date": pd.bdate_range("2022-01-01", periods=n),
            "Open": opening,
            "High": np.maximum(opening, prices) * 1.004,
            "Low": np.minimum(opening, prices) * 0.996,
            "Close": prices,
            "Volume": rng.integers(100000, 5000000, n),
        }
    )


class _FakeCursor:
    def __init__(self, fetchone_values=None, fetchall_values=None):
        self.fetchone_values = list(fetchone_values or [])
        self.fetchall_values = list(fetchall_values or [])
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, sql, params=None):
        self.executed.append((sql, params))

    def fetchone(self):
        if self.fetchone_values:
            return self.fetchone_values.pop(0)
        return None

    def fetchall(self):
        return list(self.fetchall_values)


class _FakeConn:
    def __init__(self, cursor):
        self._cursor = cursor
        self.commits = 0

    def cursor(self):
        return self._cursor

    def commit(self):
        self.commits += 1


def test_extract_forecast_record_matches_pipeline():
    feat = engineer(normalize_ohlcv(_sample_ohlcv(650)))
    res = train_and_evaluate(feat)
    rec = extract_forecast_record("aapl", res["forecast"]["last_date"], res)

    assert rec["ticker"] == "AAPL"
    assert rec["as_of_date"] == res["forecast"]["last_date"]
    assert rec["model_name"] == res["winner"]
    assert 0.0 <= rec["prob_up"] <= 1.0
    assert rec["predicted_up"] == (1 if rec["prob_up"] >= 0.5 else 0)
    assert rec["last_close"] == pytest.approx(res["forecast"]["last_close"])
    assert rec["forecast_close"] == pytest.approx(res["forecast"]["next_close"])
    assert rec["predicted_return"] == pytest.approx(res["forecast"]["predicted_return"])


def test_log_forecast_insert_and_duplicate_skip():
    res = {
        "winner": "XGBoost",
        "forecast": {
            "last_date": "2026-01-15",
            "last_close": 210.0,
            "probability_up": 0.62,
            "next_close": 211.5,
            "predicted_return": 0.0071,
        },
    }
    cur_insert = _FakeCursor(fetchone_values=[(42,)])
    conn_insert = _FakeConn(cur_insert)
    out1 = log_forecast(conn_insert, "AAPL", "2026-01-15", res)
    assert out1["status"] == "inserted"
    assert out1["id"] == 42
    assert conn_insert.commits == 1
    assert "ON CONFLICT (ticker, as_of_date, model_name) DO NOTHING" in cur_insert.executed[0][0]

    cur_dup = _FakeCursor(fetchone_values=[None])
    conn_dup = _FakeConn(cur_dup)
    out2 = log_forecast(conn_dup, "AAPL", "2026-01-15", res)
    assert out2["status"] == "duplicate_skipped"
    assert out2["id"] is None
    assert conn_dup.commits == 1


def test_resolve_pending_uses_strictly_later_date():
    pending_rows = [
        (1, date(2025, 1, 6), 0.60, 1, 100.0),
        (2, date(2025, 1, 8), 0.40, 0, 103.0),
    ]
    cur = _FakeCursor(fetchall_values=pending_rows)
    conn = _FakeConn(cur)

    price_df = pd.DataFrame(
        {"Close": [100.0, 105.0, 103.0]},
        index=pd.to_datetime(["2025-01-06", "2025-01-07", "2025-01-08"]),
    )
    summary = resolve_pending_forecasts(conn, "AAPL", price_df)
    assert summary == {"checked": 2, "resolved": 1, "still_pending": 1}
    assert conn.commits == 1

    # First executed is SELECT, second is UPDATE for id=1 using 2025-01-07 (close=105.0)
    assert len(cur.executed) == 2
    _, update_params = cur.executed[1]
    actual_d, actual_close, actual_ret, actual_up, is_correct, brier_err, row_id = update_params
    assert actual_d == date(2025, 1, 7)
    assert actual_close == pytest.approx(105.0)
    assert actual_ret == pytest.approx(0.05)
    assert actual_up == 1
    assert is_correct is True
    assert brier_err == pytest.approx((0.60 - 1.0) ** 2)
    assert row_id == 1


def test_compute_track_record_metrics():
    empty = compute_track_record([])
    assert empty == {
        "total_logged": 0,
        "resolved_count": 0,
        "pending_count": 0,
        "live_accuracy": None,
        "mean_brier": None,
        "up_calls": 0,
        "down_calls": 0,
    }

    rows = [
        {"predicted_up": 1, "actual_close": 105.0, "is_correct": True, "brier_error": 0.16},
        {"predicted_up": 0, "actual_close": 102.0, "is_correct": False, "brier_error": 0.36},
        {"predicted_up": 1, "actual_close": None, "is_correct": None, "brier_error": None},
    ]
    stats = compute_track_record(rows)
    assert stats["total_logged"] == 3
    assert stats["resolved_count"] == 2
    assert stats["pending_count"] == 1
    assert stats["live_accuracy"] == pytest.approx(0.5)
    assert stats["mean_brier"] == pytest.approx(0.26)
    assert stats["up_calls"] == 2
    assert stats["down_calls"] == 1


def test_check_db_status_without_url(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    ok, msg = check_db_status(None)
    assert ok is False
    assert msg == "DATABASE_URL not set"
