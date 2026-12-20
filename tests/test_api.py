"""Offline integration tests for Stock Intelligence FastAPI endpoints."""
from __future__ import annotations

from datetime import date
import json

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

import api.main as api_main
from api.main import analysis_cache, app, rag_memory_store
import ml_core


def _sample_ohlcv(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
    opening = prices * (1.0 + rng.normal(0.0, 0.002, n))
    dates = pd.bdate_range("2023-01-01", periods=n)
    return pd.DataFrame(
        {
            "Open": opening,
            "High": np.maximum(opening, prices) * 1.004,
            "Low": np.minimum(opening, prices) * 0.996,
            "Close": prices,
            "Volume": rng.integers(100000, 5000000, n),
        },
        index=dates,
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

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def cursor(self):
        return self._cursor

    def commit(self):
        self.commits += 1


@pytest.fixture(autouse=True)
def _clear_api_state():
    analysis_cache.clear()
    rag_memory_store.clear()
    yield
    analysis_cache.clear()
    rag_memory_store.clear()


client = TestClient(app)


def test_health_endpoint(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(api_main, "check_db_status", lambda: (False, "DATABASE_URL not set"))

    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body == {
        "status": "ok",
        "version": "1.0.0",
        "db_configured": False,
        "db_connected": False,
        "gemini_key_env_set": False,
    }

    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@localhost:5433/stockdb")
    monkeypatch.setenv("GEMINI_API_KEY", "test-env-key")
    monkeypatch.setattr(api_main, "check_db_status", lambda: (True, "Connected"))

    resp_up = client.get("/api/v1/health")
    assert resp_up.status_code == 200
    assert resp_up.json() == {
        "status": "ok",
        "version": "1.0.0",
        "db_configured": True,
        "db_connected": True,
        "gemini_key_env_set": True,
    }


def test_analysis_and_backtest_routes_json_safe(monkeypatch):
    sample_df = _sample_ohlcv(400)
    download_calls = {"count": 0}

    def _fake_download(ticker, **kwargs):
        download_calls["count"] += 1
        return sample_df.copy()

    orig_train = ml_core.train_and_evaluate

    def _train_with_non_finite(featured):
        res = orig_train(featured)
        res["scores"].loc[0, "Test Brier"] = np.inf
        res["shap"]["base_value"] = float("nan")
        res["forecast"]["predicted_return"] = float("inf")
        return res

    monkeypatch.setattr(api_main.yf, "download", _fake_download)
    monkeypatch.setattr(api_main, "train_and_evaluate", _train_with_non_finite)

    analysis_resp = client.get("/api/v1/stocks/aapl/analysis?period=5y")
    assert analysis_resp.status_code == 200
    assert download_calls["count"] == 1

    # Ensure strict JSON serialization (no NaN/Infinity tokens)
    json.loads(analysis_resp.text, parse_constant=lambda c: pytest.fail(f"Non-JSON constant: {c}"))
    payload = analysis_resp.json()

    expected_keys = {
        "ticker",
        "as_of_date",
        "last_close",
        "forecast",
        "direction",
        "regression",
        "walk_forward",
        "calibration",
        "shap",
        "beginner_summary",
        "default_backtest",
        "price_history",
    }
    assert expected_keys.issubset(payload.keys())
    assert payload["ticker"] == "AAPL"
    assert len(payload["price_history"]) == 180
    assert payload["direction"]["scores"][0]["Test Brier"] is None
    assert payload["shap"]["base_value"] is None
    assert payload["forecast"]["predicted_return"] is None

    # Cache should be reused for backtest without triggering another download
    bt_resp = client.post(
        "/api/v1/stocks/AAPL/backtest?period=5y",
        json={"cost_bps": 15.0, "threshold": 0.55, "initial_capital": 25000.0},
    )
    assert bt_resp.status_code == 200
    assert download_calls["count"] == 1
    bt_data = bt_resp.json()
    assert "curve" in bt_data and len(bt_data["curve"]) > 0
    assert "metrics" in bt_data and "sharpe" in bt_data["metrics"]

    # Range validation rejects invalid cost_bps
    bad_neg = client.post("/api/v1/stocks/AAPL/backtest?period=5y", json={"cost_bps": -1.0})
    assert bad_neg.status_code == 422
    bad_high = client.post("/api/v1/stocks/AAPL/backtest?period=5y", json={"cost_bps": 5000.0})
    assert bad_high.status_code == 422


def test_briefing_and_news_routes_fallback(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    sample_df = _sample_ohlcv(360)
    monkeypatch.setattr(api_main.yf, "download", lambda *a, **kw: sample_df.copy())

    # Fast deterministic training stub so this test stays lightweight
    dates = pd.bdate_range("2024-01-01", periods=10)
    fake_res = {
        "winner": "XGBoost",
        "reg_winner": "Linear Regression",
        "direction": {"Accuracy": 0.56, "Balanced_Accuracy": 0.55, "Precision": 0.57, "Recall": 0.60, "F1": 0.58},
        "scores": pd.DataFrame([{"Model": "XGBoost", "Validation accuracy": 0.55, "Test accuracy": 0.56, "Test F1": 0.58, "Test Brier": 0.24}]),
        "regression_scores": pd.DataFrame([{"Model": "Linear Regression", "Validation MAE": 1.1, "Test MAE": 1.2, "Test RMSE": 1.5, "Test R²": 0.9}]),
        "confusion": np.array([[2, 1], [1, 6]]),
        "results": pd.DataFrame(
            {"prob_up": [0.60] * 10, "target_return": [0.005, -0.002] * 5},
            index=dates,
        ),
        "forecast": {
            "last_date": "2024-06-01",
            "last_close": 120.0,
            "probability_up": 0.60,
            "next_close": 121.0,
            "predicted_return": 0.0083,
        },
        "walk_forward": pd.DataFrame(),
        "calibration": None,
        "shap": {
            "base_value": 0.0,
            "output_space": "log-odds",
            "local": pd.DataFrame([{"feature": "ret_5", "value": 0.02, "shap_value": 0.15}]),
            "global": pd.DataFrame([{"feature": "ret_5", "mean_abs_shap": 0.12}]),
        },
    }
    monkeypatch.setattr(api_main, "train_and_evaluate", lambda feat: fake_res)

    briefing_resp = client.post("/api/v1/stocks/AAPL/briefing?period=5y")
    assert briefing_resp.status_code == 200
    b_data = briefing_resp.json()
    assert b_data["source"] == "deterministic_fallback"
    assert b_data["guardrail_ok"] is True
    assert b_data["briefing"]["headline"]

    sample_headlines = [
        {
            "title": "Company beats profit estimates with record growth",
            "summary": "Strong quarter results.",
            "url": "https://example.com/1",
            "pub_date": "2024-06-01",
            "publisher": "Reuters",
        },
        {
            "title": "Regulators open probe after guidance cut",
            "summary": "Uncertainty weighs on shares.",
            "url": "https://example.com/2",
            "pub_date": "2024-05-31",
            "publisher": "AP",
        },
    ]
    monkeypatch.setattr(api_main, "fetch_ticker_news", lambda ticker, limit=8: (sample_headlines[:limit], None))

    news_resp = client.post("/api/v1/stocks/AAPL/news?period=5y", json={"limit": 8})
    assert news_resp.status_code == 200
    n_data = news_resp.json()
    assert n_data["source"] == "keyword_fallback"
    assert n_data["fetch_error"] is None
    assert len(n_data["items"]) == 2
    assert "aggregate" in n_data and "conflict" in n_data

    # Verify Yahoo news fetch errors are handled cleanly without 500
    monkeypatch.setattr(api_main, "fetch_ticker_news", lambda ticker, limit=8: ([], "RuntimeError: 429"))
    news_err_resp = client.post("/api/v1/stocks/AAPL/news?period=5y")
    assert news_err_resp.status_code == 200
    err_data = news_err_resp.json()
    assert err_data["fetch_error"] == "RuntimeError: 429"
    assert err_data["source"] == "no_news"
    assert err_data["conflict"]["status"] == "No News"

    # Verify X-Gemini-Api-Key header passes key to helpers (while query param is ignored)
    seen_keys = {}

    def _spy_briefing(ticker, as_of_date, summary, res, api_key=None):
        seen_keys["briefing"] = api_key
        return {
            "source": "gemini",
            "model": "gemini-test",
            "reason": None,
            "briefing": {"headline": "Test"},
            "guardrail_ok": True,
        }

    def _spy_news(headlines, ticker, api_key=None):
        seen_keys["news"] = api_key
        return {
            "source": "gemini",
            "model": "gemini-test",
            "reason": None,
            "overall_summary": "Neutral",
            "items": [],
            "aggregate": {"avg_score": 0.0, "label": "Mixed / Neutral", "positive": 0, "neutral": 0, "negative": 0},
        }

    monkeypatch.setattr(api_main, "generate_ai_briefing", _spy_briefing)
    monkeypatch.setattr(api_main, "analyze_news_sentiment", _spy_news)

    client.post(
        "/api/v1/stocks/AAPL/briefing?period=5y&x_gemini_api_key=bad-query",
        headers={"X-Gemini-Api-Key": "header-secret-key"},
    )
    client.post(
        "/api/v1/stocks/AAPL/news?period=5y",
        headers={"X-Gemini-Api-Key": "header-secret-key"},
    )
    assert seen_keys == {"briefing": "header-secret-key", "news": "header-secret-key"}


def test_compare_route_validation_and_success(monkeypatch):
    bad_one = client.post("/api/v1/compare", json={"tickers": ["AAPL"]})
    assert bad_one.status_code == 422

    bad_four = client.post("/api/v1/compare", json={"tickers": ["AAPL", "MSFT", "GOOGL", "NVDA"]})
    assert bad_four.status_code == 422

    dates = pd.bdate_range("2023-01-01", periods=50)
    price_map = {
        "AAPL": pd.Series(np.linspace(100.0, 125.0, 50), index=dates),
        "MSFT": pd.Series(np.linspace(200.0, 230.0, 50), index=dates),
    }
    monkeypatch.setattr(
        api_main,
        "fetch_multiple_closes",
        lambda tickers, start: (price_map, {}),
    )

    ok_resp = client.post(
        "/api/v1/compare",
        json={"tickers": ["aapl", "msft"], "start": "2023-01-01"},
    )
    assert ok_resp.status_code == 200
    data = ok_resp.json()
    assert data["tickers"] == ["AAPL", "MSFT"]
    assert data["errors"] == {}
    assert len(data["normalized"]) == 50
    assert data["normalized"][0]["AAPL"] == pytest.approx(100.0)
    assert data["normalized"][0]["MSFT"] == pytest.approx(100.0)
    assert "label" in data["diversification"]
    assert "avg_corr" in data["diversification"]


def test_track_record_returns_503_when_db_down(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(api_main, "check_db_status", lambda: (False, "DATABASE_URL not set"))

    assert client.get("/api/v1/track-record").status_code == 503
    assert client.post("/api/v1/track-record/AAPL/log").status_code == 503
    assert client.post("/api/v1/track-record/AAPL/resolve").status_code == 503


def test_rag_upload_rejects_non_pdf_and_memory_ask_flow(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(api_main, "check_db_status", lambda: (False, "DATABASE_URL not set"))

    bad_ext = client.post(
        "/api/v1/rag/AAPL/upload",
        files={"file": ("notes.txt", b"plain text", "text/plain")},
    )
    assert bad_ext.status_code == 400

    monkeypatch.setattr(
        api_main,
        "extract_pdf_pages",
        lambda raw: [
            {"page": 1, "text": "Apple fiscal revenue grew 14% to $96 billion."},
            {"page": 2, "text": "Gross margin reached 46.2% on strong services growth."},
        ],
    )

    upload_resp = client.post(
        "/api/v1/rag/aapl/upload",
        files={"file": ("apple_10k.pdf", b"%PDF-1.4 mock-bytes", "application/pdf")},
    )
    assert upload_resp.status_code == 200
    up_data = upload_resp.json()
    assert up_data["mode"] == "memory"
    assert up_data["doc_id"].startswith("mem:")
    assert up_data["filename"] == "apple_10k.pdf"
    assert up_data["page_count"] == 2
    assert up_data["chunk_count"] >= 2
    assert up_data["status"] == "indexed"

    docs_resp = client.get("/api/v1/rag/AAPL/documents")
    assert docs_resp.status_code == 200
    docs = docs_resp.json()["documents"]
    assert len(docs) == 1
    assert docs[0]["doc_id"] == up_data["doc_id"]
    assert docs[0]["mode"] == "memory"

    ask_resp = client.post(
        "/api/v1/rag/AAPL/ask",
        json={
            "doc_id": up_data["doc_id"],
            "question": "What were fiscal revenue and gross margin?",
            "top_k": 4,
        },
    )
    assert ask_resp.status_code == 200
    ans = ask_resp.json()
    assert ans["source"] == "extractive_fallback"
    assert ans["grounded"] is True
    assert len(ans["citations"]) >= 1
    assert all(cit["page"] in {1, 2} for cit in ans["citations"])

    missing_resp = client.post(
        "/api/v1/rag/AAPL/ask",
        json={"doc_id": "mem:nonexistent", "question": "Revenue?"},
    )
    assert missing_resp.status_code == 404


def test_track_record_and_rag_pgvector_mocked(monkeypatch):
    monkeypatch.setattr(api_main, "check_db_status", lambda: (True, "Connected"))

    # Track record GET, LOG, RESOLVE with fake DB connection
    history_rows = [
        {
            "id": 1,
            "ticker": "AAPL",
            "as_of_date": date(2025, 1, 6),
            "model_name": "XGBoost",
            "prob_up": 0.62,
            "predicted_up": 1,
            "predicted_return": 0.01,
            "last_close": 100.0,
            "forecast_close": 101.0,
            "actual_date": date(2025, 1, 7),
            "actual_close": 102.0,
            "actual_return": 0.02,
            "actual_up": 1,
            "is_correct": True,
            "brier_error": 0.1444,
            "logged_at": pd.Timestamp("2025-01-06T21:00:00Z"),
            "resolved_at": pd.Timestamp("2025-01-07T21:00:00Z"),
        }
    ]
    monkeypatch.setattr(api_main, "get_connection", lambda: _FakeConn(_FakeCursor()))
    monkeypatch.setattr(api_main, "fetch_forecast_history", lambda conn, ticker=None, limit=100: history_rows)

    tr_resp = client.get("/api/v1/track-record?ticker=AAPL&limit=100")
    assert tr_resp.status_code == 200
    tr_data = tr_resp.json()
    assert len(tr_data["rows"]) == 1
    assert tr_data["metrics"]["resolved_count"] == 1
    assert tr_data["metrics"]["live_accuracy"] == pytest.approx(1.0)

    # Log with mocked analysis + fake DB connection
    monkeypatch.setattr(
        api_main,
        "get_or_train_analysis",
        lambda ticker, period="5y": (
            _sample_ohlcv(320),
            {"winner": "XGBoost", "forecast": {"last_date": "2025-01-06", "last_close": 100.0, "probability_up": 0.6}},
            {},
        ),
    )
    monkeypatch.setattr(api_main, "init_schema", lambda conn: None)
    monkeypatch.setattr(
        api_main,
        "log_forecast",
        lambda conn, ticker, as_of_date, res: {
            "status": "inserted",
            "id": 42,
            "ticker": ticker,
            "as_of_date": as_of_date,
            "model_name": res["winner"],
        },
    )
    log_resp = client.post("/api/v1/track-record/AAPL/log?period=5y")
    assert log_resp.status_code == 200
    assert log_resp.json()["status"] == "inserted"
    assert log_resp.json()["id"] == 42

    # Resolve with 6mo (~126 rows < 300) should work without triggering 300-row ML validation
    short_df = _sample_ohlcv(126)
    monkeypatch.setattr(api_main.yf, "download", lambda *a, **kw: short_df.copy())
    monkeypatch.setattr(
        api_main,
        "resolve_pending_forecasts",
        lambda conn, ticker, price_df: {"checked": 1, "resolved": 1, "still_pending": 0},
    )
    res_resp = client.post("/api/v1/track-record/AAPL/resolve")
    assert res_resp.status_code == 200
    assert res_resp.json() == {"checked": 1, "resolved": 1, "still_pending": 0}

    # RAG pgvector path requires key for db: ask and works when key is provided
    no_key_ask = client.post(
        "/api/v1/rag/AAPL/ask",
        json={"doc_id": "db:7", "question": "What was revenue?"},
    )
    assert no_key_ask.status_code == 503

    monkeypatch.setattr(api_main, "extract_pdf_pages", lambda raw: [{"page": 1, "text": "Revenue rose 15%."}])
    monkeypatch.setattr(api_main, "embed_texts", lambda texts, api_key=None: [[0.1] * 768 for _ in texts])
    monkeypatch.setattr(api_main, "init_rag_schema", lambda conn: None)
    monkeypatch.setattr(
        api_main,
        "store_filing_chunks",
        lambda conn, ticker, filename, file_bytes, chunks, embeddings: {
            "status": "indexed",
            "doc_id": 7,
            "file_hash": "abc",
            "chunk_count": len(chunks),
        },
    )
    pg_up = client.post(
        "/api/v1/rag/AAPL/upload",
        files={"file": ("filing.pdf", b"%PDF-1.4 pg", "application/pdf")},
        headers={"X-Gemini-Api-Key": "pg-key"},
    )
    assert pg_up.status_code == 200
    assert pg_up.json()["mode"] == "pgvector"
    assert pg_up.json()["doc_id"] == "db:7"

    monkeypatch.setattr(
        api_main,
        "retrieve_similar_chunks",
        lambda conn, doc_id, q_emb, top_k=4: [{"page": 1, "chunk_index": 0, "content": "Revenue rose 15%.", "similarity": 0.92}],
    )
    monkeypatch.setattr(
        api_main,
        "answer_from_chunks",
        lambda q, chunks, ticker, api_key=None: {
            "source": "gemini",
            "model": "gemini-test",
            "reason": None,
            "answer": "Revenue rose 15%.",
            "grounded": True,
            "citations": [{"page": 1, "quote": "Revenue rose 15%."}],
            "retrieved_chunks": chunks,
        },
    )
    pg_ask = client.post(
        "/api/v1/rag/AAPL/ask",
        json={"doc_id": "db:7", "question": "What happened to revenue?"},
        headers={"X-Gemini-Api-Key": "pg-key"},
    )
    assert pg_ask.status_code == 200
    assert pg_ask.json()["grounded"] is True
    assert pg_ask.json()["citations"] == [{"page": 1, "quote": "Revenue rose 15%."}]
