"""FastAPI backend exposing Stock Intelligence ML, AI, comparison, tracking, and RAG endpoints."""
from __future__ import annotations

from collections import OrderedDict
from datetime import date, datetime, timezone
from decimal import Decimal
import hashlib
import math
import os
import threading
import time
from typing import Annotated, Any
import uuid

from fastapi import Body, Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import pandas as pd
import yfinance as yf

from ai_briefing import generate_ai_briefing
from api.schemas import (
    BacktestRequest,
    BriefingRequest,
    CompareRequest,
    HealthResponse,
    NewsRequest,
    RagAskRequest,
    TrackResolveRequest,
)
from comparator import align_close_prices, compute_comparison, fetch_multiple_closes
from forecast_log import (
    check_db_status,
    compute_track_record,
    fetch_forecast_history,
    get_connection,
    get_database_url,
    init_schema,
    log_forecast,
    resolve_pending_forecasts,
)
import ml_core
from ml_core import build_beginner_summary, engineer, run_backtest, train_and_evaluate
from news_sentiment import analyze_news_sentiment, detect_signal_conflict, fetch_ticker_news
from rag_filings import (
    answer_from_chunks,
    chunk_pages,
    embed_texts,
    extract_pdf_pages,
    init_rag_schema,
    list_filings,
    retrieve_chunks_keyword,
    retrieve_similar_chunks,
    store_filing_chunks,
)

MAX_DEFAULT_BODY_BYTES = 1 * 1024 * 1024
MAX_PDF_UPLOAD_BYTES = 15 * 1024 * 1024

app = FastAPI(
    title="Stock Intelligence API",
    version="1.0.0",
    max_body_size=MAX_DEFAULT_BODY_BYTES,
)

_raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
_allowed_origins = [origin.strip() for origin in _raw_origins.split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials="*" not in _allowed_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


def to_json_safe(obj: Any) -> Any:
    """Recursively convert pandas, numpy, Decimal, and date/time objects into JSON-safe values."""
    if obj is None:
        return None
    if isinstance(obj, pd.DataFrame):
        if obj.empty:
            return []
        records = obj.to_dict(orient="records")
        return [{str(k): to_json_safe(v) for k, v in row.items()} for row in records]
    if isinstance(obj, pd.Series):
        if isinstance(obj.index, pd.RangeIndex):
            return [to_json_safe(v) for v in obj.tolist()]
        return {str(to_json_safe(k)): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        return [to_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {
            (k if isinstance(k, str) else str(k)): to_json_safe(v)
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple, set)):
        return [to_json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, Decimal):
        val = float(obj)
        return val if math.isfinite(val) else None
    if obj is pd.NA or obj is pd.NaT:
        return None
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        if pd.isna(obj):
            return None
        return obj.isoformat()
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return obj


def _df_with_date(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Serialize a time-indexed DataFrame to JSON-safe records preserving a leading 'date' field."""
    if df.empty:
        return []
    out = df.copy()
    if isinstance(out.index, pd.DatetimeIndex):
        dates = [ts.strftime("%Y-%m-%d") if pd.notna(ts) else None for ts in out.index]
    else:
        dates = [to_json_safe(idx) for idx in out.index]
    out.insert(0, "date", dates)
    return to_json_safe(out)


def _df_with_index(df: pd.DataFrame, index_name: str) -> list[dict[str, Any]]:
    """Serialize a labeled DataFrame to JSON-safe records preserving its index column."""
    if df.empty:
        return []
    out = df.copy()
    out.insert(0, index_name, [to_json_safe(idx) for idx in out.index])
    return to_json_safe(out)


class _TTLCache:
    """Thread-safe bounded LRU+TTL in-process cache."""

    def __init__(self, max_size: int = 20, ttl_seconds: float = 1800.0) -> None:
        self._max_size = max_size
        self._ttl_seconds = ttl_seconds
        self._entries: OrderedDict[tuple[str, str], tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def _purge_expired(self, now: float) -> None:
        expired = [k for k, (expires_at, _) in self._entries.items() if now >= expires_at]
        for k in expired:
            del self._entries[k]

    def get(self, key: tuple[str, str]) -> Any | None:
        now = time.monotonic()
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                return None
            expires_at, value = item
            if now >= expires_at:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return value

    def set(self, key: tuple[str, str], value: Any) -> None:
        now = time.monotonic()
        with self._lock:
            self._purge_expired(now)
            if key in self._entries:
                self._entries[key] = (now + self._ttl_seconds, value)
                self._entries.move_to_end(key)
                return
            while len(self._entries) >= self._max_size:
                self._entries.popitem(last=False)
            self._entries[key] = (now + self._ttl_seconds, value)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            self._purge_expired(time.monotonic())
            return len(self._entries)


class _MemoryRagStore:
    """Thread-safe bounded in-memory RAG document store keyed by 'mem:<uuid>'."""

    def __init__(self, max_docs: int = 10) -> None:
        self._max_docs = max_docs
        self._docs: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def add(
        self,
        ticker: str,
        filename: str,
        file_hash: str,
        page_count: int,
        chunks: list[dict[str, Any]],
    ) -> tuple[str, str]:
        with self._lock:
            for existing_id, doc in self._docs.items():
                if doc["ticker"] == ticker and doc["file_hash"] == file_hash:
                    self._docs.move_to_end(existing_id)
                    return existing_id, "duplicate_skipped"
            while len(self._docs) >= self._max_docs:
                self._docs.popitem(last=False)
            doc_id = f"mem:{uuid.uuid4()}"
            self._docs[doc_id] = {
                "doc_id": doc_id,
                "ticker": ticker,
                "filename": filename,
                "file_hash": file_hash,
                "page_count": page_count,
                "chunk_count": len(chunks),
                "chunks": chunks,
                "uploaded_at": datetime.now(timezone.utc).isoformat(),
            }
            return doc_id, "indexed"

    def get(self, doc_id: str) -> dict[str, Any] | None:
        with self._lock:
            doc = self._docs.get(doc_id)
            if doc is not None:
                self._docs.move_to_end(doc_id)
            return doc

    def list_by_ticker(self, ticker: str) -> list[dict[str, Any]]:
        with self._lock:
            return [
                doc
                for doc in reversed(list(self._docs.values()))
                if doc["ticker"] == ticker
            ]

    def clear(self) -> None:
        with self._lock:
            self._docs.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._docs)


analysis_cache = _TTLCache(max_size=20, ttl_seconds=1800.0)
rag_memory_store = _MemoryRagStore(max_docs=10)


def resolve_api_key(
    x_gemini_api_key: Annotated[str | None, Header()] = None,
) -> str | None:
    """Resolve Gemini API key from X-Gemini-Api-Key header or GEMINI_API_KEY env var."""
    if isinstance(x_gemini_api_key, str) and x_gemini_api_key.strip():
        return x_gemini_api_key.strip()
    env_key = os.getenv("GEMINI_API_KEY")
    return env_key.strip() if env_key and env_key.strip() else None


def _clean_ticker(ticker: str) -> str:
    cleaned = str(ticker).strip().upper()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Ticker symbol must not be empty.")
    return cleaned


def _download_raw_ohlcv(clean_ticker: str, period: str) -> pd.DataFrame:
    try:
        raw = yf.download(
            clean_ticker,
            period=period,
            auto_adjust=True,
            ignore_tz=True,
            progress=False,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Market data provider error for '{clean_ticker}': {type(exc).__name__}: {exc}",
        ) from exc

    if raw is None or len(raw) == 0:
        raise HTTPException(
            status_code=404,
            detail=f"No market data found for ticker '{clean_ticker}' (period='{period}').",
        )
    return raw


def fetch_ohlcv(ticker: str, period: str = "5y") -> pd.DataFrame:
    """Download historical OHLCV data and normalize it via ml_core.normalize_ohlcv."""
    clean_ticker = _clean_ticker(ticker)
    raw = _download_raw_ohlcv(clean_ticker, period)
    try:
        return ml_core.normalize_ohlcv(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


_DEFAULT_FETCH_OHLCV = fetch_ohlcv


def _normalize_recent_closes(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize shorter-window Yahoo Finance history for forecast resolution."""
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        if len(df.columns.get_level_values(-1).unique()) == 1:
            df.columns = df.columns.get_level_values(0)
        elif len(df.columns.get_level_values(0).unique()) == 1:
            df.columns = df.columns.get_level_values(-1)
        else:
            raise ValueError("Multiple tickers detected. Select one ticker at a time.")
    df.columns = [str(c).strip().title() for c in df.columns]
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True).dt.tz_localize(None)
        df = df.dropna(subset=["Date"]).set_index("Date")
    if "Close" not in df.columns:
        raise ValueError("Missing Close column in downloaded market data.")
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna(subset=["Close"]).sort_index()
    if df.empty:
        raise ValueError("No valid closing prices returned.")
    return df


def get_or_train_analysis(
    ticker: str, period: str = "5y"
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Return cached (df, res, summary) for (ticker, period) or run download + training."""
    clean_ticker = _clean_ticker(ticker)
    clean_period = str(period).strip() or "5y"
    cache_key = (clean_ticker, clean_period)
    cached = analysis_cache.get(cache_key)
    if cached is not None:
        return cached

    df = fetch_ohlcv(clean_ticker, period=clean_period)
    try:
        featured = engineer(df)
        res = train_and_evaluate(featured)
        summary = build_beginner_summary(df, res, clean_ticker)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    bundle = (df, res, summary)
    analysis_cache.set(cache_key, bundle)
    return bundle


def _require_db() -> None:
    try:
        db_ok, db_msg = check_db_status()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"PostgreSQL database unavailable: {type(exc).__name__}: {exc}",
        ) from exc
    if not db_ok:
        raise HTTPException(
            status_code=503,
            detail=f"PostgreSQL database unavailable: {db_msg}",
        )


def _open_db_connection():
    try:
        return get_connection()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Could not connect to PostgreSQL: {type(exc).__name__}: {exc}",
        ) from exc


@app.get("/api/v1/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return API status along with database and Gemini environment configuration."""
    db_configured = bool(get_database_url())
    try:
        db_connected, _ = check_db_status()
    except Exception:
        db_connected = False
    gemini_key_env_set = bool((os.getenv("GEMINI_API_KEY") or "").strip())
    return HealthResponse(
        status="ok",
        version=app.version,
        db_configured=db_configured,
        db_connected=bool(db_connected),
        gemini_key_env_set=gemini_key_env_set,
    )


@app.get("/api/v1/stocks/{ticker}/analysis")
def analyze_stock(
    ticker: str,
    period: str = Query(default="5y", min_length=1, max_length=20),
) -> dict[str, Any]:
    """Run or reuse ML forecast analysis, explainability, summary, and default backtest."""
    clean_ticker = _clean_ticker(ticker)
    df, res, summary = get_or_train_analysis(clean_ticker, period=period)
    forecast = res.get("forecast", {})
    default_bt = run_backtest(res["results"])

    payload = {
        "ticker": clean_ticker,
        "as_of_date": forecast.get("last_date"),
        "last_close": forecast.get("last_close"),
        "forecast": forecast,
        "direction": {
            "winner": res.get("winner"),
            "metrics": res.get("direction"),
            "scores": res.get("scores"),
            "confusion": res.get("confusion"),
        },
        "regression": {
            "winner": res.get("reg_winner"),
            "scores": res.get("regression_scores"),
        },
        "walk_forward": res.get("walk_forward"),
        "calibration": res.get("calibration"),
        "shap": res.get("shap"),
        "beginner_summary": summary,
        "default_backtest": {
            "curve": _df_with_date(default_bt["curve"]),
            "metrics": default_bt["metrics"],
        },
        "price_history": _df_with_date(df.tail(180)),
    }
    return to_json_safe(payload)


@app.post("/api/v1/stocks/{ticker}/backtest")
def backtest_stock(
    ticker: str,
    period: str = Query(default="5y", min_length=1, max_length=20),
    payload: BacktestRequest = Body(default_factory=BacktestRequest),
) -> dict[str, Any]:
    """Simulate a thresholded long/cash strategy on cached held-out test results."""
    clean_ticker = _clean_ticker(ticker)
    _, res, _ = get_or_train_analysis(clean_ticker, period=period)
    try:
        bt = run_backtest(
            res["results"],
            cost_bps=payload.cost_bps,
            threshold=payload.threshold,
            initial_capital=payload.initial_capital,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return to_json_safe(
        {
            "ticker": clean_ticker,
            "period": period,
            "params": payload.model_dump(),
            "curve": _df_with_date(bt["curve"]),
            "metrics": bt["metrics"],
        }
    )


@app.post("/api/v1/stocks/{ticker}/briefing")
def stock_briefing(
    ticker: str,
    period: str | None = Query(default=None, min_length=1, max_length=20),
    payload: BriefingRequest = Body(default_factory=BriefingRequest),
    api_key: str | None = Depends(resolve_api_key),
) -> dict[str, Any]:
    """Generate a plain-English Gemini or deterministic fallback market briefing."""
    clean_ticker = _clean_ticker(ticker)
    effective_period = (period or payload.period).strip()
    _, res, summary = get_or_train_analysis(clean_ticker, period=effective_period)
    as_of_date = str(res.get("forecast", {}).get("last_date", ""))
    briefing = generate_ai_briefing(
        ticker=clean_ticker,
        as_of_date=as_of_date,
        summary=summary,
        res=res,
        api_key=api_key,
    )
    return to_json_safe(briefing)


@app.post("/api/v1/stocks/{ticker}/news")
def stock_news(
    ticker: str,
    period: str = Query(default="5y", min_length=1, max_length=20),
    payload: NewsRequest = Body(default_factory=NewsRequest),
    api_key: str | None = Depends(resolve_api_key),
) -> dict[str, Any]:
    """Fetch recent headlines, classify sentiment, and compare with model direction bias."""
    clean_ticker = _clean_ticker(ticker)
    _, res, summary = get_or_train_analysis(clean_ticker, period=period)
    try:
        headlines, fetch_error = fetch_ticker_news(clean_ticker, limit=payload.limit)
    except Exception as exc:
        headlines, fetch_error = [], f"{type(exc).__name__}: {exc}"

    report = analyze_news_sentiment(headlines, clean_ticker, api_key=api_key)
    agg = report["aggregate"]
    prob_up = float(summary.get("prob_up", res.get("forecast", {}).get("probability_up", 0.5)))
    conflict = detect_signal_conflict(prob_up, float(agg["avg_score"]), len(report["items"]))

    return to_json_safe(
        {
            "ticker": clean_ticker,
            "period": period,
            "fetch_error": fetch_error,
            "source": report["source"],
            "model": report["model"],
            "reason": report["reason"],
            "overall_summary": report["overall_summary"],
            "items": report["items"],
            "aggregate": agg,
            "conflict": conflict,
        }
    )


@app.post("/api/v1/compare")
def compare_stocks(payload: CompareRequest) -> dict[str, Any]:
    """Compare 2 to 3 tickers on Growth-of-100, drawdowns, metrics, and correlation."""
    price_map, errors = fetch_multiple_closes(payload.tickers, payload.start)
    try:
        aligned = align_close_prices(price_map)
        comp = compute_comparison(aligned)
    except ValueError as exc:
        if "ALL" in errors:
            raise HTTPException(status_code=502, detail=errors["ALL"]) from exc
        raise HTTPException(
            status_code=400,
            detail={"message": str(exc), "errors": errors},
        ) from exc

    return to_json_safe(
        {
            "tickers": list(aligned.columns),
            "errors": errors,
            "overlap_days": comp["overlap_days"],
            "start_date": comp["start_date"],
            "end_date": comp["end_date"],
            "normalized": _df_with_date(comp["normalized"]),
            "drawdowns": _df_with_date(comp["drawdowns"]),
            "correlation": _df_with_index(comp["correlation"], index_name="ticker"),
            "metrics": comp["metrics"],
            "diversification": comp["diversification"],
        }
    )


@app.get("/api/v1/track-record")
def get_track_record(
    ticker: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
) -> dict[str, Any]:
    """Fetch logged forecast history and computed out-of-sample track-record metrics."""
    _require_db()
    clean_ticker = ticker.strip().upper() if ticker and ticker.strip() else None
    with _open_db_connection() as conn:
        rows = fetch_forecast_history(conn, ticker=clean_ticker, limit=limit)
    return to_json_safe({"rows": rows, "metrics": compute_track_record(rows)})


@app.post("/api/v1/track-record/{ticker}/log")
def log_track_record(
    ticker: str,
    period: str = Query(default="5y", min_length=1, max_length=20),
) -> dict[str, Any]:
    """Persist the latest forecast for a ticker into PostgreSQL."""
    _require_db()
    clean_ticker = _clean_ticker(ticker)
    _, res, _ = get_or_train_analysis(clean_ticker, period=period)
    as_of_date = str(res.get("forecast", {}).get("last_date", ""))
    with _open_db_connection() as conn:
        init_schema(conn)
        logged = log_forecast(conn, clean_ticker, as_of_date, res)
    return to_json_safe(logged)


@app.post("/api/v1/track-record/{ticker}/resolve")
def resolve_track_record(
    ticker: str,
    period: str | None = Query(default=None, min_length=1, max_length=20),
    payload: TrackResolveRequest = Body(default_factory=TrackResolveRequest),
) -> dict[str, Any]:
    """Resolve pending logged forecasts against recent closing prices."""
    _require_db()
    clean_ticker = _clean_ticker(ticker)
    effective_period = (period or payload.period).strip()

    if fetch_ohlcv is not _DEFAULT_FETCH_OHLCV:
        price_df = fetch_ohlcv(clean_ticker, period=effective_period)
    else:
        raw = _download_raw_ohlcv(clean_ticker, effective_period)
        try:
            price_df = _normalize_recent_closes(raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    with _open_db_connection() as conn:
        init_schema(conn)
        summary = resolve_pending_forecasts(conn, clean_ticker, price_df)
    return to_json_safe(summary)


@app.post("/api/v1/rag/{ticker}/upload", max_body_size=MAX_PDF_UPLOAD_BYTES)
def upload_rag_document(
    ticker: str,
    file: UploadFile = File(...),
    api_key: str | None = Depends(resolve_api_key),
) -> dict[str, Any]:
    """Extract, chunk, and index a PDF filing in pgvector or bounded memory fallback."""
    clean_ticker = _clean_ticker(ticker)
    filename = (file.filename or "").strip()
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    file_bytes = file.file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")
    if len(file_bytes) > MAX_PDF_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded PDF exceeds 15 MB limit.")

    try:
        pages = extract_pdf_pages(file_bytes)
        chunks = chunk_pages(pages)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Could not read PDF file: {type(exc).__name__}: {exc}"
        ) from exc

    if not chunks:
        raise HTTPException(status_code=400, detail="No text chunks extracted from PDF.")

    try:
        db_ok, _ = check_db_status()
    except Exception:
        db_ok = False

    if db_ok and api_key:
        try:
            embeddings = embed_texts([c["content"] for c in chunks], api_key=api_key)
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Failed to generate embeddings: {type(exc).__name__}: {exc}",
            ) from exc

        with _open_db_connection() as conn:
            init_rag_schema(conn)
            store_res = store_filing_chunks(
                conn, clean_ticker, filename, file_bytes, chunks, embeddings
            )
            raw_doc_id = store_res.get("doc_id")
            if raw_doc_id is None and store_res.get("file_hash"):
                matching = [
                    d
                    for d in list_filings(conn, ticker=clean_ticker)
                    if d.get("file_hash") == store_res["file_hash"]
                ]
                if matching:
                    raw_doc_id = matching[0]["id"]
        doc_id = f"db:{raw_doc_id}" if raw_doc_id is not None else None
        return to_json_safe(
            {
                "doc_id": doc_id,
                "mode": "pgvector",
                "filename": filename,
                "page_count": len(pages),
                "chunk_count": store_res.get("chunk_count", len(chunks)),
                "status": store_res.get("status", "indexed"),
            }
        )

    file_hash = hashlib.sha256(file_bytes).hexdigest()
    doc_id, status = rag_memory_store.add(
        ticker=clean_ticker,
        filename=filename,
        file_hash=file_hash,
        page_count=len(pages),
        chunks=chunks,
    )
    return to_json_safe(
        {
            "doc_id": doc_id,
            "mode": "memory",
            "filename": filename,
            "page_count": len(pages),
            "chunk_count": len(chunks),
            "status": status,
        }
    )


@app.get("/api/v1/rag/{ticker}/documents")
def list_rag_documents(ticker: str) -> dict[str, Any]:
    """List indexed pgvector and in-memory PDF documents for a ticker."""
    clean_ticker = _clean_ticker(ticker)
    documents: list[dict[str, Any]] = []

    try:
        db_ok, _ = check_db_status()
    except Exception:
        db_ok = False

    if db_ok:
        try:
            with get_connection() as conn:
                pg_docs = list_filings(conn, ticker=clean_ticker)
            for d in pg_docs:
                documents.append(
                    {
                        "doc_id": f"db:{d['id']}",
                        "mode": "pgvector",
                        "ticker": d["ticker"],
                        "filename": d["filename"],
                        "file_hash": d.get("file_hash"),
                        "page_count": int(d["page_count"]),
                        "chunk_count": int(d["chunk_count"]),
                        "uploaded_at": d.get("uploaded_at"),
                    }
                )
        except Exception:
            pass

    for mem_doc in rag_memory_store.list_by_ticker(clean_ticker):
        documents.append(
            {
                "doc_id": mem_doc["doc_id"],
                "mode": "memory",
                "ticker": mem_doc["ticker"],
                "filename": mem_doc["filename"],
                "file_hash": mem_doc["file_hash"],
                "page_count": mem_doc["page_count"],
                "chunk_count": mem_doc["chunk_count"],
                "uploaded_at": mem_doc["uploaded_at"],
            }
        )

    return to_json_safe({"ticker": clean_ticker, "documents": documents})


@app.post("/api/v1/rag/{ticker}/ask")
def ask_rag_document(
    ticker: str,
    payload: RagAskRequest,
    api_key: str | None = Depends(resolve_api_key),
) -> dict[str, Any]:
    """Retrieve matching excerpts from pgvector or memory and answer with page citations."""
    clean_ticker = _clean_ticker(ticker)
    doc_id = payload.doc_id

    if doc_id.startswith("db:"):
        raw_id = doc_id[3:].strip()
        try:
            pg_doc_id = int(raw_id)
        except ValueError as exc:
            raise HTTPException(
                status_code=400, detail=f"Invalid pgvector doc_id '{doc_id}'."
            ) from exc

        _require_db()
        if not api_key:
            raise HTTPException(
                status_code=503,
                detail="Gemini API key is required for pgvector embedding retrieval.",
            )
        try:
            q_emb = embed_texts([payload.question], api_key=api_key)[0]
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Failed to embed question: {type(exc).__name__}: {exc}",
            ) from exc

        with _open_db_connection() as conn:
            retrieved = retrieve_similar_chunks(conn, pg_doc_id, q_emb, top_k=payload.top_k)
    elif doc_id.startswith("mem:"):
        mem_doc = rag_memory_store.get(doc_id)
        if mem_doc is None or mem_doc["ticker"] != clean_ticker:
            raise HTTPException(
                status_code=404,
                detail=f"Document '{doc_id}' not found for ticker '{clean_ticker}'.",
            )
        retrieved = retrieve_chunks_keyword(
            mem_doc["chunks"], payload.question, top_k=payload.top_k
        )
    else:
        raise HTTPException(
            status_code=400,
            detail="doc_id must start with 'db:' or 'mem:'.",
        )

    answer_res = answer_from_chunks(
        payload.question, retrieved, clean_ticker, api_key=api_key
    )
    return to_json_safe(
        {
            "doc_id": doc_id,
            "ticker": clean_ticker,
            **answer_res,
        }
    )
