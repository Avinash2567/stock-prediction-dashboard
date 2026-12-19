"""PostgreSQL forecast logging and out-of-sample resolution helpers."""
from __future__ import annotations

from datetime import date, datetime
import os

import pandas as pd

HISTORY_COLUMNS = [
    "id",
    "ticker",
    "as_of_date",
    "model_name",
    "prob_up",
    "predicted_up",
    "predicted_return",
    "last_close",
    "forecast_close",
    "actual_date",
    "actual_close",
    "actual_return",
    "actual_up",
    "is_correct",
    "brier_error",
    "logged_at",
    "resolved_at",
]


def get_database_url(database_url: str | None = None) -> str | None:
    """Resolve DATABASE_URL from explicit argument or environment."""
    if database_url and str(database_url).strip():
        return str(database_url).strip()
    env_url = os.getenv("DATABASE_URL")
    return env_url.strip() if env_url and env_url.strip() else None


def get_connection(database_url: str | None = None):
    """Open a psycopg connection to the configured Postgres instance."""
    url = get_database_url(database_url)
    if not url:
        raise ValueError("DATABASE_URL not set")
    import psycopg

    return psycopg.connect(url, connect_timeout=3)


def check_db_status(database_url: str | None = None) -> tuple[bool, str]:
    """Verify database connectivity without crashing if offline."""
    url = get_database_url(database_url)
    if not url:
        return False, "DATABASE_URL not set"
    try:
        import psycopg

        with psycopg.connect(url, connect_timeout=3) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
                cur.fetchone()
        return True, "Connected"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def init_schema(conn) -> None:
    """Ensure pgvector extension and forecast_log table exist."""
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS forecast_log (
                id BIGSERIAL PRIMARY KEY,
                ticker TEXT NOT NULL,
                as_of_date DATE NOT NULL,
                model_name TEXT NOT NULL,
                prob_up DOUBLE PRECISION NOT NULL,
                predicted_up INTEGER NOT NULL,
                predicted_return DOUBLE PRECISION,
                last_close DOUBLE PRECISION NOT NULL,
                forecast_close DOUBLE PRECISION,
                actual_date DATE,
                actual_close DOUBLE PRECISION,
                actual_return DOUBLE PRECISION,
                actual_up INTEGER,
                is_correct BOOLEAN,
                brier_error DOUBLE PRECISION,
                logged_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                resolved_at TIMESTAMPTZ,
                UNIQUE (ticker, as_of_date, model_name)
            );
            """
        )
    conn.commit()


def extract_forecast_record(ticker: str, as_of_date: str, res: dict) -> dict:
    """Normalize ml_core.train_and_evaluate() output into forecast_log columns."""
    forecast = res["forecast"]
    clean_ticker = str(ticker).strip().upper() or "CSV"
    clean_date = str(as_of_date or forecast.get("last_date", "")).split("T")[0]
    model_name = str(res.get("winner", "Unknown"))
    prob_up = float(forecast.get("probability_up", forecast.get("prob_up", 0.5)))
    predicted_up = 1 if prob_up >= 0.5 else 0
    pred_ret = forecast.get("predicted_return")
    next_close = forecast.get("next_close")
    return {
        "ticker": clean_ticker,
        "as_of_date": clean_date,
        "model_name": model_name,
        "prob_up": prob_up,
        "predicted_up": predicted_up,
        "predicted_return": float(pred_ret) if pred_ret is not None else None,
        "last_close": float(forecast["last_close"]),
        "forecast_close": float(next_close) if next_close is not None else None,
    }


def log_forecast(conn, ticker: str, as_of_date: str, res: dict) -> dict:
    """Insert a forecast if not already logged for (ticker, as_of_date, model_name)."""
    rec = extract_forecast_record(ticker, as_of_date, res)
    sql = """
        INSERT INTO forecast_log (
            ticker, as_of_date, model_name, prob_up, predicted_up,
            predicted_return, last_close, forecast_close
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (ticker, as_of_date, model_name) DO NOTHING
        RETURNING id;
    """
    with conn.cursor() as cur:
        cur.execute(
            sql,
            (
                rec["ticker"],
                rec["as_of_date"],
                rec["model_name"],
                rec["prob_up"],
                rec["predicted_up"],
                rec["predicted_return"],
                rec["last_close"],
                rec["forecast_close"],
            ),
        )
        row = cur.fetchone()
    conn.commit()
    status = "inserted" if row is not None else "duplicate_skipped"
    return {
        "status": status,
        "id": row[0] if row is not None else None,
        "ticker": rec["ticker"],
        "as_of_date": rec["as_of_date"],
        "model_name": rec["model_name"],
    }


def _to_date(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return pd.Timestamp(value).date()


def resolve_pending_forecasts(conn, ticker: str, price_df: pd.DataFrame) -> dict:
    """Score unresolved forecasts using the first trading date strictly after as_of_date."""
    clean_ticker = str(ticker).strip().upper()
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, as_of_date, prob_up, predicted_up, last_close
            FROM forecast_log
            WHERE ticker = %s AND actual_close IS NULL
            ORDER BY as_of_date ASC, id ASC;
            """,
            (clean_ticker,),
        )
        pending = cur.fetchall()

    if not pending:
        return {"checked": 0, "resolved": 0, "still_pending": 0}

    px = price_df[["Close"]].copy()
    idx = pd.to_datetime(px.index, errors="coerce")
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    px.index = idx
    px = px.loc[px.index.notna()]
    px["Close"] = pd.to_numeric(px["Close"], errors="coerce")
    px = px.dropna(subset=["Close"]).sort_index()
    px = px.loc[~px.index.duplicated(keep="last")]
    date_closes = [(_to_date(ts), float(val)) for ts, val in zip(px.index, px["Close"])]

    resolved_count = 0
    still_pending = 0
    with conn.cursor() as cur:
        for row_id, as_of_raw, prob_up, predicted_up, last_close in pending:
            as_of_d = _to_date(as_of_raw)
            next_match = next(((d, c) for d, c in date_closes if d > as_of_d), None)
            if next_match is None:
                still_pending += 1
                continue
            actual_d, actual_close = next_match
            last_close_f = float(last_close)
            actual_return = (actual_close - last_close_f) / last_close_f
            actual_up = 1 if actual_close > last_close_f else 0
            is_correct = bool(int(predicted_up) == actual_up)
            brier_error = float((float(prob_up) - actual_up) ** 2)
            cur.execute(
                """
                UPDATE forecast_log
                SET actual_date = %s,
                    actual_close = %s,
                    actual_return = %s,
                    actual_up = %s,
                    is_correct = %s,
                    brier_error = %s,
                    resolved_at = NOW()
                WHERE id = %s;
                """,
                (
                    actual_d,
                    actual_close,
                    actual_return,
                    actual_up,
                    is_correct,
                    brier_error,
                    row_id,
                ),
            )
            resolved_count += 1
    conn.commit()
    return {
        "checked": len(pending),
        "resolved": resolved_count,
        "still_pending": still_pending,
    }


def fetch_forecast_history(
    conn, ticker: str | None = None, limit: int = 100
) -> list[dict]:
    """Fetch logged forecasts ordered newest first."""
    cols_sql = ", ".join(HISTORY_COLUMNS)
    with conn.cursor() as cur:
        if ticker and str(ticker).strip():
            cur.execute(
                f"SELECT {cols_sql} FROM forecast_log WHERE ticker = %s ORDER BY as_of_date DESC, id DESC LIMIT %s;",
                (str(ticker).strip().upper(), int(limit)),
            )
        else:
            cur.execute(
                f"SELECT {cols_sql} FROM forecast_log ORDER BY as_of_date DESC, id DESC LIMIT %s;",
                (int(limit),),
            )
        rows = cur.fetchall()
    return [dict(zip(HISTORY_COLUMNS, row)) for row in rows]


def compute_track_record(rows: list[dict]) -> dict:
    """Compute live accuracy, mean Brier, and directional call counts from history rows."""
    total_logged = len(rows)
    resolved = [r for r in rows if r.get("actual_close") is not None]
    resolved_count = len(resolved)
    pending_count = total_logged - resolved_count
    live_accuracy = (
        float(sum(1 for r in resolved if r.get("is_correct")) / resolved_count)
        if resolved_count > 0
        else None
    )
    briers = [float(r["brier_error"]) for r in resolved if r.get("brier_error") is not None]
    mean_brier = float(sum(briers) / len(briers)) if briers else None
    up_calls = sum(1 for r in rows if int(r.get("predicted_up", 0)) == 1)
    down_calls = sum(1 for r in rows if int(r.get("predicted_up", 0)) == 0)
    return {
        "total_logged": total_logged,
        "resolved_count": resolved_count,
        "pending_count": pending_count,
        "live_accuracy": live_accuracy,
        "mean_brier": mean_brier,
        "up_calls": up_calls,
        "down_calls": down_calls,
    }
