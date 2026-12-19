"""Multi-stock alignment, Growth-of-100 normalization, drawdowns, and correlation comparison."""
from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf


def align_close_prices(price_map: dict[str, pd.Series]) -> pd.DataFrame:
    """Clean, strip timezones, and inner-join closing price series on overlapping dates."""
    valid_series: dict[str, pd.Series] = {}
    for ticker, series in price_map.items():
        if series is None or len(series) == 0:
            continue
        s = series.copy()
        idx = pd.to_datetime(s.index, errors="coerce")
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_localize(None)
        s.index = idx
        s = s.loc[s.index.notna()]
        s = pd.to_numeric(s, errors="coerce").dropna()
        s = s.sort_index()
        s = s.loc[~s.index.duplicated(keep="last")]
        if not s.empty:
            s.name = str(ticker).strip().upper()
            valid_series[s.name] = s

    if len(valid_series) < 2:
        raise ValueError("At least 2 valid price series are required for comparison.")

    aligned = pd.concat(valid_series.values(), axis=1, join="inner").dropna(how="any").sort_index()
    if len(aligned) < 30:
        raise ValueError("At least 30 overlapping trading dates are required for comparison.")
    return aligned


def fetch_multiple_closes(
    tickers: list[str], start: str
) -> tuple[dict[str, pd.Series], dict[str, str]]:
    """Download adjusted Close series for multiple tickers with per-ticker error reporting."""
    clean_tickers: list[str] = []
    seen: set[str] = set()
    for t in tickers:
        sym = str(t).strip().upper()
        if sym and sym not in seen:
            clean_tickers.append(sym)
            seen.add(sym)

    if not clean_tickers:
        return {}, {"ALL": "No valid tickers provided."}

    try:
        df = yf.download(
            clean_tickers,
            start=start,
            auto_adjust=True,
            group_by="ticker",
            multi_level_index=True,
            ignore_tz=True,
            progress=False,
        )
    except Exception as exc:
        return {}, {"ALL": f"{type(exc).__name__}: {exc}"}

    if df is None or len(df) == 0:
        return {}, {t: "No historical data returned." for t in clean_tickers}

    price_map: dict[str, pd.Series] = {}
    errors: dict[str, str] = {}
    for t in clean_tickers:
        try:
            close = None
            if isinstance(df.columns, pd.MultiIndex):
                lvl0 = df.columns.get_level_values(0)
                if t in lvl0 and "Close" in df[t].columns:
                    close = df[t]["Close"]
                elif "Close" in lvl0 and t in df["Close"].columns:
                    close = df["Close"][t]
            elif len(clean_tickers) == 1 and "Close" in df.columns:
                close = df["Close"]

            if close is None:
                errors[t] = "Ticker data not found."
                continue

            s = pd.to_numeric(close, errors="coerce").dropna()
            if s.empty:
                errors[t] = "No valid closing prices available."
                continue
            price_map[t] = s
        except Exception as exc:
            errors[t] = f"{type(exc).__name__}: {exc}"

    return price_map, errors


def compute_comparison(prices_df: pd.DataFrame) -> dict:
    """Compute Growth-of-100, drawdowns, return correlations, summary metrics, and diversification."""
    if prices_df.shape[1] < 2 or len(prices_df) < 30:
        raise ValueError("Aligned prices require at least 2 tickers and 30 overlapping rows.")

    normalized = prices_df / prices_df.iloc[0] * 100.0
    returns = prices_df.pct_change().dropna()
    drawdowns = prices_df / prices_df.cummax() - 1.0
    correlation = returns.corr()

    n_periods = max(len(prices_df) - 1, 1)
    rows: list[dict] = []
    for col in prices_df.columns:
        px_col = prices_df[col].astype(float)
        r = returns[col].astype(float)
        start_px = float(px_col.iloc[0])
        end_px = float(px_col.iloc[-1])
        total_ret_pct = (end_px / start_px - 1.0) * 100.0
        cagr_pct = (
            ((end_px / start_px) ** (252.0 / n_periods) - 1.0) * 100.0
            if start_px > 0.0 and end_px > 0.0
            else 0.0
        )
        std = float(r.std())
        ann_vol_pct = (std * np.sqrt(252.0)) * 100.0 if np.isfinite(std) else 0.0
        sharpe = (
            float((r.mean() * 252.0) / (std * np.sqrt(252.0)))
            if np.isfinite(std) and std > 0.0
            else 0.0
        )
        max_dd_pct = float(drawdowns[col].min()) * 100.0
        worst_day_pct = float(r.min()) * 100.0
        best_day_pct = float(r.max()) * 100.0

        rows.append(
            {
                "Ticker": str(col),
                "Total Return (%)": round(total_ret_pct, 2),
                "CAGR (%)": round(cagr_pct, 2),
                "Ann. Volatility (%)": round(ann_vol_pct, 2),
                "Sharpe": round(sharpe, 2),
                "Max Drawdown (%)": round(max_dd_pct, 2),
                "Worst Day (%)": round(worst_day_pct, 2),
                "Best Day (%)": round(best_day_pct, 2),
            }
        )
    metrics_df = pd.DataFrame(rows)

    corr_vals = correlation.to_numpy(dtype=float)
    off_diag = corr_vals[~np.eye(corr_vals.shape[0], dtype=bool)]
    off_diag = off_diag[np.isfinite(off_diag)]
    avg_corr = float(np.mean(off_diag)) if len(off_diag) > 0 else 0.0

    if avg_corr > 0.70:
        div_label = "High Overlap"
        div_note = "These stocks often move in lockstep — holding all of them adds limited diversification."
    elif avg_corr >= 0.30:
        div_label = "Moderate Overlap"
        div_note = "Some shared swings, some independent movement."
    else:
        div_label = "Distinct Movers"
        div_note = "Lower correlation means drops in one stock are less likely to hit the others equally."

    return {
        "normalized": normalized,
        "drawdowns": drawdowns,
        "correlation": correlation,
        "metrics": metrics_df,
        "overlap_days": int(len(prices_df)),
        "start_date": str(prices_df.index[0].date()),
        "end_date": str(prices_df.index[-1].date()),
        "diversification": {
            "avg_corr": float(round(avg_corr, 2)),
            "label": div_label,
            "note": div_note,
        },
    }
