# Stock Intelligence — Leakage-Aware ML & Explainable Stock Research Dashboard

## What It Is

A Python + Streamlit educational stock research dashboard with two views:

- **Beginner Mode**: Translates model probabilities, annualized volatility, rough-month drawdown estimates, market regime, and SHAP drivers into plain English, with an optional Gemini AI briefing, recent news conflict checker, fee-aware "What If I Invested?" simulator, glossary, and multi-stock comparator.
- **Quant Mode**: Exposes chronological train/validation/test splits, 5-fold walk-forward cross-validation, Brier scores, Platt probability calibration with reliability diagrams, local/global SHAP attributions, downloadable held-out predictions, fee-and-slippage backtesting, and stock comparison analytics.

Live market data is loaded via `yfinance` (supporting US tickers, `.NS` NSE tickers, and indices) or via local OHLCV CSV upload.

## Key Features

- **`ml_core.py`**: Leakage-aware feature engineering (18 price/volume indicators), classification across Logistic Regression, Random Forest, HistGradientBoosting, and XGBoost alongside a Majority Baseline, 5-fold `TimeSeriesSplit(gap=1)` walk-forward CV, Brier score evaluation, Platt (`sigmoid`) calibration via `CalibratedClassifierCV(FrozenEstimator(...))`, `SHAP` (`LinearExplainer` / `TreeExplainer`) local and global explanations, fee-aware `run_backtest()`, and deterministic beginner glossaries/summaries.
- **`ai_briefing.py`**: Optional `gemini-3.5-flash-lite` structured JSON briefing (`MarketBriefing` Pydantic schema) grounded strictly in computed metrics, paired with regex advice-blocking guardrails (`passes_guardrails`) and an offline deterministic fallback.
- **`news_sentiment.py`**: Parses `yfinance`'s nested news schema (`STORY` items), classifies headline sentiment and event types via Gemini or a deterministic keyword fallback, and runs `detect_signal_conflict()` to flag disagreements between price-model direction and recent headlines.
- **`comparator.py`**: Aligns timezone-naive/aware price series across shared trading dates (`align_close_prices`), computes Growth-of-100 curves, underwater drawdowns, CAGR/Sharpe/volatility metrics, a daily return correlation heatmap, and diversification overlap labels.

## Project Structure

```text
stock-prediction-dashboard/
├── app.py                     # Streamlit UI (Beginner Mode & Quant Mode)
├── ml_core.py                 # Cleaning, features, CV, calibration, SHAP, backtest, glossaries
├── ai_briefing.py             # Optional Gemini structured briefing + guardrails + fallback
├── news_sentiment.py          # Yahoo Finance news parser, sentiment & signal conflict check
├── comparator.py              # Multi-stock alignment, Growth-of-100, drawdowns & correlation
├── tests/
│   ├── test_core.py           # Pipeline, leakage isolation, backtest, SHAP, calibration, glossary
│   ├── test_ai_briefing.py    # Offline Gemini briefing, guardrails & fallback tests
│   ├── test_news_sentiment.py # Offline yfinance news parsing, sentiment & conflict tests
│   └── test_comparator.py     # Offline alignment, Growth-of-100, correlation & fetch error tests
├── requirements.txt           # Runtime dependencies
└── requirements-dev.txt       # Runtime + pinned pytest test dependency
```

## Run Locally (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt

# Optional: session-only Gemini key (never stored or committed; works offline without it)
$env:GEMINI_API_KEY="your-key-here"

python -m streamlit run app.py
```

Run the offline test suite (30 tests, zero network or API calls required):

```powershell
python -m pytest -q
```

## Engineering Highlights (Why It Doesn't Claim 90% Accuracy)

- **Stationary ratio features**: Predictors use lagged returns, intraday/range percentages, volume ratios, moving-average ratios, RSI, and MACD scaled by price rather than raw price levels.
- **Return targets over price levels**: Regression models predict next-day return (`Close(t+1)/Close(t) - 1`) and convert to price, always benchmarked against a No-change Baseline because raw price $R^2$ is inflated by autocorrelation.
- **Boundary-gap chronological splits**: Train/validation/test partitions (70%/15%/15%) drop one boundary session between adjacent splits so `Close(t+1)` targets never span across partitions; walk-forward CV uses `TimeSeriesSplit(n_splits=5, gap=1)`.
- **Pre-refit `Xte` isolation**: All held-out classification metrics, `prob_up`, `pred_up`, calibration scores, and backtest simulations are computed strictly from models trained before the full-data refit; full-data refitting is used only for the unverified live next-session forecast.
- **Accuracy vs. fee-adjusted equity curves**: Even a small directional edge can trail Buy & Hold once per-side fees, slippage, and missed up days are applied in `run_backtest()`.

## Scope & Disclaimer

This repository is strictly for educational analytics and historical simulation — there is no live broker order execution, and nothing displayed constitutes investment advice. `requirements.txt` pins `xgboost-cpu` for Windows/Linux environments; macOS users should swap `xgboost-cpu` for `xgboost`.
