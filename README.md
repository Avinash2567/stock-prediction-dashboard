# Stock Intelligence — Stock Market Prediction and Analytics

Runnable Python + Streamlit educational stock forecasting application.

## Quickstart (Windows PowerShell / terminal in this folder)

```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate` then install and run as above.

The app will open in your browser. Select AAPL, MSFT, NVDA, RELIANCE.NS, etc. Internet connection is required to use the Yahoo Finance option.

## CSV source (if Yahoo Finance is blocked)
Download public *3_Companies_OHLCV.csv* from:
https://github.com/Sakibul786/stock-ohclv-dataset

This repo describes daily Apple, Microsoft and Nvidia OHLCV observations for 2015–2025. Use **Upload CSV**. If a ticker column exists, the app offers a ticker selection. A CSV must contain `Date,Open,High,Low,Close,Volume` (case-insensitive). Do not combine securities without selecting one first. No real market dataset is bundled in this ZIP; the public repository and yfinance provide source data when available.

## Design / important scientific precautions
- **Next-day direction** = Close(t+1) > Close(t), evaluated using accuracy, balanced accuracy, precision, recall, F1, confusion matrix.
- **Next-day price** = Close(t) × (1 + forecast return), with MAE, RMSE, R².
- Lagged and technical features do not use future returns.
- First 70% train, next 15% validation, final 15% test, chronological. Boundary rows with labels spanning partitions are excluded.
- Model picked on *validation* accuracy; untouched held-out test results are then reported. Models are refit on all labeled data for latest available forecast only.
- Compare direction models to **majority-class baseline** and price regressions to **no-change baseline**.
- IQR outlier flags are descriptive; do not delete true market shocks without justification.
- Models: Logistic Regression, Random Forest, HistGradientBoosting; Linear and Random Forest regression. XGBoost/LSTM are optional enhancements, not necessary to produce a credible project.
- **Never claim a guaranteed 79%, 90%, etc. accuracy**. Results vary by stock and end date. Trading gains and profitability are not modeled.

## Suggested viva demonstration
1. Choose stock and date range. Show candlestick + moving averages and trading-volume chart.
2. Open EDA: identify missing rows, correlation of returns vs technical features, and IQR-flagged outliers.
3. Show time-ordered train/validation/test periods; explain prevention of future-data leakage.
4. Compare baseline, logistic, random forest, gradient boosting; discuss balanced accuracy and confusion matrix.
5. Compare price predictions against last-close/no-change baseline; show actual vs predicted on untouched test dates.
6. Show latest next-session direction probability and regression price estimate; clarify the result is unverified until the next session.

## Files
- `app.py`: interactive UI and graphs
- `ml_core.py`: data cleaning, engineering, training, evaluation, forecasting
- `requirements.txt`: Python dependencies
- `tests/test_core.py`: small reproducible functional tests

## Limitations
Yahoo Finance's access, pricing adjustments and rate limits are outside the app's control. Neither future returns nor today's actual closing price for the following session are known at forecast time. This is an educational demo, not financial advice.
