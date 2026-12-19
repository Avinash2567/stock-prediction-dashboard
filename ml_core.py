"""Leakage-aware next-session forecasting helpers."""
from __future__ import annotations
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, confusion_matrix, mean_absolute_error,
                             mean_squared_error, r2_score, brier_score_loss)
from xgboost import XGBClassifier, XGBRegressor

FEATURES = ['ret_1','ret_2','ret_5','ret_10','range_pct','intraday_pct','vol_change',
            'vol_ratio_20','ma_ratio_5','ma_ratio_10','ma_ratio_20','ma_ratio_50',
            'momentum_10','volatility_10','volatility_20','rsi_14','macd_pct','macd_signal_pct']

FEATURE_GLOSSARY = {
    'ret_1': {'label': '1-Day Return', 'analogy': 'How much the stock rose or fell today compared with yesterday\'s close.'},
    'ret_2': {'label': '2-Day Return', 'analogy': 'The stock\'s combined percentage change over the last two trading sessions.'},
    'ret_5': {'label': '1-Week Return', 'analogy': 'Roughly one trading week of price change, showing short-term momentum.'},
    'ret_10': {'label': '2-Week Return', 'analogy': 'Two trading weeks of price change, indicating whether buyers or sellers led recently.'},
    'range_pct': {'label': 'Daily Price Swing', 'analogy': 'How wide today\'s high-to-low range was compared with the closing price.'},
    'intraday_pct': {'label': 'Open-to-Close Move', 'analogy': 'Whether the stock finished higher or lower than where it opened that morning.'},
    'vol_change': {'label': 'Volume Change vs Yesterday', 'analogy': 'Whether today\'s share trading activity surged or slowed compared with yesterday.'},
    'vol_ratio_20': {'label': 'Volume vs Monthly Average', 'analogy': 'Today\'s trading volume compared with its 20-day average, highlighting unusual crowd activity.'},
    'ma_ratio_5': {'label': 'Price vs 5-Day Trend', 'analogy': 'How far today\'s price sits above or below its very short 5-day average.'},
    'ma_ratio_10': {'label': 'Price vs 10-Day Trend', 'analogy': 'How far today\'s price sits above or below its two-week average line.'},
    'ma_ratio_20': {'label': 'Price vs Monthly Trend', 'analogy': 'Whether the stock is stretched above or below its roughly one-month average price.'},
    'ma_ratio_50': {'label': 'Price vs 50-Day Trend', 'analogy': 'Where the price sits relative to its medium-term 50-day average, a common trend health check.'},
    'momentum_10': {'label': '10-Day Price Speed', 'analogy': 'How strongly the stock has climbed or slipped over the past 10 sessions.'},
    'volatility_10': {'label': '2-Week Bumpiness', 'analogy': 'How bumpy daily price moves have been over the past 10 sessions, like road turbulence.'},
    'volatility_20': {'label': 'Monthly Bumpiness', 'analogy': 'How wide daily ups and downs have been over the past month.'},
    'rsi_14': {'label': 'Buyer Exhaustion Gauge (RSI)', 'analogy': 'A 0-to-100 speedometer showing whether recent buying or selling may be getting stretched.'},
    'macd_pct': {'label': 'Trend Acceleration (MACD)', 'analogy': 'Whether short-term momentum is pulling ahead of or falling behind the slower trend.'},
    'macd_signal_pct': {'label': 'Smoothed Trend Signal', 'analogy': 'A smoothed baseline of trend acceleration used to spot when momentum shifts.'},
}

METRIC_GLOSSARY = {
    'prob_up': 'Estimated chance (0% to 100%) that the next trading session closes higher than today\'s close.',
    'accuracy': 'Share of untouched test days where the model guessed UP vs DOWN correctly, compared against a 50% coin flip.',
    'brier': 'Probability accuracy score where 0.00 is perfect and 0.25 equals guessing 50/50 every day — lower is better.',
    'sharpe': 'Return earned per unit of total ups-and-downs risk; higher means a steadier ride for the return.',
    'sortino': 'Similar to Sharpe, but it only penalizes harmful downside drops instead of upside jumps.',
    'max_drawdown': 'Worst peak-to-bottom percentage drop during the test period, showing the deepest slump experienced.',
    'volatility': 'Annualized measure of how widely daily prices swing up and down over a typical trading year.',
    'calibration': 'Check of whether days predicted as 60% likely to rise actually went up about 60% of the time.',
}


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        # yfinance usually returns (Price, Ticker) for one ticker
        if len(df.columns.get_level_values(-1).unique()) == 1:
            df.columns = df.columns.get_level_values(0)
        elif len(df.columns.get_level_values(0).unique()) == 1:
            df.columns = df.columns.get_level_values(-1)
        else:
            raise ValueError('Multiple tickers detected. Select one ticker at a time.')
    df.columns = [str(c).strip().title() for c in df.columns]
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce', utc=True).dt.tz_localize(None)
        df = df.dropna(subset=['Date']).set_index('Date')
    elif not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError('CSV must include a Date column.')
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    needed = ['Open','High','Low','Close','Volume']
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f'Missing columns: {missing}. Expected Date,Open,High,Low,Close,Volume.')
    df = df[needed].copy()
    for c in needed:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.sort_index()
    df = df.loc[~df.index.duplicated(keep='last')].dropna()
    df = df[(df[['Open','High','Low','Close']] > 0).all(axis=1) & (df['Volume'] >= 0)]
    if len(df) < 300:
        raise ValueError('At least 300 valid daily rows are required; 1000+ recommended.')
    return df


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    c, v = x['Close'], x['Volume']
    r = c.pct_change(fill_method=None)
    x['ret_1'] = r
    x['ret_2'] = c.pct_change(2, fill_method=None)
    x['ret_5'] = c.pct_change(5, fill_method=None)
    x['ret_10'] = c.pct_change(10, fill_method=None)
    x['range_pct'] = (x['High'] - x['Low']) / c
    x['intraday_pct'] = (c - x['Open']) / x['Open']
    x['vol_change'] = v.pct_change(fill_method=None)
    x['vol_ratio_20'] = v / v.rolling(20).mean()
    for n in [5,10,20,50]:
        x[f'ma_ratio_{n}'] = c / c.rolling(n).mean() - 1
    x['momentum_10'] = c / c.shift(10) - 1
    x['volatility_10'] = r.rolling(10).std()
    x['volatility_20'] = r.rolling(20).std()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    x['rsi_14'] = 100 - 100/(1 + rs)
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    x['macd_pct'] = macd / c
    x['macd_signal_pct'] = macd.ewm(span=9, adjust=False).mean() / c
    x['target_return'] = c.shift(-1)/c - 1
    x['target_close'] = c.shift(-1)
    x = x.replace([np.inf,-np.inf], np.nan)
    # Preserve the final, currently unlabeled session for a real next-session forecast.
    return x.dropna(subset=FEATURES)


def prepare_splits(featured: pd.DataFrame):
    labeled = featured.dropna(subset=['target_return','target_close']).copy()
    labeled['target_up'] = (labeled['target_return'] > 0).astype(int)
    n = len(labeled)
    if n < 250:
        raise ValueError('Insufficient feature-ready rows after indicators.')
    train_end, val_end = int(n*.70), int(n*.85)
    # Skip one labeled row between partitions: its target uses the next session.
    train, val, test = labeled.iloc[:train_end-1], labeled.iloc[train_end:val_end-1], labeled.iloc[val_end:]
    if min(len(train),len(val),len(test)) < 20:
        raise ValueError('Split too small.')
    return train, val, test


def candidate_classifiers():
    return {
        'Logistic Regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced')),
        'Random Forest': RandomForestClassifier(n_estimators=180, max_depth=6, min_samples_leaf=8, random_state=42, n_jobs=-1),
        'Gradient Boosting': HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15, l2_regularization=2, learning_rate=.05, random_state=42),
        'XGBoost': XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, eval_metric='logloss', random_state=42, n_jobs=2),
    }


def classification_stats(y, pred):
    return dict(Accuracy=accuracy_score(y,pred), Balanced_Accuracy=balanced_accuracy_score(y,pred),
                Precision=precision_score(y,pred,zero_division=0), Recall=recall_score(y,pred,zero_division=0),
                F1=f1_score(y,pred,zero_division=0))


def _prob_up(model, X) -> np.ndarray:
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(len(X), dtype=float)
    if 0 not in classes:
        return np.ones(len(X), dtype=float)
    return np.asarray(model.predict_proba(X)[:, classes.index(1)], dtype=float)


def compute_shap_summary(
    model,
    X_bg: pd.DataFrame,
    X_row: pd.DataFrame,
    max_bg: int = 100,
) -> dict:
    """Compute local and global SHAP attribution tables for a fitted classifier."""
    classes = list(getattr(model, 'classes_', []))
    if len(classes) < 2 or X_bg.empty or X_row.empty:
        return {
            'base_value': None,
            'output_space': 'unavailable',
            'local': pd.DataFrame(columns=['feature', 'value', 'shap_value']),
            'global': pd.DataFrame(columns=['feature', 'mean_abs_shap']),
        }

    X_sample = X_bg.sample(n=max_bg, random_state=42) if len(X_bg) > max_bg else X_bg.copy()
    if isinstance(model, Pipeline) or hasattr(model, 'steps'):
        X_sample_t = model[:-1].transform(X_sample)
        X_row_t = model[:-1].transform(X_row)
        explainer = shap.LinearExplainer(model[-1], X_sample_t)
        sv_bg = np.asarray(explainer.shap_values(X_sample_t), dtype=float)
        sv_row = np.asarray(explainer.shap_values(X_row_t), dtype=float)
        base_val = float(np.asarray(explainer.expected_value, dtype=float).ravel()[0])
        output_space = 'log-odds'
    else:
        explainer = shap.TreeExplainer(model)
        raw_bg = explainer.shap_values(X_sample)
        raw_row = explainer.shap_values(X_row)
        ev = np.asarray(explainer.expected_value, dtype=float).ravel()
        if isinstance(raw_bg, list):
            sv_bg = np.asarray(raw_bg[1], dtype=float)
            sv_row = np.asarray(raw_row[1], dtype=float)
            base_val = float(ev[1] if len(ev) > 1 else ev[0])
            output_space = 'probability'
        else:
            arr_bg = np.asarray(raw_bg, dtype=float)
            arr_row = np.asarray(raw_row, dtype=float)
            if arr_bg.ndim == 3 and arr_bg.shape[-1] == 2:
                sv_bg = arr_bg[:, :, 1]
                sv_row = arr_row[:, :, 1]
                base_val = float(ev[1] if len(ev) > 1 else ev[0])
                output_space = 'probability'
            else:
                sv_bg = arr_bg
                sv_row = arr_row
                base_val = float(ev[0])
                output_space = 'log-odds'

    feature_names = list(X_row.columns)
    local_df = pd.DataFrame(
        {
            'feature': feature_names,
            'value': np.asarray(X_row.iloc[0], dtype=float),
            'shap_value': np.asarray(sv_row[0], dtype=float),
        }
    )
    local_df = local_df.reindex(
        local_df['shap_value'].abs().sort_values(ascending=False).index
    ).reset_index(drop=True)

    global_df = (
        pd.DataFrame(
            {
                'feature': feature_names,
                'mean_abs_shap': np.asarray(np.mean(np.abs(sv_bg), axis=0), dtype=float),
            }
        )
        .sort_values('mean_abs_shap', ascending=False)
        .reset_index(drop=True)
    )

    return {
        'base_value': base_val,
        'output_space': output_space,
        'local': local_df,
        'global': global_df,
    }


def walk_forward_validate(featured: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    labeled = featured.dropna(subset=['target_return', 'target_close']).copy()
    X = labeled[FEATURES]
    y = (labeled['target_return'] > 0).astype(int)
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=1)
    records = {'Majority Baseline': []}
    for name in candidate_classifiers():
        records[name] = []
    for train_idx, test_idx in tscv.split(X):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        if len(np.unique(y_tr)) < 2:
            continue
        majority = int(y_tr.mean() >= 0.5)
        pred_base = np.full(len(y_te), majority)
        prob_base = np.full(len(y_te), float(y_tr.mean()))
        records['Majority Baseline'].append((
            accuracy_score(y_te, pred_base),
            f1_score(y_te, pred_base, zero_division=0),
            brier_score_loss(y_te, prob_base),
        ))
        for name, clf in candidate_classifiers().items():
            clf.fit(X_tr, y_tr)
            pred = clf.predict(X_te)
            prob = _prob_up(clf, X_te)
            records[name].append((
                accuracy_score(y_te, pred),
                f1_score(y_te, pred, zero_division=0),
                brier_score_loss(y_te, prob),
            ))
    rows = []
    for name, vals in records.items():
        if not vals:
            continue
        accs = [v[0] for v in vals]
        f1s = [v[1] for v in vals]
        briers = [v[2] for v in vals]
        rows.append({
            'Model': name,
            'Folds': len(vals),
            'Mean Accuracy': float(np.mean(accs)),
            'Min Accuracy': float(np.min(accs)),
            'Max Accuracy': float(np.max(accs)),
            'Mean F1': float(np.mean(f1s)),
            'Mean Brier': round(float(np.mean(briers)), 4),
        })
    cols = ['Model', 'Folds', 'Mean Accuracy', 'Min Accuracy', 'Max Accuracy', 'Mean F1', 'Mean Brier']
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows, columns=cols).sort_values('Mean Accuracy', ascending=False).reset_index(drop=True)


def train_and_evaluate(featured: pd.DataFrame):
    train,val,test = prepare_splits(featured)
    Xtr, Xv, Xte = [part[FEATURES] for part in (train,val,test)]
    ytr,yv,yte = [part['target_up'] for part in (train,val,test)]
    rows=[]
    models=candidate_classifiers()
    fitted={}
    # Baseline uses only training prevalence; it does not peek at validation/test labels.
    majority=int(ytr.mean() >= .5)
    baseline_val=np.full(len(val),majority)
    baseline_test=np.full(len(test),majority)
    baseline_prob_test=np.full(len(test),float(ytr.mean()))
    rows.append({'Model':'Majority Baseline', 'Validation accuracy':accuracy_score(yv,baseline_val),
                 'Test accuracy':accuracy_score(yte,baseline_test), 'Test F1':f1_score(yte,baseline_test,zero_division=0),
                 'Test Brier':round(float(brier_score_loss(yte,baseline_prob_test)),4)})
    for name, model in models.items():
        model.fit(Xtr,ytr)
        fitted[name]=model
        valpred=model.predict(Xv)
        testpred=model.predict(Xte)
        p_test=_prob_up(model, Xte)
        rows.append({'Model':name,'Validation accuracy':accuracy_score(yv,valpred),
                     'Test accuracy':accuracy_score(yte,testpred),'Test F1':f1_score(yte,testpred,zero_division=0),
                     'Test Brier':round(float(brier_score_loss(yte,p_test)),4)})
    scores=pd.DataFrame(rows)
    # Pick by validation only. Test is reported, never used to select the winner.
    winner=scores.iloc[1:].sort_values('Validation accuracy',ascending=False).iloc[0]['Model']
    best=fitted[winner]
    preds=best.predict(Xte)
    probs=_prob_up(best, Xte)
    direction=classification_stats(yte,preds)
    matrix=confusion_matrix(yte,preds,labels=[0,1])
    test_results=test[['Close','target_close','target_return','target_up']].copy()
    test_results['pred_up']=np.asarray(preds, dtype=int)
    test_results['prob_up']=probs
    test_results['prediction_up']=preds
    test_results['probability_up']=probs

    if len(np.unique(ytr)) >= 2 and len(np.unique(yv)) >= 2:
        cal = CalibratedClassifierCV(FrozenEstimator(best), method='sigmoid').fit(Xv, yv)
        raw_test_brier = float(brier_score_loss(yte, probs))
        cal_probs = _prob_up(cal, Xte)
        cal_test_brier = float(brier_score_loss(yte, cal_probs))
        edges = np.linspace(0.0, 1.0, 6)
        yte_arr = yte.to_numpy(dtype=float)
        rel_rows = []
        for i in range(5):
            lo, hi = edges[i], edges[i + 1]
            mask = (cal_probs >= lo) & (cal_probs <= hi if i == 4 else cal_probs < hi)
            if mask.any():
                rel_rows.append(
                    {
                        'bin_center': float((lo + hi) / 2.0),
                        'mean_pred': float(cal_probs[mask].mean()),
                        'actual_up_rate': float(yte_arr[mask].mean()),
                        'count': int(mask.sum()),
                    }
                )
        reliability_df = pd.DataFrame(
            rel_rows, columns=['bin_center', 'mean_pred', 'actual_up_rate', 'count']
        )
        calibration = {
            'method': 'sigmoid (Platt)',
            'raw_test_brier': raw_test_brier,
            'cal_test_brier': cal_test_brier,
            'reliability': reliability_df,
        }
    else:
        calibration = None

    # Price regression comparison: forecast next-day *return*, then convert to price.
    regressors={'Linear Regression':make_pipeline(StandardScaler(),LinearRegression()),
                'Random Forest Regressor':RandomForestRegressor(n_estimators=160,max_depth=6,min_samples_leaf=8,random_state=42,n_jobs=-1),
                'XGBoost Regressor':XGBRegressor(n_estimators=150,max_depth=3,learning_rate=0.05,subsample=0.8,colsample_bytree=0.8,reg_lambda=2.0,random_state=42,n_jobs=2)}
    regrows=[]
    reg_preds={}
    for name,reg in regressors.items():
        reg.fit(Xtr, train['target_return'])
        rv=reg.predict(Xv)
        rt=reg.predict(Xte)
        pv=val['Close'].to_numpy()*(1+rv)
        pt=test['Close'].to_numpy()*(1+rt)
        regrows.append({'Model':name,'Validation MAE':mean_absolute_error(val['target_close'],pv),
                        'Test MAE':mean_absolute_error(test['target_close'],pt),
                        'Test RMSE':np.sqrt(mean_squared_error(test['target_close'],pt)),
                        'Test R²':r2_score(test['target_close'],pt)})
        reg_preds[name]=rt
    # Last-close naive forecast is extremely strong in prices: always report it.
    regrows.insert(0,{'Model':'No-change Baseline','Validation MAE':mean_absolute_error(val['target_close'],val['Close']),
                       'Test MAE':mean_absolute_error(test['target_close'],test['Close']),
                       'Test RMSE':np.sqrt(mean_squared_error(test['target_close'],test['Close'])),
                       'Test R²':r2_score(test['target_close'],test['Close'])})
    regscores=pd.DataFrame(regrows)
    best_reg_name=regscores.iloc[1:].sort_values('Validation MAE').iloc[0]['Model']
    # Refit selected models on all known labeled historical rows for the current forecast only.
    latest=featured.iloc[[-1]][FEATURES]
    labeled=featured.dropna(subset=['target_return'])
    X_all=labeled[FEATURES]
    current_clf=candidate_classifiers()[winner]
    current_clf.fit(X_all,(labeled['target_return'] > 0).astype(int))
    shap_summary=compute_shap_summary(current_clf, X_all, latest)
    current_reg=regressors[best_reg_name]
    current_reg.fit(X_all,labeled['target_return'])
    live_probability=float(_prob_up(current_clf, latest)[0])
    latest_close=float(featured['Close'].iloc[-1])
    live_return=float(current_reg.predict(latest)[0])
    predicted_price=latest_close*(1+live_return)
    # Show test regression only from the selected regressor (trained on training partition).
    test_results['predicted_close']=test['Close'].to_numpy()*(1+reg_preds[best_reg_name])
    return dict(scores=scores, winner=winner, direction=direction, confusion=matrix,
                results=test_results, regression_scores=regscores, reg_winner=best_reg_name,
                forecast={'last_date':str(featured.index[-1].date()),'last_close':latest_close,
                          'probability_up':live_probability,'next_close':predicted_price,'predicted_return':live_return},
                train=train,validation=val,test=test,best_model=best,
                walk_forward=walk_forward_validate(featured),
                calibration=calibration, shap=shap_summary)


def iqr_outliers(series: pd.Series):
    q1,q3=series.quantile([.25,.75]); iqr=q3-q1
    lo,hi=q1-1.5*iqr,q3+1.5*iqr
    return series[(series<lo)|(series>hi)],lo,hi


def run_backtest(
    test_df: pd.DataFrame,
    cost_bps: float = 10.0,
    threshold: float = 0.50,
    initial_capital: float = 10000.0,
) -> dict:
    """Simulate a thresholded long/cash strategy on a held-out test DataFrame."""
    df = test_df.sort_index().copy()
    if df.empty:
        raise ValueError('Backtest input DataFrame must not be empty.')
    prob_up = df['prob_up'].astype(float)
    target_return = df['target_return'].astype(float)
    position = (prob_up >= threshold).astype(float)
    trades = position.diff().abs().fillna(position.iloc[0])
    strat_ret = position * target_return - trades * (cost_bps / 10000.0)

    strategy_equity = initial_capital * (1.0 + strat_ret).cumprod()
    buy_hold_equity = initial_capital * (1.0 + target_return).cumprod()
    strategy_dd = strategy_equity / strategy_equity.cummax() - 1.0
    bh_dd = buy_hold_equity / buy_hold_equity.cummax() - 1.0

    curve_df = pd.DataFrame(
        {
            'position': position,
            'trades': trades,
            'strat_ret': strat_ret,
            'target_return': target_return,
            'strategy_equity': strategy_equity,
            'buy_hold_equity': buy_hold_equity,
            'strategy_dd': strategy_dd,
            'bh_dd': bh_dd,
        },
        index=df.index,
    )

    ret_std = float(strat_ret.std(ddof=1)) if len(strat_ret) > 1 else 0.0
    sharpe = (
        float(np.sqrt(252.0) * strat_ret.mean() / ret_std)
        if np.isfinite(ret_std) and ret_std > 0.0
        else 0.0
    )
    downside = np.minimum(strat_ret.to_numpy(dtype=float), 0.0)
    downside_dev = float(np.sqrt(np.mean(downside ** 2)))
    sortino = (
        float(np.sqrt(252.0) * strat_ret.mean() / downside_dev)
        if np.isfinite(downside_dev) and downside_dev > 0.0
        else 0.0
    )

    active = strat_ret[position == 1.0]
    active_win_rate = float((active > 0.0).mean()) if len(active) > 0 else 0.0
    gains = float(strat_ret[strat_ret > 0.0].sum())
    losses = float(strat_ret[strat_ret < 0.0].sum())
    profit_factor = float(gains / abs(losses)) if losses < 0.0 else None

    metrics_dict = {
        'total_return': float(strategy_equity.iloc[-1] / initial_capital - 1.0),
        'bh_return': float(buy_hold_equity.iloc[-1] / initial_capital - 1.0),
        'sharpe': sharpe,
        'sortino': sortino,
        'max_drawdown': float(strategy_dd.min()),
        'bh_max_drawdown': float(bh_dd.min()),
        'n_trades': int(trades.sum()),
        'time_in_market': float(position.mean()),
        'active_win_rate': active_win_rate,
        'profit_factor': profit_factor,
        'final_capital': float(strategy_equity.iloc[-1]),
        'bh_final_capital': float(buy_hold_equity.iloc[-1]),
    }
    return {'curve': curve_df, 'metrics': metrics_dict}


def build_beginner_summary(df: pd.DataFrame, res: dict, ticker: str) -> dict:
    """Build a deterministic plain-English summary of forecast edge, risk, regime, and drivers."""
    currency_symbol = '₹' if str(ticker).upper().endswith('.NS') else '$'
    base_amount = 10000.0

    forecast = res.get('forecast', {})
    raw_prob = float(forecast.get('prob_up', forecast.get('probability_up', 0.5)))
    prob_up = float(np.clip(raw_prob, 0.0, 1.0))

    if 0.45 <= prob_up <= 0.55:
        direction_label, edge_strength = 'No clear edge (coin-flip zone)', 'Weak'
    elif prob_up > 0.62:
        direction_label, edge_strength = 'Stronger upward lean', 'Notable'
    elif prob_up > 0.55:
        direction_label, edge_strength = 'Slight upward lean', 'Mild'
    elif prob_up >= 0.38:
        direction_label, edge_strength = 'Slight downward lean', 'Mild'
    else:
        direction_label, edge_strength = 'Stronger downward lean', 'Notable'

    close = df['Close'].astype(float)
    daily_ret = close.pct_change().dropna()
    raw_vol = float(daily_ret.std() * np.sqrt(252.0)) if len(daily_ret) > 1 else 0.0
    annualized_vol = raw_vol if np.isfinite(raw_vol) else 0.0

    ret_21 = close.pct_change(21).dropna()
    rough_month_drop_pct = float(min(0.0, np.percentile(ret_21, 5))) if len(ret_21) > 0 else 0.0
    rough_month_loss_amt = float(abs(rough_month_drop_pct) * base_amount)

    if annualized_vol < 0.20:
        risk_level = 'Low'
    elif annualized_vol <= 0.35:
        risk_level = 'Moderate'
    else:
        risk_level = 'High'

    last_close = float(close.iloc[-1])
    sma50 = float(close.rolling(50, min_periods=1).mean().iloc[-1])
    sma200 = float(close.rolling(200, min_periods=1).mean().iloc[-1])
    vol_20 = daily_ret.rolling(20, min_periods=5).std().dropna()
    cur_vol20 = float(vol_20.iloc[-1]) if len(vol_20) > 0 else 0.0
    med_vol20 = float(vol_20.median()) if len(vol_20) > 0 else 0.0
    high_vol = cur_vol20 > med_vol20

    if last_close > sma50 and last_close > sma200 and not high_vol:
        regime = 'Low-Vol Uptrend'
        regime_note = 'Price sits above its 50-day and 200-day averages with calmer daily swings than usual.'
    elif last_close < sma50 and last_close < sma200:
        regime = 'Downtrend'
        regime_note = 'Price sits below both its 50-day and 200-day averages, pointing to downward trend pressure.'
    elif high_vol:
        regime = 'High-Vol Choppy'
        regime_note = 'Recent 20-day price swings are wider than usual, making next-day moves noisier.'
    else:
        regime = 'Sideways / Mixed'
        regime_note = 'Trend signals are mixed around long-term averages without extreme turbulence.'

    top_drivers = []
    local_df = (res.get('shap') or {}).get('local')
    if isinstance(local_df, pd.DataFrame) and not local_df.empty:
        for _, row in local_df.head(3).iterrows():
            feat_name = str(row['feature'])
            meta = FEATURE_GLOSSARY.get(feat_name, {'label': feat_name, 'analogy': ''})
            sv = float(row['shap_value'])
            top_drivers.append(
                {
                    'feature': feat_name,
                    'label': meta['label'],
                    'analogy': meta['analogy'],
                    'value': float(row['value']),
                    'shap_value': sv,
                    'effect': 'pushes UP' if sv >= 0.0 else 'pushes DOWN',
                }
            )

    acc = float(res.get('direction', {}).get('Accuracy', 0.5))
    honesty_note = (
        f"On untouched past test days this model was correct {acc:.1%} of the time versus a 50.0% coin flip; "
        "this is educational research only, not investment advice."
    )

    return {
        'currency_symbol': currency_symbol,
        'base_amount': base_amount,
        'prob_up': prob_up,
        'direction_label': direction_label,
        'edge_strength': edge_strength,
        'annualized_vol': annualized_vol,
        'rough_month_drop_pct': rough_month_drop_pct,
        'rough_month_loss_amt': rough_month_loss_amt,
        'risk_level': risk_level,
        'regime': regime,
        'regime_note': regime_note,
        'top_drivers': top_drivers,
        'honesty_note': honesty_note,
    }
