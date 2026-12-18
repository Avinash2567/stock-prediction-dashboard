"""Leakage-aware next-session forecasting helpers."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, confusion_matrix, mean_absolute_error,
                             mean_squared_error, r2_score)

FEATURES = ['ret_1','ret_2','ret_5','ret_10','range_pct','intraday_pct','vol_change',
            'vol_ratio_20','ma_ratio_5','ma_ratio_10','ma_ratio_20','ma_ratio_50',
            'momentum_10','volatility_10','volatility_20','rsi_14','macd_pct','macd_signal_pct']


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
    rows.append({'Model':'Majority Baseline', 'Validation accuracy':accuracy_score(yv,baseline_val),
                 'Test accuracy':accuracy_score(yte,baseline_test), 'Test F1':f1_score(yte,baseline_test,zero_division=0)})
    for name, model in models.items():
        model.fit(Xtr,ytr)
        fitted[name]=model
        valpred=model.predict(Xv)
        testpred=model.predict(Xte)
        rows.append({'Model':name,'Validation accuracy':accuracy_score(yv,valpred),
                     'Test accuracy':accuracy_score(yte,testpred),'Test F1':f1_score(yte,testpred,zero_division=0)})
    scores=pd.DataFrame(rows)
    # Pick by validation only. Test is reported, never used to select the winner.
    winner=scores.iloc[1:].sort_values('Validation accuracy',ascending=False).iloc[0]['Model']
    best=fitted[winner]
    preds=best.predict(Xte)
    probs=_prob_up(best, Xte)
    direction=classification_stats(yte,preds)
    matrix=confusion_matrix(yte,preds,labels=[0,1])
    test_results=test[['Close','target_close','target_return','target_up']].copy()
    test_results['prediction_up']=preds
    test_results['probability_up']=probs

    # Price regression comparison: forecast next-day *return*, then convert to price.
    regressors={'Linear Regression':make_pipeline(StandardScaler(),LinearRegression()),
                'Random Forest Regressor':RandomForestRegressor(n_estimators=160,max_depth=6,min_samples_leaf=8,random_state=42,n_jobs=-1)}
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
    current_clf=candidate_classifiers()[winner]
    current_clf.fit(labeled[FEATURES],(labeled['target_return'] > 0).astype(int))
    current_reg=regressors[best_reg_name]
    current_reg.fit(labeled[FEATURES],labeled['target_return'])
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
                train=train,validation=val,test=test,best_model=best)


def iqr_outliers(series: pd.Series):
    q1,q3=series.quantile([.25,.75]); iqr=q3-q1
    lo,hi=q1-1.5*iqr,q3+1.5*iqr
    return series[(series<lo)|(series>hi)],lo,hi
