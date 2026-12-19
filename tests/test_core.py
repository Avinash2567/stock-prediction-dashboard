import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from ml_core import (FEATURE_GLOSSARY, FEATURES, METRIC_GLOSSARY, _prob_up,
                     build_beginner_summary, candidate_classifiers,
                     compute_shap_summary, engineer, iqr_outliers,
                     normalize_ohlcv, prepare_splits, run_backtest,
                     train_and_evaluate)

def sample_data(n=650):
    rng=np.random.default_rng(42)
    prices=100*np.exp(np.cumsum(rng.normal(.0003,.012,n)))
    opening=prices*(1+rng.normal(0,.002,n))
    return pd.DataFrame({'Date':pd.bdate_range('2022-01-01',periods=n),
                         'Open':opening, 'High':np.maximum(opening,prices)*1.004,
                         'Low':np.minimum(opening,prices)*.996,
                         'Close':prices,'Volume':rng.integers(100000,5000000,n)})

def test_pipeline():
    # Synthetic rows in TEST ONLY. No synthetic prices are shipped as real stock data.
    data=normalize_ohlcv(sample_data())
    feat=engineer(data)
    assert len(feat)>550
    assert np.isnan(feat['target_return'].iloc[-1])
    tr,va,te=prepare_splits(feat)
    assert tr.index.max()<va.index.min()<te.index.min()
    res=train_and_evaluate(feat)
    assert 0<=res['direction']['Accuracy']<=1
    assert res['results']['predicted_close'].notna().all()

def test_regression_out_of_sample_isolation():
    feat=engineer(normalize_ohlcv(sample_data()))
    tr,_,te=prepare_splits(feat)
    res=train_and_evaluate(feat)
    def make_reg(name):
        if name=='Linear Regression':
            return make_pipeline(StandardScaler(),LinearRegression())
        if name=='XGBoost Regressor':
            return XGBRegressor(n_estimators=150,max_depth=3,learning_rate=0.05,subsample=0.8,colsample_bytree=0.8,reg_lambda=2.0,random_state=42,n_jobs=2)
        return RandomForestRegressor(n_estimators=160,max_depth=6,min_samples_leaf=8,random_state=42,n_jobs=-1)
    pre_refit=make_reg(res['reg_winner'])
    pre_refit.fit(tr[FEATURES],tr['target_return'])
    expected=te['Close'].to_numpy()*(1+pre_refit.predict(te[FEATURES]))
    labeled=feat.dropna(subset=['target_return'])
    full_refit=make_reg(res['reg_winner'])
    full_refit.fit(labeled[FEATURES],labeled['target_return'])
    leaked=te['Close'].to_numpy()*(1+full_refit.predict(te[FEATURES]))
    actual=res['results']['predicted_close'].to_numpy()
    assert np.allclose(actual,expected)
    assert not np.allclose(actual,leaked)

def test_prob_up_single_class():
    X=np.array([[0.0,1.0],[1.0,2.0],[2.0,3.0],[3.0,4.0]])
    clf_zero=RandomForestClassifier(n_estimators=10,random_state=42).fit(X,np.zeros(len(X),dtype=int))
    clf_one=RandomForestClassifier(n_estimators=10,random_state=42).fit(X,np.ones(len(X),dtype=int))
    assert np.allclose(_prob_up(clf_zero,X),0.0)
    assert np.allclose(_prob_up(clf_one,X),1.0)

def test_iqr_outliers():
    s=pd.Series([1.0,2.0,2.5,3.0,3.5,4.0,5.0,50.0,-40.0])
    out,lo,hi=iqr_outliers(s)
    assert lo < 0 < hi
    assert set(out.tolist())=={50.0,-40.0}

def test_normalize_ohlcv_rejects_short_data():
    with pytest.raises(ValueError,match='300'):
        normalize_ohlcv(sample_data(299))

def test_walk_forward_cv():
    feat=engineer(normalize_ohlcv(sample_data(n=650)))
    res=train_and_evaluate(feat)
    assert 'walk_forward' in res
    wf=res['walk_forward']
    expected_cols=['Model','Folds','Mean Accuracy','Min Accuracy','Max Accuracy','Mean F1','Mean Brier']
    assert list(wf.columns)==expected_cols
    assert 'XGBoost' in set(wf['Model'])
    assert (wf['Folds']>=4).all()
    assert ((wf['Mean Accuracy']>=0)&(wf['Mean Accuracy']<=1)).all()
    assert ((wf['Mean Brier']>=0)&(wf['Mean Brier']<=1)).all()

def test_xgboost_in_pipeline():
    feat=engineer(normalize_ohlcv(sample_data(n=650)))
    res=train_and_evaluate(feat)
    scores=res['scores']
    assert 'Test Brier' in scores.columns
    assert 'XGBoost' in set(scores['Model'])
    assert np.isfinite(scores['Test Brier']).all()
    reg_scores=res['regression_scores']
    xgb_row=reg_scores.loc[reg_scores['Model']=='XGBoost Regressor']
    assert len(xgb_row)==1
    assert np.isfinite(xgb_row[['Validation MAE','Test MAE','Test RMSE','Test R²']].to_numpy()).all()


def test_backtest_bh_equivalence():
    dates = pd.bdate_range('2024-01-01', periods=6)
    test_df = pd.DataFrame(
        {
            'prob_up': [0.2, 0.8, 0.4, 0.9, 0.1, 0.6],
            'target_return': [0.01, -0.02, 0.015, 0.005, -0.01, 0.02],
        },
        index=dates,
    )
    bt = run_backtest(test_df, cost_bps=0.0, threshold=0.0, initial_capital=10000.0)
    curve = bt['curve']
    assert np.allclose(curve['strategy_equity'], curve['buy_hold_equity'])
    assert np.allclose(curve['strategy_dd'], curve['bh_dd'])
    assert np.isclose(bt['metrics']['final_capital'], bt['metrics']['bh_final_capital'])


def test_backtest_cost_and_flat_edge():
    dates = pd.bdate_range('2024-01-01', periods=6)
    test_df = pd.DataFrame(
        {
            'prob_up': [0.7, 0.3, 0.8, 0.2, 0.6, 0.4],
            'target_return': [0.01, -0.01, 0.02, -0.005, 0.01, 0.005],
        },
        index=dates,
    )
    bt_low = run_backtest(test_df, cost_bps=5.0, threshold=0.50, initial_capital=10000.0)
    bt_high = run_backtest(test_df, cost_bps=25.0, threshold=0.50, initial_capital=10000.0)
    assert bt_low['metrics']['n_trades'] > 0
    assert bt_high['metrics']['final_capital'] < bt_low['metrics']['final_capital']

    bt_flat = run_backtest(test_df, cost_bps=10.0, threshold=1.01, initial_capital=10000.0)
    assert bt_flat['metrics']['n_trades'] == 0
    assert bt_flat['metrics']['final_capital'] == pytest.approx(10000.0)
    assert np.allclose(bt_flat['curve']['strategy_equity'], 10000.0)
    assert bt_flat['metrics']['max_drawdown'] == pytest.approx(0.0)
    assert np.allclose(bt_flat['curve']['strategy_dd'], 0.0)


def test_backtest_from_pipeline():
    feat = engineer(normalize_ohlcv(sample_data(n=650)))
    tr, _, te = prepare_splits(feat)
    res = train_and_evaluate(feat)
    results = res['results']
    assert {'prob_up', 'pred_up', 'target_return'}.issubset(results.columns)
    assert set(results['pred_up'].unique()).issubset({0, 1})

    pre_clf = candidate_classifiers()[res['winner']]
    pre_clf.fit(tr[FEATURES], tr['target_up'])
    expected_prob = _prob_up(pre_clf, te[FEATURES])
    expected_pred = pre_clf.predict(te[FEATURES])

    labeled = feat.dropna(subset=['target_return'])
    full_clf = candidate_classifiers()[res['winner']]
    full_clf.fit(labeled[FEATURES], (labeled['target_return'] > 0).astype(int))
    leaked_prob = _prob_up(full_clf, te[FEATURES])

    assert np.allclose(results['prob_up'].to_numpy(), expected_prob)
    assert np.array_equal(results['pred_up'].to_numpy(), expected_pred)
    assert not np.allclose(results['prob_up'].to_numpy(), leaked_prob)

    bt = run_backtest(results)
    metrics = bt['metrics']
    assert np.isfinite(metrics['sharpe'])
    assert np.isfinite(metrics['sortino'])
    assert np.isfinite(metrics['max_drawdown'])
    assert metrics['max_drawdown'] <= 0.0


def test_shap_all_classifiers():
    feat = engineer(normalize_ohlcv(sample_data(n=650)))
    tr, _, te = prepare_splits(feat)
    X_bg = tr[FEATURES]
    y_bg = tr['target_up']
    X_row = te[FEATURES].iloc[[-1]]
    for name, clf in candidate_classifiers().items():
        clf.fit(X_bg, y_bg)
        summary = compute_shap_summary(clf, X_bg, X_row)
        assert np.isfinite(summary['base_value']), name
        assert len(summary['local']) == 18, name
        assert len(summary['global']) == 18, name
        assert np.isfinite(summary['local']['shap_value']).all(), name
        assert np.isfinite(summary['local']['value']).all(), name
        assert np.isfinite(summary['global']['mean_abs_shap']).all(), name


def test_calibration_and_shap_in_pipeline():
    feat = engineer(normalize_ohlcv(sample_data(n=650)))
    res = train_and_evaluate(feat)
    cal = res['calibration']
    assert cal is not None
    assert 0.0 <= cal['raw_test_brier'] <= 1.0
    assert 0.0 <= cal['cal_test_brier'] <= 1.0
    assert not cal['reliability'].empty
    assert {'bin_center', 'mean_pred', 'actual_up_rate', 'count'}.issubset(cal['reliability'].columns)
    shap_res = res['shap']
    assert len(shap_res['local']) == 18
    assert np.isfinite(shap_res['local']['shap_value']).all()
    assert np.isfinite(shap_res['local']['value']).all()


def test_glossary_complete():
    assert set(FEATURES).issubset(FEATURE_GLOSSARY.keys())
    for feat_name in FEATURES:
        entry = FEATURE_GLOSSARY[feat_name]
        assert isinstance(entry['label'], str) and entry['label'].strip()
        assert isinstance(entry['analogy'], str) and entry['analogy'].strip()
    assert {'prob_up', 'accuracy', 'brier', 'sharpe', 'sortino', 'max_drawdown', 'volatility', 'calibration'}.issubset(METRIC_GLOSSARY.keys())


def test_beginner_summary_fields_and_currency():
    raw = normalize_ohlcv(sample_data(n=650))
    feat = engineer(raw)
    res = train_and_evaluate(feat)

    summary_in = build_beginner_summary(raw, res, 'RELIANCE.NS')
    summary_us = build_beginner_summary(raw, res, 'AAPL')

    assert summary_in['currency_symbol'] == '₹'
    assert summary_us['currency_symbol'] == '$'
    assert summary_us['base_amount'] == 10000.0
    assert summary_us['risk_level'] in {'Low', 'Moderate', 'High'}
    assert summary_us['rough_month_drop_pct'] <= 0.0
    assert len(summary_us['top_drivers']) <= 3
    assert summary_us['regime'] in {'Low-Vol Uptrend', 'High-Vol Choppy', 'Downtrend', 'Sideways / Mixed'}
    assert isinstance(summary_us['honesty_note'], str) and len(summary_us['honesty_note']) > 0
