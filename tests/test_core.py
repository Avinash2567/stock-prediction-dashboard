import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from ml_core import (FEATURES, _prob_up, engineer, iqr_outliers,
                     normalize_ohlcv, prepare_splits, train_and_evaluate)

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
