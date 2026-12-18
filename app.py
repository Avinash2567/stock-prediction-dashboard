import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from ml_core import normalize_ohlcv, engineer, train_and_evaluate, iqr_outliers, FEATURES

st.set_page_config(page_title='Stock Intelligence | ML Lab', page_icon='📈', layout='wide')
st.title('📈 Stock Intelligence — Machine Learning Dashboard')
st.caption('An academic, leakage-aware next-trading-session prediction demo. NOT investment advice.')

@st.cache_data(ttl=3600,show_spinner=False)
def get_market(ticker, start):
    import yfinance as yf
    df=yf.download(ticker,start=start,auto_adjust=True,progress=False,group_by='column')
    return normalize_ohlcv(df)

@st.cache_data(show_spinner=False)
def run_pipeline(df):
    feat=engineer(df)
    result=train_and_evaluate(feat)
    return feat, result

st.sidebar.header('Dataset & model')
source=st.sidebar.radio('Load dataset', ['Live / historical Yahoo Finance','Upload CSV'])
if source.startswith('Live'):
    ticker=st.sidebar.selectbox('Stock', ['AAPL','MSFT','NVDA','GOOGL','AMZN','RELIANCE.NS','TCS.NS','INFY.NS','^GSPC'])
    start=st.sidebar.selectbox('Start date', ['2015-01-01','2018-01-01','2020-01-01'],index=0)
    st.sidebar.caption('Data may be delayed; Yahoo Finance access requires internet.')
    try:
        with st.spinner('Fetching stock history...'):
            df=get_market(ticker,start)
    except Exception as exc:
        st.error(f'Could not retrieve data: {exc}. Upload a historical OHLCV CSV instead.')
        st.stop()
else:
    uploaded=st.sidebar.file_uploader('Upload Date,Open,High,Low,Close,Volume CSV',type='csv')
    if uploaded is None:
        st.info('Upload a historical daily OHLCV CSV to begin. The README links to a public dataset.')
        st.stop()
    try:
        raw=pd.read_csv(uploaded)
        ticker_cols=[c for c in raw.columns if str(c).lower() in ['ticker','symbol','stock']]
        if ticker_cols:
            name=ticker_cols[0]
            t=st.sidebar.selectbox('Ticker in CSV',sorted(raw[name].astype(str).unique()))
            raw=raw.loc[raw[name].astype(str)==t]
        df=normalize_ohlcv(raw)
    except Exception as exc:
        st.error(f'Invalid CSV: {exc}')
        st.stop()

try:
    feat,result=run_pipeline(df)
except Exception as exc:
    st.error(f'Cannot train models: {exc}')
    st.stop()

f=result['forecast']
a,b,c,d=st.columns(4)
a.metric('Most recent close',f"{f['last_close']:,.2f}")
b.metric('Forecast next-session close',f"{f['next_close']:,.2f}",f"{f['predicted_return']:.2%}")
c.metric('Probability of UP',f"{f['probability_up']:.1%}")
d.metric('Selected test accuracy',f"{result['direction']['Accuracy']:.1%}")
st.caption(f"Forecast based on information through {f['last_date']}. Predicts the NEXT trading session, not an intraday/live tick. The test metrics are on older, untouched historical data; today's forecast has no known outcome yet.")

tabs=st.tabs(['Market overview','Data quality & EDA','Models & metrics','Predictions','Methodology'])
with tabs[0]:
    fig=go.Figure()
    fig.add_trace(go.Candlestick(x=df.index,open=df['Open'],high=df['High'],low=df['Low'],close=df['Close'],name='OHLC'))
    fig.add_trace(go.Scatter(x=df.index,y=df['Close'].rolling(20).mean(),name='20-day SMA',line=dict(width=1.5)))
    fig.add_trace(go.Scatter(x=df.index,y=df['Close'].rolling(50).mean(),name='50-day SMA',line=dict(width=1.5)))
    fig.update_layout(title='Stock price: candles and moving averages',height=510,xaxis_rangeslider_visible=False)
    st.plotly_chart(fig,width='stretch')
    st.plotly_chart(px.bar(x=df.index,y=df['Volume'],title='Trading volume',labels={'x':'Date','y':'Volume'}),width='stretch')
with tabs[1]:
    st.subheader('Dataset audit')
    ca,cb,cc,cd=st.columns(4)
    ca.metric('Raw trading sessions',len(df));cb.metric('Feature-ready rows',len(feat))
    cc.metric('Missing values after cleaning',int(df.isna().sum().sum()))
    cd.metric('Duplicate dates after cleaning',int(df.index.duplicated().sum()))
    st.dataframe(df.tail(15),width='stretch')
    st.subheader('Correlation of engineered predictors')
    selected=['ret_1','ret_5','range_pct','vol_ratio_20','ma_ratio_20','volatility_20','rsi_14','target_return']
    corr=feat[selected].dropna().corr()
    st.plotly_chart(px.imshow(corr,text_auto='.2f',color_continuous_scale='RdBu',zmin=-1,zmax=1,aspect='auto',title='Pearson correlation (descriptive only, not causation)'),width='stretch')
    st.subheader('Return outliers — IQR method')
    daily=feat['ret_1'].dropna()*100
    out,lo,hi=iqr_outliers(daily)
    st.write(f'Q1 − 1.5 × IQR = **{lo:.2f}%**; Q3 + 1.5 × IQR = **{hi:.2f}%**. Found **{len(out)}** unusual daily moves ({len(out)/len(daily):.1%} of valid returns).')
    z=pd.DataFrame({'Date':daily.index,'Daily return (%)':daily.values})
    z['Flag']=np.where((z['Daily return (%)']<lo)|(z['Daily return (%)']>hi),'IQR outlier','Typical')
    st.plotly_chart(px.scatter(z,x='Date',y='Daily return (%)',color='Flag',title='Daily returns with outlier flags'),width='stretch')
    st.caption('Outliers are genuine candidate market shocks, not automatically bad rows. We flag them rather than delete them.')
    st.plotly_chart(px.histogram(z,x='Daily return (%)',nbins=65,title='Distribution of daily returns'),width='stretch')
with tabs[2]:
    st.subheader('Chronological train / validation / test')
    tr,va,te=result['train'],result['validation'],result['test']
    st.write(f"Train: **{tr.index[0].date()}–{tr.index[-1].date()}** ({len(tr)} sessions) · Validation: **{va.index[0].date()}–{va.index[-1].date()}** ({len(va)}) · Test: **{te.index[0].date()}–{te.index[-1].date()}** ({len(te)}). One label-boundary session excluded per split.")
    st.subheader('Classification: next-session UP vs DOWN')
    st.dataframe(result['scores'].style.format({'Validation accuracy':'{:.1%}','Test accuracy':'{:.1%}','Test F1':'{:.1%}'}),width='stretch')
    st.write(f"Selected using **validation accuracy**: **{result['winner']}** (test results were not used to choose).")
    m=result['direction']
    cols=st.columns(5)
    for col,k in zip(cols,['Accuracy','Balanced_Accuracy','Precision','Recall','F1']):col.metric(k.replace('_',' '),f'{m[k]:.1%}')
    cm=result['confusion']
    fig=px.imshow(cm,text_auto=True,x=['Predicted DOWN','Predicted UP'],y=['Actual DOWN','Actual UP'],color_continuous_scale='Blues',title='Confusion matrix on held-out test period')
    st.plotly_chart(fig,width='stretch')
    st.subheader('Regression: next-session closing price')
    st.dataframe(result['regression_scores'].style.format({'Validation MAE':'{:.3f}','Test MAE':'{:.3f}','Test RMSE':'{:.3f}','Test R²':'{:.3f}'}),width='stretch')
    st.caption('Price R² may look deceptively high for persistent prices: compare MAE against the no-change baseline.')
    imp=result['best_model']
    if hasattr(imp,'feature_importances_'):
        ranking=pd.Series(imp.feature_importances_,index=FEATURES).sort_values().tail(12)
        st.plotly_chart(px.bar(x=ranking.values,y=ranking.index,orientation='h',title='Selected model feature importance (model-dependent)'),width='stretch')
    elif hasattr(imp,'named_steps') and 'logisticregression' in imp.named_steps:
        weights=pd.Series(imp.named_steps['logisticregression'].coef_[0],index=FEATURES).sort_values()
        st.plotly_chart(px.bar(x=weights.values,y=weights.index,orientation='h',title='Standardized logistic coefficients'),width='stretch')
    else:
        st.caption('Selected classifier does not expose direct feature importances.')
with tabs[3]:
    tested=result['results']
    st.plotly_chart(px.line(tested.tail(125),y=['target_close','predicted_close'],title='Actual vs predicted next-session close (held-out test, last 125 observations)',labels={'value':'Price','variable':'Series'}),width='stretch')
    st.plotly_chart(px.scatter(tested,x='target_close',y='predicted_close',title='Predicted vs actual prices: held-out test'),width='stretch')
    st.subheader('Test predictions (downloadable)')
    st.dataframe(tested.tail(20).round(4),width='stretch')
    st.download_button('Download held-out predictions CSV',data=tested.to_csv().encode('utf-8'),file_name='heldout_predictions.csv',mime='text/csv')
with tabs[4]:
    st.markdown('''### Problem statement
    Predict whether a stock's **next trading session closes higher than the current session**, and separately estimate next-session closing price using only information available through the current close.

    ### Feature engineering
    Lagged returns, candle range, intraday return, relative volume, 5/10/20/50-day moving-average ratios, volatility, RSI, MACD. All features use **current or previous** data only.

    ### Target labels
    Direction = `1` when `Close(t+1) > Close(t)`, else `0`. Regression target = `Close(t+1)/Close(t) − 1`.

    ### Evaluation protocol
    Chronological **70%/15%/15%** train/validation/test, with a one-row gap across labeled boundaries to avoid target overlap. Model selection uses the validation partition only. The test partition is used for final independent reporting. Live forecast models are subsequently refit on all available labeled rows.

    ### Caveats
    Historical prediction is not guaranteed future performance. Market direction is noisy; high regression R² for price levels alone is insufficient. Price adjustments, changing market regimes, transaction costs, data-source limitations, and external news can affect forecasts. The chart is not evidence of profitable trading.''')
