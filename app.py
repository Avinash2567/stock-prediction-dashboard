import json
import os
import psycopg
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from ai_briefing import build_payload, generate_ai_briefing
from comparator import align_close_prices, compute_comparison, fetch_multiple_closes
from forecast_log import (check_db_status, compute_track_record,
                          fetch_forecast_history, get_database_url,
                          init_schema, log_forecast, resolve_pending_forecasts)
from news_sentiment import analyze_news_sentiment, detect_signal_conflict, fetch_ticker_news
from rag_filings import (answer_from_chunks, chunk_pages, embed_texts,
                         extract_pdf_pages, init_rag_schema, list_filings,
                         retrieve_chunks_keyword, retrieve_similar_chunks,
                         store_filing_chunks)
from ml_core import (FEATURE_GLOSSARY, FEATURES, METRIC_GLOSSARY,
                     build_beginner_summary, engineer, iqr_outliers,
                     normalize_ohlcv, run_backtest, train_and_evaluate)

st.set_page_config(page_title='Stock Intelligence | ML Lab', page_icon='📈', layout='wide')
st.title('📈 Stock Intelligence — Machine Learning Dashboard')
st.caption('An academic, leakage-aware next-trading-session prediction demo. NOT investment advice.')
mode = st.segmented_control(
    'View mode',
    ['Beginner Mode', 'Quant Mode'],
    selection_mode='single',
    default='Beginner Mode',
    required=True,
    key='view_mode',
)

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


@st.cache_data(ttl=3600, show_spinner=False)
def cached_ai_briefing(ticker_key, as_of_date, payload_json, api_key_or_none, _summary, _result):
    return generate_ai_briefing(
        ticker=ticker_key,
        as_of_date=as_of_date,
        summary=_summary,
        res=_result,
        api_key=api_key_or_none,
    )


@st.cache_data(ttl=1800, show_spinner=False)
def cached_fetch_news(ticker_symbol):
    return fetch_ticker_news(ticker_symbol)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_fetch_multi(tickers_tuple: tuple[str, ...], start: str):
    return fetch_multiple_closes(list(tickers_tuple), start)


def render_comparator(current_ticker: str, start_date: str, key_prefix: str):
    presets = ['AAPL', 'MSFT', 'GOOGL', 'NVDA', 'RELIANCE.NS', 'TCS.NS', 'INFY.NS', 'HDFCBANK.NS', '^GSPC', '^NSEI']
    cur = str(current_ticker).strip().upper()
    options = list(dict.fromkeys(([cur] if cur else []) + presets))
    if cur:
        peer = 'TCS.NS' if (cur.endswith('.NS') and cur != 'TCS.NS') else ('RELIANCE.NS' if cur == 'TCS.NS' else ('MSFT' if cur != 'MSFT' else 'AAPL'))
        default_pair = [cur, peer]
    else:
        default_pair = ['AAPL', 'MSFT']

    selected = st.multiselect(
        'Select 2 to 3 stocks to compare',
        options=options,
        default=default_pair,
        max_selections=3,
        accept_new_options=True,
        key=f'{key_prefix}_cmp_tickers',
    )
    selected_clean = tuple(dict.fromkeys(str(t).strip().upper() for t in selected if str(t).strip()))
    state_key = f'{key_prefix}_cmp_result'

    if st.button('Compare Selected Stocks', key=f'{key_prefix}_cmp_btn'):
        if len(selected_clean) < 2:
            st.warning('Please select at least 2 tickers to compare.')
        else:
            with st.spinner('Downloading and aligning stock histories...'):
                price_map, errors = cached_fetch_multi(selected_clean, str(start_date))
                st.session_state[state_key] = {
                    'price_map': price_map,
                    'errors': errors,
                }

    entry = st.session_state.get(state_key)
    if entry is None:
        st.caption('Pick 2 to 3 tickers and click **Compare Selected Stocks** to compare growth, drawdowns, and correlation.')
        return

    for err_t, err_msg in entry['errors'].items():
        st.warning(f'Skipped {err_t}: {err_msg}')

    try:
        aligned = align_close_prices(entry['price_map'])
        comp = compute_comparison(aligned)
    except ValueError as exc:
        st.warning(str(exc))
        return

    st.dataframe(comp['metrics'], width='stretch', hide_index=True)
    st.caption(f"Compared across {comp['overlap_days']} overlapping trading days ({comp['start_date']} to {comp['end_date']}).")

    g_fig = go.Figure()
    for col in comp['normalized'].columns:
        g_fig.add_trace(go.Scatter(x=comp['normalized'].index, y=comp['normalized'][col], name=col, mode='lines'))
    g_fig.update_layout(title='Growth of 100', xaxis_title='Date', yaxis_title='Indexed Value (Start = 100)', height=400)
    st.plotly_chart(g_fig, width='stretch')
    st.caption('Rebasing every stock to 100 on the first shared day removes share-price and currency differences so growth rates are comparable.')

    dd_fig = go.Figure()
    for col in comp['drawdowns'].columns:
        dd_fig.add_trace(go.Scatter(x=comp['drawdowns'].index, y=comp['drawdowns'][col] * 100.0, name=col, mode='lines'))
    dd_fig.update_layout(title='Underwater Drawdowns (%)', xaxis_title='Date', yaxis_title='Drawdown (%)', height=360)
    st.plotly_chart(dd_fig, width='stretch')

    corr_fig = px.imshow(
        comp['correlation'],
        text_auto='.2f',
        color_continuous_scale='RdBu_r',
        zmin=-1,
        zmax=1,
        aspect='auto',
        title='Return Correlation Heatmap',
    )
    st.plotly_chart(corr_fig, width='stretch')
    div = comp['diversification']
    st.info(f"**{div['label']}** (avg pairwise correlation: {div['avg_corr']:.2f}) — {div['note']}")


def render_filing_rag(ticker_sym: str, api_key: str | None, key_prefix: str):
    rag_ticker = (ticker_sym or 'CSV').strip().upper()
    db_url = get_database_url()
    db_ok, _ = check_db_status(db_url)
    has_key = bool(api_key or os.getenv('GEMINI_API_KEY'))
    use_pgvector = bool(db_ok and has_key)

    if use_pgvector:
        st.caption('Storage mode: **Postgres pgvector** (persistent vector embeddings).')
    else:
        st.info(
            '**Quick In-Memory Mode** — chunks stay in this browser session and match via keyword overlap '
            '(with extractive page snippets if no Gemini API key is set).'
        )

    mem_docs_key = f'{key_prefix}_rag_docs'
    ans_state_key = f'{key_prefix}_rag_answer'
    active_doc_key = f'{key_prefix}_rag_active_doc_id'
    if mem_docs_key not in st.session_state:
        st.session_state[mem_docs_key] = {}

    uploaded_pdf = st.file_uploader(
        'Upload earnings release or annual report (PDF)',
        type=['pdf'],
        key=f'{key_prefix}_rag_pdf',
    )
    if st.button('Process / Index PDF', key=f'{key_prefix}_rag_index_btn'):
        if uploaded_pdf is None:
            st.warning('Please upload a PDF file first.')
        else:
            try:
                file_bytes = uploaded_pdf.getvalue()
                with st.spinner('Extracting and indexing PDF pages...'):
                    pages = extract_pdf_pages(file_bytes)
                    chunks = chunk_pages(pages)
                    if use_pgvector:
                        embeddings = embed_texts([c['content'] for c in chunks], api_key=api_key)
                        with psycopg.connect(db_url, connect_timeout=3) as conn:
                            init_rag_schema(conn)
                            res_store = store_filing_chunks(
                                conn, rag_ticker, uploaded_pdf.name, file_bytes, chunks, embeddings
                            )
                        if res_store['status'] == 'indexed':
                            st.session_state[active_doc_key] = res_store['doc_id']
                            st.success(
                                f"Indexed {uploaded_pdf.name} ({len(pages)} pages, {res_store['chunk_count']} chunks) in pgvector."
                            )
                        else:
                            st.info(f"{uploaded_pdf.name} is already indexed for {rag_ticker}.")
                    else:
                        st.session_state[mem_docs_key][uploaded_pdf.name] = {
                            'filename': uploaded_pdf.name,
                            'page_count': len(pages),
                            'chunks': chunks,
                        }
                        st.success(
                            f"Indexed {uploaded_pdf.name} ({len(pages)} pages, {len(chunks)} chunks) in session memory."
                        )
            except Exception as exc:
                st.warning(f'Could not process PDF: {exc}')

    selected_pg_doc_id = None
    selected_mem_chunks = None
    if use_pgvector:
        saved_docs = []
        try:
            with psycopg.connect(db_url, connect_timeout=3) as conn:
                saved_docs = list_filings(conn, ticker=rag_ticker)
        except Exception:
            saved_docs = []
        if saved_docs:
            labels = {
                d['id']: f"{d['filename']} ({d['page_count']} pages, {d['chunk_count']} chunks)"
                for d in saved_docs
            }
            doc_ids = list(labels.keys())
            default_idx = doc_ids.index(st.session_state[active_doc_key]) if st.session_state.get(active_doc_key) in doc_ids else 0
            selected_pg_doc_id = st.selectbox(
                'Indexed filings (Postgres)',
                options=doc_ids,
                index=default_idx,
                format_func=lambda did: labels[did],
                key=f'{key_prefix}_rag_pg_select',
            )
    else:
        mem_docs = st.session_state[mem_docs_key]
        if mem_docs:
            doc_name = st.selectbox(
                'Indexed filings (session)',
                options=list(mem_docs.keys()),
                key=f'{key_prefix}_rag_mem_select',
            )
            selected_mem_chunks = mem_docs[doc_name]['chunks']

    question = st.text_input(
        'Ask a question about this filing',
        placeholder='e.g., What did management report for revenue or gross margin?',
        key=f'{key_prefix}_rag_question',
    )
    if st.button('Ask Filing', key=f'{key_prefix}_rag_ask_btn'):
        if not question.strip():
            st.warning('Please enter a question first.')
        elif use_pgvector and selected_pg_doc_id is None:
            st.warning('Upload and click **Process / Index PDF** first.')
        elif not use_pgvector and not selected_mem_chunks:
            st.warning('Upload and click **Process / Index PDF** first.')
        else:
            try:
                with st.spinner('Retrieving passages and answering...'):
                    if use_pgvector:
                        q_emb = embed_texts([question], api_key=api_key)[0]
                        with psycopg.connect(db_url, connect_timeout=3) as conn:
                            retrieved = retrieve_similar_chunks(conn, selected_pg_doc_id, q_emb, top_k=4)
                    else:
                        retrieved = retrieve_chunks_keyword(selected_mem_chunks, question, top_k=4)
                    st.session_state[ans_state_key] = answer_from_chunks(
                        question, retrieved, rag_ticker, api_key=api_key
                    )
            except Exception as exc:
                st.warning(f'Could not answer question: {exc}')

    rag_res = st.session_state.get(ans_state_key)
    if rag_res is not None:
        if rag_res['source'] == 'extractive_fallback':
            st.info(f"Extractive fallback ({rag_res['reason']})")
        elif rag_res['grounded']:
            st.success(f"Grounded with citations ({rag_res['model']})")
        else:
            st.warning('Insufficient evidence in retrieved excerpts')

        st.write(rag_res['answer'])
        if rag_res['citations']:
            st.markdown('**Citations**')
            for cit in rag_res['citations']:
                st.markdown(f"- Page {cit['page']}: \"{cit['quote']}\"")
        if rag_res['retrieved_chunks']:
            with st.expander('View retrieved excerpts'):
                for ch in rag_res['retrieved_chunks']:
                    st.markdown(f"**Page {ch['page']}** · similarity `{ch.get('similarity', 0.0):.3f}`")
                    st.caption(ch['content'])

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
        ticker=''
        ticker_cols=[c for c in raw.columns if str(c).lower() in ['ticker','symbol','stock']]
        if ticker_cols:
            name=ticker_cols[0]
            ticker=st.sidebar.selectbox('Ticker in CSV',sorted(raw[name].astype(str).unique()))
            raw=raw.loc[raw[name].astype(str)==ticker]
        df=normalize_ohlcv(raw)
        start=str(df.index[0].date())
    except Exception as exc:
        st.error(f'Invalid CSV: {exc}')
        st.stop()

with st.sidebar.expander('AI Briefing (Optional Gemini API)', expanded=False):
    gemini_key = st.text_input(
        'Gemini API key',
        type='password',
        help='Reads GEMINI_API_KEY env var if blank. Key is never stored or committed.',
    )

try:
    feat,result=run_pipeline(df)
except Exception as exc:
    st.error(f'Cannot train models: {exc}')
    st.stop()

f=result['forecast']
a,b,c,d=st.columns(4)
a.metric('Most recent close',f"{f['last_close']:,.2f}")
b.metric('Forecast next-session close',f"{f['next_close']:,.2f}",f"{f['predicted_return']:.2%}")
c.metric('Probability of UP',f"{f['probability_up']:.1%}",help=METRIC_GLOSSARY['prob_up'])
d.metric('Selected test accuracy',f"{result['direction']['Accuracy']:.1%}",help=METRIC_GLOSSARY['accuracy'])
st.caption(f"Forecast based on information through {f['last_date']}. Predicts the NEXT trading session, not an intraday/live tick. The test metrics are on older, untouched historical data; today's forecast has no known outcome yet.")

if mode == 'Beginner Mode':
    summary = build_beginner_summary(df, result, ticker)
    sym = summary['currency_symbol']
    base_str = f"{sym}{summary['base_amount']:,.0f}"
    rough_str = f"~{sym}{summary['rough_month_loss_amt']:,.0f} on {base_str}"

    b1, b2, b3 = st.columns(3)
    b1.metric(
        'Direction Bias',
        f"{summary['prob_up']:.0%} UP",
        f"{summary['direction_label']} ({summary['edge_strength']})",
        delta_color='off',
        border=True,
        help=METRIC_GLOSSARY['prob_up'],
    )
    b2.metric(
        'Risk Meter',
        f"{summary['risk_level']} ({summary['annualized_vol']:.0%}/yr)",
        f"Rough month: {rough_str}",
        delta_color='off',
        border=True,
        help=METRIC_GLOSSARY['volatility'],
    )
    b3.metric(
        'Market Mood (Regime)',
        summary['regime'],
        '50-day & 200-day trend check',
        delta_color='off',
        border=True,
        help=summary['regime_note'],
    )
    st.caption(summary['regime_note'])

    with st.container(border=True):
        st.subheader('AI Plain-English Briefing')
        briefing_ticker = ticker or 'CSV'
        briefing_key = (briefing_ticker, f['last_date'])
        if 'ai_briefings' not in st.session_state:
            st.session_state['ai_briefings'] = {}
        if st.button('Generate / Refresh AI Briefing', key='gen_ai_briefing_btn'):
            payload_json = json.dumps(
                build_payload(briefing_ticker, f['last_date'], summary, result),
                sort_keys=True,
            )
            with st.spinner('Generating plain-English briefing...'):
                st.session_state['ai_briefings'][briefing_key] = cached_ai_briefing(
                    briefing_ticker,
                    f['last_date'],
                    payload_json,
                    gemini_key or None,
                    summary,
                    result,
                )
        active_briefing = st.session_state['ai_briefings'].get(briefing_key)
        if active_briefing is None:
            st.caption(
                'Click **Generate / Refresh AI Briefing** to create a plain-English summary '
                '(uses Gemini if an API key is available, or an offline deterministic briefing otherwise).'
            )
        else:
            b_data = active_briefing['briefing']
            st.markdown(f"**{b_data['headline']}**")
            st.write(b_data['plain_english_summary'])
            ac1, ac2, ac3 = st.columns(3)
            with ac1:
                st.markdown('**Factors leaning UP**')
                for item in b_data['bull_points']:
                    st.markdown(f'- {item}')
            with ac2:
                st.markdown('**Risk warnings**')
                for item in b_data['risk_warnings']:
                    st.markdown(f'- {item}')
            with ac3:
                st.markdown('**What to check next**')
                for item in b_data['what_to_check_next']:
                    st.markdown(f'- {item}')
            if active_briefing['source'] == 'gemini':
                st.caption(f"Source: `{active_briefing['model']}` · Edge: {b_data['edge_label']}")
            else:
                st.caption(f"Source: Deterministic fallback ({active_briefing['reason']}) · Edge: {b_data['edge_label']}")

    with st.container(border=True):
        st.subheader('Recent News & Signal Conflict Check')
        news_ticker = ticker or ''
        news_state_key = news_ticker or 'CSV'
        if 'news_analyses' not in st.session_state:
            st.session_state['news_analyses'] = {}
        if st.button('Fetch & Analyze Recent News', key='fetch_analyze_news_btn'):
            if not news_ticker:
                st.session_state['news_analyses'][news_state_key] = {
                    'fetch_error': 'No ticker symbol detected in the uploaded CSV for news lookup.',
                    'report': analyze_news_sentiment([], 'CSV', api_key=gemini_key or None),
                }
            else:
                with st.spinner('Fetching and analyzing recent headlines...'):
                    headlines, fetch_err = cached_fetch_news(news_ticker)
                    report = analyze_news_sentiment(
                        headlines,
                        news_ticker,
                        api_key=gemini_key or None,
                    )
                    st.session_state['news_analyses'][news_state_key] = {
                        'fetch_error': fetch_err,
                        'report': report,
                    }
        news_state = st.session_state['news_analyses'].get(news_state_key)
        if news_state is None:
            st.caption(
                'Click **Fetch & Analyze Recent News** to check recent Yahoo Finance headlines against the price model.'
            )
        else:
            if news_state['fetch_error']:
                st.info(f"Could not load live headlines ({news_state['fetch_error']}).")
            report = news_state['report']
            agg = report['aggregate']
            conflict = detect_signal_conflict(
                summary['prob_up'],
                agg['avg_score'],
                len(report['items']),
            )
            banner_fn = getattr(st, conflict['severity'], st.info)
            banner_fn(f"**{conflict['status']}**: {conflict['message']}")
            st.write(report['overall_summary'])
            if report['source'] == 'gemini':
                st.caption(
                    f"Source: `{report['model']}` · Sentiment: {agg['label']} "
                    f"({agg['positive']} positive, {agg['neutral']} neutral, {agg['negative']} negative)"
                )
            elif report['source'] == 'keyword_fallback':
                st.caption(
                    f"Source: Keyword fallback ({report['reason']}) · Sentiment: {agg['label']} "
                    f"({agg['positive']} positive, {agg['neutral']} neutral, {agg['negative']} negative)"
                )
            else:
                st.caption('Source: No headlines analyzed')

            if report['items']:
                badge_map = {'positive': '🟢 Positive', 'neutral': '⚪ Neutral', 'negative': '🔴 Negative'}
                for item in report['items']:
                    badge = badge_map.get(item['sentiment'], '⚪ Neutral')
                    title_md = f"[{item['title']}]({item['url']})" if item.get('url') else item['title']
                    meta = ' · '.join(p for p in [item.get('pub_date'), item.get('publisher'), item.get('event_type')] if p)
                    st.markdown(f"- {badge} · {meta} — {title_md}")
                    if item.get('one_line_impact'):
                        st.caption(item['one_line_impact'])

    st.subheader('Why the model leans this way')
    if not summary['top_drivers']:
        st.caption('Plain-English feature drivers are unavailable for this fit.')
    else:
        d_cols = st.columns(len(summary['top_drivers']))
        for col, drv in zip(d_cols, summary['top_drivers']):
            with col.container(border=True):
                arrow = '▲' if drv['effect'] == 'pushes UP' else '▼'
                st.markdown(f"**{drv['label']}** — {arrow} *{drv['effect']}*")
                st.caption(drv['analogy'])

    st.info(summary['honesty_note'])

    btabs = st.tabs(['Simple Chart', 'What If I Invested?', 'Glossary', 'Compare Stocks', 'Filing Q&A'])
    with btabs[0]:
        s_fig = go.Figure()
        s_fig.add_trace(go.Scatter(x=df.index, y=df['Close'], name='Closing Price', mode='lines'))
        s_fig.add_trace(go.Scatter(x=df.index, y=df['Close'].rolling(20).mean(), name='20-Day Average', mode='lines'))
        s_fig.add_trace(go.Scatter(x=df.index, y=df['Close'].rolling(50).mean(), name='50-Day Average', mode='lines'))
        s_fig.update_layout(title='Closing Price & Smooth Trend Lines', xaxis_title='Date', yaxis_title=f'Price ({sym})', height=440)
        st.plotly_chart(s_fig, width='stretch')
        st.caption('When the closing price stays above the 20-day and 50-day average lines, the stock has generally been in a steadier uptrend.')
    with btabs[1]:
        wc1, wc2 = st.columns(2)
        start_amt = wc1.slider(
            f'Starting amount ({sym})',
            min_value=1000,
            max_value=100000,
            value=int(summary['base_amount']),
            step=1000,
            key='beg_start_amt',
        )
        fee_presets = {
            'Zero fee (0 bps)': 0.0,
            'Low-cost broker (10 bps per side)': 10.0,
            'Retail fee + slippage (25 bps per side)': 25.0,
        }
        fee_label = wc2.selectbox('Trading fee preset', list(fee_presets.keys()), index=1, key='beg_fee_preset')
        sim = run_backtest(result['results'], cost_bps=fee_presets[fee_label], threshold=0.50, initial_capital=float(start_amt))
        sm = sim['metrics']
        sc = sim['curve']
        m1, m2, m3 = st.columns(3)
        m1.metric('Strategy Ending Value', f"{sym}{sm['final_capital']:,.0f}", f"{sm['total_return']:+.1%}", border=True)
        m2.metric('Buy & Hold Ending Value', f"{sym}{sm['bh_final_capital']:,.0f}", f"{sm['bh_return']:+.1%}", border=True)
        m3.metric('Worst Drop Along the Way', f"{sm['max_drawdown']:.1%}", f"{sm['n_trades']} trades", delta_color='off', border=True)
        w_fig = go.Figure()
        w_fig.add_trace(go.Scatter(x=sc.index, y=sc['strategy_equity'], name='Model Strategy', mode='lines'))
        w_fig.add_trace(go.Scatter(x=sc.index, y=sc['buy_hold_equity'], name='Buy & Hold', mode='lines', line=dict(dash='dash')))
        w_fig.update_layout(title='Simulated Portfolio Value on Untouched Test Days', xaxis_title='Date', yaxis_title=f'Value ({sym})', height=380)
        st.plotly_chart(w_fig, width='stretch')
        st.caption('Academic simulation on untouched historical test days after trading fees; past simulations do not guarantee future results.')
    with btabs[2]:
        glossary_rows = [
            {'Category': 'Price & Volume Clues', 'Name': meta['label'], 'Code': feat_key, 'Plain-English Meaning': meta['analogy']}
            for feat_key, meta in FEATURE_GLOSSARY.items()
        ] + [
            {'Category': 'Scorecard Metrics', 'Name': m_key.replace('_', ' ').title(), 'Code': m_key, 'Plain-English Meaning': m_desc}
            for m_key, m_desc in METRIC_GLOSSARY.items()
        ]
        st.dataframe(pd.DataFrame(glossary_rows), width='stretch', hide_index=True)
    with btabs[3]:
        render_comparator(ticker, start, 'beg')
    with btabs[4]:
        render_filing_rag(ticker, gemini_key or None, 'beg')
else:
    tabs=st.tabs(['Market overview','Data quality & EDA','Models & metrics','Predictions','Backtesting','Methodology','Compare','Live Track Record','Filing Q&A'])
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
        st.dataframe(result['scores'].style.format({'Validation accuracy':'{:.1%}','Test accuracy':'{:.1%}','Test F1':'{:.1%}','Test Brier':'{:.4f}'}),width='stretch')
        st.subheader('Walk-forward validation (5 expanding folds, 1-day gap)')
        st.dataframe(result['walk_forward'].style.format({'Mean Accuracy':'{:.1%}','Min Accuracy':'{:.1%}','Max Accuracy':'{:.1%}','Mean F1':'{:.1%}','Mean Brier':'{:.4f}'}),width='stretch')
        st.caption('Average and worst-case scores across multiple past windows are more reliable than one holdout slice.')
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

        st.subheader('SHAP Explainability (Live Forecast)')
        shap_info = result.get('shap')
        if not shap_info or shap_info.get('output_space') == 'unavailable' or shap_info['local'].empty:
            st.caption('SHAP explainability is unavailable for the current fit.')
        else:
            local_top = shap_info['local'].head(10).iloc[::-1]
            colors = ['#2ca02c' if v >= 0 else '#d62728' for v in local_top['shap_value']]
            local_fig = go.Figure(
                go.Bar(
                    x=local_top['shap_value'],
                    y=[f"{feat_name} ({val:.4g})" for feat_name, val in zip(local_top['feature'], local_top['value'])],
                    orientation='h',
                    marker_color=colors,
                )
            )
            local_fig.update_layout(
                title='Top 10 local drivers for latest session (green = pushes UP, red = pushes DOWN)',
                xaxis_title=f"SHAP contribution ({shap_info['output_space']})",
                yaxis_title='Feature (latest value)',
                height=380,
            )
            global_top = shap_info['global'].head(10).iloc[::-1]
            global_fig = px.bar(
                global_top,
                x='mean_abs_shap',
                y='feature',
                orientation='h',
                title='Top 10 global features (mean |SHAP|)',
                labels={'mean_abs_shap': 'Mean |SHAP|', 'feature': 'Feature'},
            )
            global_fig.update_layout(height=380)
            sc1, sc2 = st.columns(2)
            with sc1:
                st.plotly_chart(local_fig, width='stretch')
                st.caption(f"Base value: {shap_info['base_value']:.4f} · Output space: {shap_info['output_space']}.")
            with sc2:
                st.plotly_chart(global_fig, width='stretch')

        cal_info = result.get('calibration')
        if cal_info is not None:
            st.subheader('Probability Calibration')
            cb1, cb2 = st.columns(2)
            cb1.metric('Raw Test Brier Score', f"{cal_info['raw_test_brier']:.4f}")
            cb2.metric(
                'Calibrated (sigmoid) Test Brier Score',
                f"{cal_info['cal_test_brier']:.4f}",
                f"{cal_info['cal_test_brier'] - cal_info['raw_test_brier']:+.4f}",
                delta_color='inverse',
            )
            rel = cal_info['reliability']
            if not rel.empty:
                rel_fig = go.Figure()
                rel_fig.add_trace(
                    go.Scatter(
                        x=[0.0, 1.0],
                        y=[0.0, 1.0],
                        mode='lines',
                        name='y = x',
                        line=dict(dash='dash', color='gray'),
                    )
                )
                rel_fig.add_trace(
                    go.Scatter(
                        x=rel['mean_pred'],
                        y=rel['actual_up_rate'],
                        mode='lines+markers',
                        name=cal_info['method'],
                        text=[f"n={cnt}" for cnt in rel['count']],
                    )
                )
                rel_fig.update_layout(
                    title='Reliability Diagram (held-out test set, 5 bins)',
                    xaxis_title='Mean predicted P(UP)',
                    yaxis_title='Actual UP rate',
                    xaxis=dict(range=[0.0, 1.0]),
                    yaxis=dict(range=[0.0, 1.0]),
                    height=380,
                )
                st.plotly_chart(rel_fig, width='stretch')
    with tabs[3]:
        tested=result['results']
        st.plotly_chart(px.line(tested.tail(125),y=['target_close','predicted_close'],title='Actual vs predicted next-session close (held-out test, last 125 observations)',labels={'value':'Price','variable':'Series'}),width='stretch')
        st.plotly_chart(px.scatter(tested,x='target_close',y='predicted_close',title='Predicted vs actual prices: held-out test'),width='stretch')
        st.subheader('Test predictions (downloadable)')
        st.dataframe(tested.tail(20).round(4),width='stretch')
        st.download_button('Download held-out predictions CSV',data=tested.to_csv().encode('utf-8'),file_name='heldout_predictions.csv',mime='text/csv')
    with tabs[4]:
        st.subheader('Long / cash strategy simulation (held-out test window)')
        c1, c2, c3 = st.columns(3)
        cost_bps = c1.slider('Fee + slippage per side (bps)', min_value=0, max_value=50, value=10, step=1)
        threshold = c2.slider('Confidence threshold P(UP)', min_value=0.45, max_value=0.70, value=0.50, step=0.05)
        default_capital = 100000 if str(ticker).upper().endswith('.NS') else 10000
        initial_capital = c3.number_input('Starting capital', min_value=100, value=default_capital, step=1000)

        bt = run_backtest(result['results'], cost_bps=float(cost_bps), threshold=float(threshold), initial_capital=float(initial_capital))
        curve = bt['curve']
        bm = bt['metrics']

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric('Strategy Return', f"{bm['total_return']:.1%}", f"{bm['total_return'] - bm['bh_return']:+.1%} vs Buy & Hold")
        k2.metric('Sharpe', f"{bm['sharpe']:.2f}")
        k3.metric('Sortino', f"{bm['sortino']:.2f}")
        k4.metric('Max Drawdown', f"{bm['max_drawdown']:.1%}")
        k5.metric('Trades / Time in Market', f"{bm['n_trades']} / {bm['time_in_market']:.0%}")
        k6.metric('Active Win Rate', f"{bm['active_win_rate']:.1%}")

        diff = bm['total_return'] - bm['bh_return']
        if bm['n_trades'] == 0:
            if diff >= 0:
                interp = f"At threshold {threshold:.2f}, the strategy stayed in cash with 0 trades and beat Buy & Hold ({bm['bh_return']:.1%}) by {diff:+.1%}."
            else:
                interp = f"At threshold {threshold:.2f}, the strategy stayed in cash with 0 trades and trailed Buy & Hold ({bm['bh_return']:.1%}) by {diff:.1%}."
        elif diff >= 0:
            interp = f"With {cost_bps} bps per-side costs across {bm['n_trades']} trades, the strategy beat Buy & Hold ({bm['bh_return']:.1%}) by {diff:+.1%}, though one test slice can overstate future edge."
        else:
            interp = f"After {cost_bps} bps per-side costs and missed sessions across {bm['n_trades']} trades, the strategy trailed Buy & Hold ({bm['bh_return']:.1%}) by {diff:.1%}."
        st.caption(interp)

        eq_fig = go.Figure()
        eq_fig.add_trace(go.Scatter(x=curve.index, y=curve['strategy_equity'], name='Strategy', mode='lines'))
        eq_fig.add_trace(go.Scatter(x=curve.index, y=curve['buy_hold_equity'], name='Buy & Hold', mode='lines', line=dict(dash='dash')))
        eq_fig.update_layout(title='Equity curve: Strategy vs. Buy & Hold', xaxis_title='Date', yaxis_title='Portfolio value', height=420)
        st.plotly_chart(eq_fig, width='stretch')

        dd_fig = go.Figure()
        dd_fig.add_trace(go.Scatter(x=curve.index, y=curve['strategy_dd'] * 100.0, name='Strategy', mode='lines', fill='tozeroy'))
        dd_fig.add_trace(go.Scatter(x=curve.index, y=curve['bh_dd'] * 100.0, name='Buy & Hold', mode='lines', line=dict(dash='dash')))
        dd_fig.update_layout(title='Underwater drawdown (%)', xaxis_title='Date', yaxis_title='Drawdown (%)', height=360)
        st.plotly_chart(dd_fig, width='stretch')
        st.caption('Academic simulation on the untouched held-out test window assuming close-to-close execution; not investment advice.')
    with tabs[5]:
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
    with tabs[6]:
        render_comparator(ticker, start, 'quant')
    with tabs[7]:
        st.subheader('Live Forecast Track Record (Postgres)')
        db_url = get_database_url()
        db_ok, db_msg = check_db_status(db_url)
        if not db_ok:
            st.info(
                'Postgres forecast logging is offline (optional). To enable persistent tracking:\n\n'
                '1. Start Postgres: `docker compose up -d db`\n'
                '2. Set `$env:DATABASE_URL="postgresql://stockuser:stockpass@localhost:5433/stockdb"`\n\n'
                f'Status: `{db_msg}`'
            )
        else:
            log_ticker = (ticker or 'CSV').strip().upper()
            lc1, lc2 = st.columns(2)
            if lc1.button("Log Today's Forecast", key='db_log_forecast_btn'):
                try:
                    with psycopg.connect(db_url, connect_timeout=3) as conn:
                        init_schema(conn)
                        logged = log_forecast(conn, log_ticker, f['last_date'], result)
                    if logged['status'] == 'inserted':
                        st.success(f"Logged {logged['ticker']} forecast for {logged['as_of_date']} ({logged['model_name']}).")
                    else:
                        st.info(f"Forecast already logged for {logged['ticker']} on {logged['as_of_date']} ({logged['model_name']}).")
                except Exception as exc:
                    st.warning(f'Could not log forecast: {exc}')

            if lc2.button('Score Pending Forecasts', key='db_score_pending_btn'):
                try:
                    with psycopg.connect(db_url, connect_timeout=3) as conn:
                        init_schema(conn)
                        scored = resolve_pending_forecasts(conn, log_ticker, df)
                    st.success(
                        f"Checked {scored['checked']} pending rows: "
                        f"{scored['resolved']} resolved, {scored['still_pending']} still pending."
                    )
                except Exception as exc:
                    st.warning(f'Could not score pending forecasts: {exc}')

            try:
                with psycopg.connect(db_url, connect_timeout=3) as conn:
                    history_rows = fetch_forecast_history(conn, ticker=log_ticker, limit=100)
                tr = compute_track_record(history_rows)
                tk1, tk2, tk3, tk4, tk5 = st.columns(5)
                tk1.metric('Total Logged', tr['total_logged'])
                tk2.metric('Resolved', tr['resolved_count'])
                tk3.metric('Pending', tr['pending_count'])
                tk4.metric('Live Accuracy', f"{tr['live_accuracy']:.1%}" if tr['live_accuracy'] is not None else '—')
                tk5.metric('Mean Brier', f"{tr['mean_brier']:.4f}" if tr['mean_brier'] is not None else '—')
                if history_rows:
                    st.dataframe(pd.DataFrame(history_rows), width='stretch', hide_index=True)
                else:
                    st.caption("No forecasts logged yet for this ticker. Click **Log Today's Forecast** to record the current call.")
            except Exception as exc:
                st.caption(f"Database connected, waiting for first logged forecast ({type(exc).__name__}).")
    with tabs[8]:
        render_filing_rag(ticker, gemini_key or None, 'quant')
