import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
import datetime
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="StockSense AI",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
#  GLOBAL CSS  — dark terminal-inspired theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

/* ── Root & body ── */
html, body, [data-testid="stAppViewContainer"] {
    background: #080c14 !important;
    color: #e2e8f0;
    font-family: 'DM Sans', sans-serif;
}
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stMain"] > div { padding-top: 1rem; }
.block-container { padding: 1.5rem 2rem 3rem; max-width: 1200px; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #0d1320 !important;
    border-right: 1px solid #1e2d45;
}

/* ── Input ── */
div[data-baseweb="input"] > div {
    background: #0d1320 !important;
    border: 1px solid #1e3a5f !important;
    border-radius: 10px !important;
}
div[data-baseweb="input"] input {
    color: #7dd3fc !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 1rem !important;
    letter-spacing: 0.05em;
}
div[data-baseweb="input"] input::placeholder { color: #334e68 !important; }

/* ── Buttons ── */
[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #0ea5e9, #6366f1) !important;
    border: none !important;
    border-radius: 10px !important;
    color: #fff !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    padding: 0.65rem 2rem !important;
    letter-spacing: 0.04em;
    transition: opacity .2s;
}
[data-testid="stButton"] > button:hover { opacity: 0.85; }

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: #0d1320;
    border: 1px solid #1e3a5f;
    border-radius: 14px;
    padding: 1rem 1.2rem !important;
}
[data-testid="stMetricLabel"] { color: #64748b !important; font-size: 0.78rem !important; letter-spacing: 0.06em; text-transform: uppercase; }
[data-testid="stMetricValue"] { color: #e2e8f0 !important; font-family: 'Space Mono', monospace !important; font-size: 1.4rem !important; }
[data-testid="stMetricDelta"] svg { display: none; }

/* ── Tabs ── */
[data-testid="stTabs"] [role="tab"] {
    font-family: 'DM Sans', sans-serif;
    font-weight: 500;
    color: #64748b;
    border-bottom: 2px solid transparent;
    padding-bottom: 0.5rem;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: #7dd3fc !important;
    border-bottom: 2px solid #0ea5e9 !important;
}
[data-testid="stTabs"] [role="tablist"] { border-bottom: 1px solid #1e2d45; }

/* ── Expander ── */
[data-testid="stExpander"] {
    background: #0d1320;
    border: 1px solid #1e3a5f !important;
    border-radius: 12px !important;
}
[data-testid="stExpander"] summary { color: #94a3b8 !important; }

/* ── Divider ── */
hr { border-color: #1e2d45 !important; }

/* ── Alerts ── */
[data-testid="stAlert"] { border-radius: 12px !important; }

/* ── Spinner ── */
[data-testid="stSpinner"] { color: #0ea5e9 !important; }

/* ── Custom card ── */
.stat-chip {
    display: inline-block;
    background: #0d1320;
    border: 1px solid #1e3a5f;
    border-radius: 8px;
    padding: 0.35rem 0.85rem;
    font-size: 0.82rem;
    color: #94a3b8;
    margin: 0.2rem;
}
.stat-chip b { color: #7dd3fc; font-family: 'Space Mono', monospace; }

.section-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #334e68;
    margin-bottom: 0.5rem;
}

.result-card {
    border-radius: 16px;
    padding: 1.8rem;
    text-align: center;
    margin: 0.5rem 0;
}
.result-up   { background: linear-gradient(135deg, #052e16, #14532d); border: 1px solid #16a34a; }
.result-down { background: linear-gradient(135deg, #2d0a0a, #450a0a); border: 1px solid #dc2626; }

.result-card .dir  { font-size: 2.5rem; font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0.3rem; }
.result-card .sub  { font-size: 0.9rem; color: #94a3b8; }
.result-card .mono { font-family: 'Space Mono', monospace; font-size: 1rem; margin-top: 0.5rem; }

.hero-title {
    font-family: 'Space Mono', monospace;
    font-size: 1.9rem;
    font-weight: 700;
    color: #e2e8f0;
    letter-spacing: -0.02em;
}
.hero-sub {
    color: #64748b;
    font-size: 0.95rem;
    margin-top: 0.2rem;
}
.ticker-badge {
    display: inline-block;
    background: #0c1a2e;
    border: 1px solid #1e3a5f;
    border-radius: 8px;
    padding: 0.25rem 0.75rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    color: #38bdf8;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
def fmt_inr(val):
    """Format a number in Indian number system (lakhs/crores)."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    if val >= 1e12:
        return f"₹{val/1e12:.2f}T"
    if val >= 1e7:
        return f"₹{val/1e7:.2f}Cr"
    if val >= 1e5:
        return f"₹{val/1e5:.2f}L"
    return f"₹{val:,.2f}"

def safe(d, key, default="N/A"):
    v = d.get(key, default)
    return default if v in (None, "", "Infinity", float("inf"), float("-inf")) else v

def pct_change_color(pct):
    if pct is None: return "#64748b"
    return "#22c55e" if pct >= 0 else "#ef4444"

@st.cache_data(show_spinner=False)
def load_data(ticker, period="5y"):
    df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    return df

@st.cache_data(show_spinner=False)
def load_info(ticker):
    try:
        t = yf.Ticker(ticker)
        return t.info
    except Exception:
        return {}


# ─────────────────────────────────────────────
#  TECHNICAL INDICATORS
# ─────────────────────────────────────────────
def add_indicators(df):
    close = df["Close"].squeeze()

    # SMA
    df["SMA_20"]  = close.rolling(20).mean()
    df["SMA_50"]  = close.rolling(50).mean()
    df["SMA_200"] = close.rolling(200).mean()

    # EMA
    df["EMA_20"] = close.ewm(span=20, adjust=False).mean()

    # Bollinger Bands
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    df["BB_Upper"] = sma20 + 2 * std20
    df["BB_Lower"] = sma20 - 2 * std20

    # RSI
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - 100 / (1 + rs)

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"]        = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"]   = df["MACD"] - df["MACD_Signal"]

    # Volume SMA
    df["Vol_SMA_20"] = df["Volume"].rolling(20).mean()

    return df


# ─────────────────────────────────────────────
#  PLOTLY THEME
# ─────────────────────────────────────────────
PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans", color="#94a3b8", size=12),
    xaxis=dict(gridcolor="#0d1d30", showgrid=True, zeroline=False,
               showspikes=True, spikecolor="#1e3a5f", spikethickness=1),
    yaxis=dict(gridcolor="#0d1d30", showgrid=True, zeroline=False),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#1e3a5f", borderwidth=1),
    margin=dict(l=10, r=10, t=40, b=10),
    hovermode="x unified",
    hoverlabel=dict(bgcolor="#0d1320", bordercolor="#1e3a5f",
                    font=dict(family="DM Sans", color="#e2e8f0")),
)


# ─────────────────────────────────────────────
#  LSTM PREDICTION
# ─────────────────────────────────────────────
def run_lstm(df, epochs=10, lookback=60):
    close = df["Close"].values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(close)

    X, y = [], []
    for i in range(lookback, len(scaled)):
        X.append(scaled[i - lookback:i, 0])
        y.append(scaled[i, 0])

    X, y = np.array(X), np.array(y)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    # Split 80 / 20
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = Sequential([
        Input(shape=(lookback, 1)),
        LSTM(128, return_sequences=True),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    model.fit(X_train, y_train, batch_size=32, epochs=epochs,
              validation_split=0.1, verbose=0)

    # In-sample predictions for the test window (for the chart overlay)
    test_preds_scaled = model.predict(X_test, verbose=0)
    test_preds = scaler.inverse_transform(test_preds_scaled).flatten()

    # Predict next day
    last_seq = scaled[-lookback:].reshape(1, lookback, 1)
    next_scaled = model.predict(last_seq, verbose=0)
    next_price = float(scaler.inverse_transform(next_scaled)[0][0])

    # Actual close for the test window
    actual_close = close[split + lookback:].flatten()

    # Index alignment
    pred_dates = df.index[split + lookback:]

    return {
        "next_price":   next_price,
        "last_price":   float(close[-1][0]),
        "pred_dates":   pred_dates,
        "actual_close": actual_close,
        "test_preds":   test_preds,
    }


# ─────────────────────────────────────────────
#  MAIN APP
# ─────────────────────────────────────────────
st.markdown('<p class="hero-title">StockSense <span style="color:#0ea5e9;">AI</span></p>', unsafe_allow_html=True)
st.markdown('<p class="hero-sub">LSTM-powered stock analysis for Indian markets (NSE / BSE)</p>', unsafe_allow_html=True)
st.markdown("<hr>", unsafe_allow_html=True)

# ── Input row ──
col_inp, col_btn, col_period = st.columns([3, 1.2, 1.5])
with col_inp:
    ticker_symbol = st.text_input(
        "Stock Symbol",
        value="RELIANCE.NS",
        placeholder="e.g. RELIANCE.NS  TATAMOTORS.NS  HDFCBANK.NS",
        label_visibility="collapsed",
    )
with col_period:
    period_choice = st.selectbox(
        "Period", ["1y", "2y", "5y", "10y"],
        index=2,
        label_visibility="collapsed",
    )
with col_btn:
    search_btn = st.button("Analyze Stock", use_container_width=True)

st.markdown('<p style="color:#334e68;font-size:0.8rem;margin-top:0.3rem;">Add <b>.NS</b> for NSE (e.g. TCS.NS) or <b>.BO</b> for BSE. '
            'ETFs: NIFTYBEES.NS · JUNIORBEES.NS</p>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  LOAD & DISPLAY
# ─────────────────────────────────────────────
if ticker_symbol and (search_btn or "df" in st.session_state):

    with st.spinner("Fetching market data…"):
        df_raw   = load_data(ticker_symbol, period_choice)
        info     = load_info(ticker_symbol)

    if df_raw.empty:
        st.error("❌  No data found. Check the symbol and make sure you added `.NS` or `.BO`.")
        st.stop()

    # Store in session so it persists across predict click
    st.session_state["df"]     = df_raw
    st.session_state["ticker"] = ticker_symbol
    st.session_state["info"]   = info

    df = add_indicators(df_raw.copy())

    close_series = df["Close"].squeeze()
    today  = float(close_series.iloc[-1])
    prev   = float(close_series.iloc[-2])
    chg    = today - prev
    chg_pct = chg / prev * 100

    # ── Company header ──
    name = safe(info, "longName", ticker_symbol)
    sector   = safe(info, "sector")
    industry = safe(info, "industry")
    exchange = safe(info, "exchange", "NSE/BSE")

    hcol1, hcol2 = st.columns([2, 1])
    with hcol1:
        st.markdown(f"### {name}")
        st.markdown(
            f'<span class="ticker-badge">{ticker_symbol}</span> '
            f'<span class="stat-chip">{sector}</span> '
            f'<span class="stat-chip">{industry}</span>',
            unsafe_allow_html=True,
        )
    with hcol2:
        color = pct_change_color(chg_pct)
        arrow = "▲" if chg >= 0 else "▼"
        st.markdown(
            f'<div style="text-align:right">'
            f'<div style="font-family:Space Mono,monospace;font-size:2rem;font-weight:700;color:{color}">₹{today:,.2f}</div>'
            f'<div style="font-size:0.9rem;color:{color}">{arrow} ₹{abs(chg):.2f} ({abs(chg_pct):.2f}%)</div>'
            f'<div style="font-size:0.75rem;color:#334e68;margin-top:0.2rem">{exchange}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Key metrics ──
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    week52h = safe(info, "fiftyTwoWeekHigh")
    week52l = safe(info, "fiftyTwoWeekLow")
    mktcap  = info.get("marketCap")
    pe      = safe(info, "trailingPE")
    div_yield = info.get("dividendYield")
    beta    = safe(info, "beta")

    m1.metric("52W High",   f"₹{week52h}" if week52h != "N/A" else "N/A")
    m2.metric("52W Low",    f"₹{week52l}" if week52l != "N/A" else "N/A")
    m3.metric("Market Cap", fmt_inr(mktcap) if mktcap else "N/A")
    m4.metric("P/E Ratio",  f"{pe:.2f}" if pe != "N/A" else "N/A")
    m5.metric("Div Yield",  f"{div_yield*100:.2f}%" if div_yield else "N/A")
    m6.metric("Beta",       f"{beta:.2f}" if beta != "N/A" else "N/A")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── TABS ──
    tab_price, tab_indicators, tab_volume, tab_info = st.tabs([
        "Price & Candlestick",
        "Technical Indicators",
        "Volume Analysis",
        "Company Info",
    ])

    # ─── TAB 1 — Price chart ───
    with tab_price:
        chart_type = st.radio(
            "Chart type", ["Candlestick", "Line"], horizontal=True, label_visibility="collapsed"
        )
        show_sma   = st.checkbox("SMA 20 / 50 / 200", value=True)
        show_bb    = st.checkbox("Bollinger Bands", value=False)

        fig = make_subplots(rows=1, cols=1)

        if chart_type == "Candlestick":
            fig.add_trace(go.Candlestick(
                x=df.index,
                open=df["Open"].squeeze(), high=df["High"].squeeze(),
                low=df["Low"].squeeze(),   close=close_series,
                name="OHLC",
                increasing_line_color="#22c55e", decreasing_line_color="#ef4444",
                increasing_fillcolor="#052e16",  decreasing_fillcolor="#2d0a0a",
            ))
        else:
            fig.add_trace(go.Scatter(
                x=df.index, y=close_series,
                name="Close", line=dict(color="#0ea5e9", width=2),
                fill="tozeroy", fillcolor="rgba(14,165,233,0.06)",
            ))

        if show_sma:
            for col, clr in [("SMA_20","#f59e0b"),("SMA_50","#a78bfa"),("SMA_200","#f472b6")]:
                fig.add_trace(go.Scatter(x=df.index, y=df[col], name=col,
                                         line=dict(color=clr, width=1.2, dash="dot")))
        if show_bb:
            fig.add_trace(go.Scatter(x=df.index, y=df["BB_Upper"], name="BB Upper",
                                      line=dict(color="#94a3b8", width=1, dash="dash")))
            fig.add_trace(go.Scatter(x=df.index, y=df["BB_Lower"], name="BB Lower",
                                      fill="tonexty", fillcolor="rgba(148,163,184,0.05)",
                                      line=dict(color="#94a3b8", width=1, dash="dash")))

        fig.update_layout(**PLOT_LAYOUT, title=f"{ticker_symbol} — {period_choice}", height=500)
        fig.update_xaxes(rangeslider_visible=False)
        st.plotly_chart(fig, use_container_width=True)

    # ─── TAB 2 — Indicators ───
    with tab_indicators:
        fig2 = make_subplots(
            rows=2, cols=1,
            subplot_titles=["RSI (14)", "MACD"],
            vertical_spacing=0.12, row_heights=[0.45, 0.55],
        )
        # RSI
        fig2.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI",
                                   line=dict(color="#a78bfa", width=2)), row=1, col=1)
        fig2.add_hline(y=70, line_dash="dash", line_color="#ef4444", opacity=0.5, row=1, col=1)
        fig2.add_hline(y=30, line_dash="dash", line_color="#22c55e", opacity=0.5, row=1, col=1)
        fig2.add_hrect(y0=70, y1=100, fillcolor="rgba(239,68,68,0.05)", line_width=0, row=1, col=1)
        fig2.add_hrect(y0=0,  y1=30,  fillcolor="rgba(34,197,94,0.05)",  line_width=0, row=1, col=1)

        # MACD
        fig2.add_trace(go.Scatter(x=df.index, y=df["MACD"],        name="MACD",
                                   line=dict(color="#0ea5e9", width=1.5)), row=2, col=1)
        fig2.add_trace(go.Scatter(x=df.index, y=df["MACD_Signal"], name="Signal",
                                   line=dict(color="#f59e0b", width=1.5)), row=2, col=1)
        colors_hist = ["#22c55e" if v >= 0 else "#ef4444" for v in df["MACD_Hist"].fillna(0)]
        fig2.add_trace(go.Bar(x=df.index, y=df["MACD_Hist"], name="Histogram",
                               marker_color=colors_hist, opacity=0.7), row=2, col=1)

        fig2.update_layout(**PLOT_LAYOUT, height=520)
        fig2.update_yaxes(range=[0, 100], row=1, col=1)
        st.plotly_chart(fig2, use_container_width=True)

        # RSI interpretation
        rsi_now = float(df["RSI"].dropna().iloc[-1])
        if rsi_now > 70:
            st.warning(f"⚠️  RSI = **{rsi_now:.1f}** — Overbought zone. The stock may be due for a correction.")
        elif rsi_now < 30:
            st.success(f"✅  RSI = **{rsi_now:.1f}** — Oversold zone. A potential reversal or buying opportunity.")
        else:
            st.info(f"ℹ️  RSI = **{rsi_now:.1f}** — Neutral zone.")

    # ─── TAB 3 — Volume ───
    with tab_volume:
        fig3 = make_subplots(rows=2, cols=1, vertical_spacing=0.1,
                              subplot_titles=["Closing Price", "Volume vs 20-Day Avg"],
                              row_heights=[0.5, 0.5])

        fig3.add_trace(go.Scatter(x=df.index, y=close_series, name="Close",
                                   line=dict(color="#0ea5e9", width=1.5)), row=1, col=1)

        vol_colors = ["#22c55e" if df["Volume"].squeeze().iloc[i] >= df["Vol_SMA_20"].iloc[i]
                      else "#ef4444"
                      for i in range(len(df))]
        fig3.add_trace(go.Bar(x=df.index, y=df["Volume"].squeeze(),
                               name="Volume", marker_color=vol_colors, opacity=0.8), row=2, col=1)
        fig3.add_trace(go.Scatter(x=df.index, y=df["Vol_SMA_20"], name="Vol SMA 20",
                                   line=dict(color="#f59e0b", width=1.5, dash="dot")), row=2, col=1)

        fig3.update_layout(**PLOT_LAYOUT, height=520)
        st.plotly_chart(fig3, use_container_width=True)

    # ─── TAB 4 — Company info ───
    with tab_info:
        desc = safe(info, "longBusinessSummary", "No description available.")
        with st.expander("About the Company", expanded=True):
            st.markdown(f'<p style="color:#94a3b8;line-height:1.8;font-size:0.9rem">{desc}</p>',
                        unsafe_allow_html=True)

        ic1, ic2 = st.columns(2)
        with ic1:
            st.markdown('<p class="section-label">Fundamentals</p>', unsafe_allow_html=True)
            fund_rows = [
                ("Revenue (TTM)",        fmt_inr(info.get("totalRevenue"))),
                ("Net Income",           fmt_inr(info.get("netIncomeToCommon"))),
                ("Gross Margin",         f"{info.get('grossMargins',0)*100:.1f}%" if info.get('grossMargins') else "N/A"),
                ("Operating Margin",     f"{info.get('operatingMargins',0)*100:.1f}%" if info.get('operatingMargins') else "N/A"),
                ("Return on Equity",     f"{info.get('returnOnEquity',0)*100:.1f}%" if info.get('returnOnEquity') else "N/A"),
                ("Debt/Equity",          f"{safe(info,'debtToEquity')}"),
                ("Current Ratio",        f"{safe(info,'currentRatio')}"),
                ("Book Value/Share",     f"₹{safe(info,'bookValue')}"),
            ]
            for label, val in fund_rows:
                st.markdown(
                    f'<span class="stat-chip">{label}: <b>{val}</b></span>',
                    unsafe_allow_html=True,
                )

        with ic2:
            st.markdown('<p class="section-label">Key Stats</p>', unsafe_allow_html=True)
            key_rows = [
                ("Employees",     f"{info.get('fullTimeEmployees','N/A'):,}" if info.get('fullTimeEmployees') else "N/A"),
                ("Country",       safe(info, "country")),
                ("Website",       safe(info, "website")),
                ("P/B Ratio",     f"{safe(info,'priceToBook')}"),
                ("EV/EBITDA",     f"{safe(info,'enterpriseToEbitda')}"),
                ("Float Shares",  fmt_inr(info.get("floatShares"))),
                ("Avg Volume",    f"{info.get('averageVolume',0):,}" if info.get('averageVolume') else "N/A"),
                ("Short Ratio",   f"{safe(info,'shortRatio')}"),
            ]
            for label, val in key_rows:
                st.markdown(
                    f'<span class="stat-chip">{label}: <b>{val}</b></span>',
                    unsafe_allow_html=True,
                )

    # ─────────────────────────────────────────────
    #  PREDICT SECTION
    # ─────────────────────────────────────────────
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("### 🤖  LSTM Price Prediction")
    st.markdown(
        '<p style="color:#64748b;font-size:0.88rem;margin-bottom:1rem">'
        'The model is trained on historical closing prices using a two-layer LSTM network. '
        'It looks back 60 trading days to predict the next session\'s close price. '
        '<b style="color:#f59e0b">Training takes 30–90 seconds.</b></p>',
        unsafe_allow_html=True,
    )

    pcol1, pcol2 = st.columns([1, 3])
    with pcol1:
        epochs = st.slider("Training epochs", 5, 30, 10, 1,
                           help="More epochs = better accuracy but slower")
    with pcol2:
        st.markdown(
            '<div style="margin-top:2rem;color:#334e68;font-size:0.82rem;">'
            '5–10 epochs → fast demo&emsp;|&emsp;15–20 → better accuracy&emsp;|&emsp;25–30 → best (slow)'
            '</div>', unsafe_allow_html=True,
        )

    if st.button("Run LSTM Prediction", use_container_width=False):
        with st.spinner("Training neural network… please wait ⏳"):
            try:
                result = run_lstm(df, epochs=epochs, lookback=60)
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                st.stop()

        next_p  = result["next_price"]
        last_p  = result["last_price"]
        diff    = next_p - last_p
        diff_pct = diff / last_p * 100
        is_up   = diff >= 0

        # ── Result banner ──
        direction_word = "BULLISH — Price Likely UP" if is_up else "BEARISH — Price Likely DOWN"
        card_cls       = "result-up" if is_up else "result-down"
        dir_color      = "#22c55e" if is_up else "#ef4444"

        rc1, rc2, rc3 = st.columns(3)
        with rc1:
            st.metric("Last Close Price", f"₹{last_p:,.2f}")
        with rc2:
            st.metric("Predicted Next Close", f"₹{next_p:,.2f}",
                      delta=f"{'+'if diff>=0 else ''}{diff:.2f} ({diff_pct:+.2f}%)")
        with rc3:
            st.metric("Model Epochs", str(epochs))

        st.markdown(
            f'<div class="result-card {card_cls}">'
            f'  <div class="dir" style="color:{dir_color}">{direction_word}</div>'
            f'  <div class="sub">Based on the last 60 trading days via LSTM</div>'
            f'  <div class="mono" style="color:#94a3b8">'
            f'    ₹{last_p:,.2f} &nbsp;→&nbsp; <span style="color:{dir_color}">₹{next_p:,.2f}</span>'
            f'    &nbsp;({diff_pct:+.2f}%)'
            f'  </div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # ── Prediction vs actual overlay chart ──
        st.markdown("#### Model Accuracy — Predicted vs Actual (Test Set)")
        fig_pred = go.Figure()
        fig_pred.add_trace(go.Scatter(
            x=result["pred_dates"], y=result["actual_close"],
            name="Actual Close", line=dict(color="#0ea5e9", width=2),
        ))
        fig_pred.add_trace(go.Scatter(
            x=result["pred_dates"], y=result["test_preds"],
            name="LSTM Predicted", line=dict(color="#f59e0b", width=2, dash="dot"),
        ))
        fig_pred.update_layout(
            **PLOT_LAYOUT,
            title="Test-set Predictions vs Actual Prices",
            height=380,
        )
        st.plotly_chart(fig_pred, use_container_width=True)

        st.warning(
            "⚠️  **Disclaimer:** This is a student mini-project for learning ML concepts. "
            "Stock markets are driven by news, geopolitics, and sentiment — no model can predict them reliably. "
            "**Do not use this for actual trading decisions.**"
        )

# ── Footer ──
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown(
    '<p style="text-align:center;color:#1e3a5f;font-size:0.75rem;">'
    'StockSense AI · Built with Streamlit, TensorFlow & yfinance · For educational use only'
    '</p>',
    unsafe_allow_html=True,
)


