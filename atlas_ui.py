import hmac
import pandas as pd
import streamlit as st

from atlas_core import (
    DEFAULT_COACH_LOG,
    DEFAULT_STRATEGIES,
    call_gemini,
    fetch_whale_trades,
    get_secret,
    load_persistent_state,
    save_persistent_state,
)
from atlas_backtest import (
    compute_indicators,
    fetch_kraken_ohlc,
    fetch_yahoo_ohlc,
    parse_uploaded_ohlcv,
    run_backtest_slice,
)


def _render_backtester() -> None:
    st.title("Historical Strategy Backtester")
    st.caption("70% In-Sample / 30% Out-of-Sample • Next-bar open entry • Conservative SL-first tie rule")
    source = st.radio("Data Source", ["Yahoo Finance (BTC, Gold, US Oil)", "Kraken Public OHLC", "CSV Upload (MT5 / Custom)"], horizontal=True)
    uploaded_csv, ticker, pair, tf_label = None, "GC=F", "XBTUSD", "1H"
    yf_assets = {"XAUUSD Proxy (Gold Futures GC=F)": "GC=F", "US Oil Proxy (WTI Crude CL=F)": "CL=F", "BTC (BTC-USD)": "BTC-USD"}
    if source == "Yahoo Finance (BTC, Gold, US Oil)":
        c1, c2 = st.columns(2)
        asset_label = c1.selectbox("Market", list(yf_assets.keys()))
        ticker = yf_assets[asset_label]
        tf_label = c2.selectbox("Timeframe", ["15m", "1H", "4H", "1D"], index=1)
    elif source == "Kraken Public OHLC":
        c1, c2 = st.columns(2)
        pair = c1.selectbox("Pair", ["XBTUSD", "ETHUSD", "SOLUSD", "PAXGUSD"])
        tf_label = c2.selectbox("Timeframe", ["15m", "1H", "4H", "1D"], index=1)
    else:
        uploaded_csv = st.file_uploader("Upload OHLCV CSV (MT5 Export Bars or standard CSV)", type=["csv", "txt"])
    p1, p2, p3, p4 = st.columns(4)
    template = p1.selectbox("Rule Template", ["VWAP + Volume Spike", "Candle Sweep + Reversal", "EMA 20/50 Trend Pullback"])
    rr_ratio = p2.number_input("Reward : Risk", min_value=0.5, max_value=6.0, value=2.0, step=0.25)
    atr_mult = p3.number_input("Stop (ATR Mult)", min_value=0.5, max_value=4.0, value=1.5, step=0.25)
    risk_pct = p4.number_input("Risk / Trade (%)", min_value=0.25, max_value=2.0, value=1.0, step=0.25)
    fee_bps = st.number_input("Fee + Slippage per Side (bps)", min_value=0.0, max_value=50.0, value=5.0, step=1.0)
    if st.button("Run Backtest"):
        try:
            with st.spinner("Loading bars and running simulation..."):
                if source == "Yahoo Finance (BTC, Gold, US Oil)":
                    raw_df = fetch_yahoo_ohlc(ticker=ticker, interval=tf_label.lower())
                    label = f"{ticker} ({tf_label})"
                elif source == "Kraken Public OHLC":
                    tf_map = {"15m": 15, "1H": 60, "4H": 240, "1D": 1440}
                    raw_df = fetch_kraken_ohlc(pair=pair, interval=tf_map[tf_label])
                    label = f"{pair} ({tf_label})"
                else:
                    if uploaded_csv is None:
                        st.warning("Please upload a CSV file first.")
                        st.stop()
                    raw_df = parse_uploaded_ohlcv(uploaded_csv)
                    label = uploaded_csv.name
                ind_df = compute_indicators(raw_df)
                split = int(len(ind_df) * 0.7)
                is_df, oos_df = ind_df.iloc[:split].reset_index(drop=True), ind_df.iloc[split:].reset_index(drop=True)
                is_sum, _, _ = run_backtest_slice(is_df, template, float(rr_ratio), float(atr_mult), float(risk_pct), float(fee_bps))
                oos_sum, oos_trades, oos_eq = run_backtest_slice(oos_df, template, float(rr_ratio), float(atr_mult), float(risk_pct), float(fee_bps))
                st.session_state.last_bt = {"label": label, "template": template, "is": is_sum, "oos": oos_sum, "trades": oos_trades, "eq": oos_eq, "bars": len(ind_df)}
                st.session_state.last_bt_review = ""
        except Exception as exc:
            st.error(f"Backtest error: {exc}")
    if "last_bt" in st.session_state:
        bt = st.session_state.last_bt
        st.success(f"Tested {bt['bars']} bars on {bt['label']} using {bt['template']}.")
        st.dataframe(pd.DataFrame([{"Split": "In-Sample (70%)", **bt["is"]}, {"Split": "Out-of-Sample (30%)", **bt["oos"]}]), use_container_width=True)
        if not bt["eq"].empty:
            st.subheader("Out-of-Sample Equity Curve ($10,000 Demo Start)")
            st.line_chart(bt["eq"].set_index("time")[["Equity"]])
        if st.button("Analyze Out-of-Sample Results with Gemini"):
            try:
                with st.spinner("Atlas is diagnosing your backtest..."):
                    sample_losses = bt["trades"][bt["trades"]["Net PnL ($)"] <= 0].head(8).to_dict(orient="records") if not bt["trades"].empty else []
                    prompt = f"Market: {bt['label']} | Rule: {bt['template']}\nIn-Sample: {bt['is']}\nOut-of-Sample: {bt['oos']}\nSample Losing Trades: {sample_losses}\n\nGive 3 short bullets: 1. Overfitting check (IS vs OOS gap) 2. Loss pattern 3. ONE parameter or session tweak to test next."
                    sys_msg = "You are Atlas, a disciplined quantitative trading analyst. Be concise, honest about drawdowns, and never promise profits."
                    st.session_state.last_bt_review = call_gemini(prompt, sys_msg)
            except Exception as exc:
                st.error(f"Gemini analysis error: {exc}")
        if st.session_state.get("last_bt_review"):
            st.info(st.session_state.last_bt_review)
        st.subheader("Out-of-Sample Trade Log")
        st.dataframe(bt["trades"], use_container_width=True) if not bt["trades"].empty else st.info("No signals triggered in out-of-sample window.")
