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

def _render_overview() -> None:
    st.title("Atlas Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Demo Balance", "$10,000.00", "0.0%")
    c2.metric("Daily Risk Limit", "2.0% Max", "0.0% Used")
    c3.metric("Queued Strategies", str(len(st.session_state.strategies)))
    c4.metric("Execution Mode", "Paper Only", "Safe")
    st.info("Use Strategy Lab for Gemini reviews, Backtester for Gold/Oil/BTC or MT5 CSV tests, and Whale Feed for live public fills.")

def _render_strategy_lab() -> None:
    st.title("Strategy Lab")
    sys_msg = "You are Atlas, a disciplined trading research assistant. Be concise, structured, and realistic. Never promise profits."
    with st.form("add_strategy", clear_on_submit=True):
        idea = st.text_area("Describe a strategy idea in plain English")
        auto_rev = st.checkbox("Generate Gemini rule review on add", value=True)
        if st.form_submit_button("Add to Backtest Queue") and idea.strip():
            entry = {"idea": idea.strip(), "status": "Queued", "review": ""}
            if auto_rev:
                try:
                    with st.spinner("Reviewing with Gemini..."):
                        usr_msg = f"Strategy: {idea.strip()}\n\nGive 4 short sections: 1. Testable Rules 2. Weak Links 3. Single Tweak to Test 4. Out-of-Sample Check."
                        entry["review"] = call_gemini(usr_msg, sys_msg)
                        entry["status"] = "Reviewed"
                except Exception as exc:
                    st.error(f"Gemini review error: {exc}")
            st.session_state.strategies.append(entry)
            save_persistent_state()
            st.rerun()
    st.dataframe(pd.DataFrame([{"Idea": s["idea"], "Status": s["status"]} for s in st.session_state.strategies]), use_container_width=True)
    for idx, strat in enumerate(st.session_state.strategies):
        with st.expander(f"{idx + 1}. {strat['idea']} ({strat['status']})"):
            st.markdown(strat["review"]) if strat.get("review") else st.caption("No Gemini review yet.")
            ca, cb = st.columns(2)
            if ca.button("Run / Refresh Gemini Review", key=f"rev_{idx}"):
                try:
                    with st.spinner("Analyzing..."):
                        usr_msg = f"Strategy: {strat['idea']}\n\nGive 4 short sections: 1. Testable Rules 2. Weak Links 3. Single Tweak to Test 4. Out-of-Sample Check."
                        st.session_state.strategies[idx]["review"] = call_gemini(usr_msg, sys_msg)
                        st.session_state.strategies[idx]["status"] = "Reviewed"
                        save_persistent_state()
                        st.rerun()
                except Exception as exc:
                    st.error(f"Gemini failed: {exc}")
            if cb.button("Delete Strategy", key=f"del_{idx}"):
                st.session_state.strategies.pop(idx)
                save_persistent_state()
                st.rerun()

def _render_backtester() -> None:
    st.title("Historical Strategy Backtester")
    st.caption("70% In-Sample / 30% Out-of-Sample • Next-bar open entry • Conservative SL-first tie rule")
    source = st.radio("Data Source", ["Yahoo Finance (BTC, Gold, US Oil)", "Kraken Public OHLC", "CSV Upload (MT5 / Custom)"], horizontal=True)
    uploaded_csv, ticker, pair, tf_label = None, "GC=F", "XBTUSD", "1H"
    yf_assets = {"XAUUSD Proxy (Gold Futures GC=F)": "GC=F", "US Oil Proxy (WTI Crude CL=F)": "CL=F", "BTC (BTC-USD)": "BTC-USD"}
    if source == "Yahoo Finance (BTC, Gold, US Oil)":
        c1, c2 = st.columns(2)
        ticker = yf_assets[c1.selectbox("Market", list(yf_assets.keys()))]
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

def _render_whale_feed() -> None:
    st.title("Whale Buy / Sell Scanner (Kraken Public Trades)")
    c1, c2 = st.columns(2)
    pair = c1.selectbox("Public Crypto Pair", ["XBTUSD", "ETHUSD", "SOLUSD", "PAXGUSD"])
    min_usd = c2.number_input("Minimum Trade Size (USD)", min_value=1000, value=25000, step=5000)
    if st.button("Scan Recent Trades"):
        try:
            df = fetch_whale_trades(pair=pair, min_usd=float(min_usd))
            st.dataframe(df, use_container_width=True) if not df.empty else st.warning("No trades above that USD threshold in latest batch.")
        except Exception as exc:
            st.error(f"Could not fetch feed: {exc}")

def _render_coach() -> None:
    st.title("Atlas Coach")
    for msg in st.session_state.coach_log:
        st.markdown(f"**{msg['role']}:** {msg['text']}")
    with st.form("coach_form", clear_on_submit=True):
        note = st.text_input("Log a check-in, rule break, or question")
        if st.form_submit_button("Send") and note.strip():
            clean = note.strip()
            st.session_state.coach_log.append({"role": "You", "text": clean})
            try:
                with st.spinner("Atlas is thinking..."):
                    hist = "\n".join(f"{m['role']}: {m['text']}" for m in st.session_state.coach_log[-8:])
                    sys_msg = "You are Atlas, a direct trading accountability coach. Demo mode is active with a 2.0% daily risk cap. Keep replies under 140 words."
                    reply = call_gemini(f"Recent chat:\n{hist}\n\nUser: {clean}", sys_msg)
            except Exception as exc:
                reply = f"Gemini hiccup ({exc}). Protect your 2.0% daily risk cap and try again."
            st.session_state.coach_log.append({"role": "Atlas", "text": reply})
            save_persistent_state()
            st.rerun()

def run_app() -> None:
    st.set_page_config(page_title="Atlas Command Center", layout="wide")
    st.markdown(
        "<style>.stApp{background-color:#0b1118;color:#e5e7eb;}"
        "section[data-testid='stSidebar']{background-color:#111827;border-right:1px solid #1f2937;}"
        "div[data-testid='metric-container']{background-color:#131c27;border:1px solid #1f2937;padding:14px 16px;border-radius:10px;}"
        "div.stButton>button{background-color:#10b981;color:#062118;font-weight:600;border:none;border-radius:8px;}"
        "div.stButton>button:hover{background-color:#059669;color:#ffffff;}</style>",
        unsafe_allow_html=True,
    )
    expected_pw = get_secret("ADMIN_PASSWORD")
    if not expected_pw:
        st.error("ADMIN_PASSWORD missing in Streamlit Secrets.")
        st.stop()
    if not st.session_state.get("authenticated", False):
        st.title("Atlas Admin Login")
        with st.form("admin_login_form"):
            entered_pw = st.text_input("Admin Password", type="password")
            if st.form_submit_button("Unlock Atlas"):
                if hmac.compare_digest(entered_pw.encode("utf-8"), expected_pw.encode("utf-8")):
                    st.session_state.authenticated = True
                    st.rerun()
                else:
                    st.error("Incorrect password.")
        st.stop()
    if "state_loaded" not in st.session_state:
        loaded, mode = load_persistent_state()
        st.session_state.strategies = loaded.get("strategies", DEFAULT_STRATEGIES)
        st.session_state.coach_log = loaded.get("coach_log", DEFAULT_COACH_LOG)
        st.session_state.storage_mode = mode
        st.session_state.state_loaded = True
    st.sidebar.title("ATLAS")
    st.sidebar.caption("Demo Mode • Personal Research Build")
    st.sidebar.caption("Gemini API: Key Configured" if get_secret("GEMINI_API_KEY") else "Gemini API: Missing Key")
    st.sidebar.caption(f"Storage: {st.session_state.get('storage_mode', 'Session Only')}")
    page = st.sidebar.radio("Navigation", ["Overview", "Strategy Lab", "Backtester", "Whale Feed", "Atlas Coach"])
    if st.sidebar.button("Log out"):
        st.session_state.authenticated = False
        st.rerun()
    routes = {
        "Overview": _render_overview,
        "Strategy Lab": _render_strategy_lab,
        "Backtester": _render_backtester,
        "Whale Feed": _render_whale_feed,
        "Atlas Coach": _render_coach,
    }
    routes[page]()

