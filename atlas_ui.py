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
    st.info("Use Strategy Lab for Gemini reviews, Backtester for Kraken or MT5 CSV tests, and Whale Feed for live public fills.")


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
