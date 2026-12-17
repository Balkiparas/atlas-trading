from datetime import datetime, timezone
import hmac
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="Atlas Command Center",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp {
            background-color: #0b1118;
            color: #e5e7eb;
        }
        [data-testid="stSidebar"] {
            background-color: #131c27;
        }
        div[data-testid="stMetric"] {
            background-color: #131c27;
            border: 1px solid #1f2d3d;
            border-radius: 10px;
            padding: 14px 16px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def require_admin_login() -> bool:
    if st.session_state.get("admin_authenticated", False):
        return True

    expected_password = st.secrets.get("ADMIN_PASSWORD", "")
    st.title("Atlas Admin Login")
    if not expected_password:
        st.warning(
            "ADMIN_PASSWORD is not set in Streamlit Secrets yet. "
            "Open Settings -> Secrets in Streamlit Community Cloud and add ADMIN_PASSWORD."
        )
        return False

    with st.form("admin_login_form", clear_on_submit=True):
        entered = st.text_input("Admin Password", type="password")
        submitted = st.form_submit_button("Unlock Atlas")
        if submitted:
            if hmac.compare_digest(entered, str(expected_password)):
                st.session_state["admin_authenticated"] = True
                st.rerun()
            else:
                st.error("Incorrect password.")
    return False


if not require_admin_login():
    st.stop()

if "strategies" not in st.session_state:
    st.session_state.strategies = [
        {"idea": "VWAP + Volume Spike (1H)", "status": "Queued"},
        {"idea": "Session Range Sweep + Reversal", "status": "Queued"},
    ]

if "coach_log" not in st.session_state:
    st.session_state.coach_log = [
        {
            "role": "Atlas",
            "text": "Command center online. Demo mode active—protect your daily risk cap first.",
        }
    ]


def fetch_whale_trades(pair: str = "XBTUSD", min_usd: float = 25000.0) -> pd.DataFrame:
    url = f"https://api.kraken.com/0/public/Trades?pair={pair}"
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    if data.get("error"):
        raise RuntimeError(", ".join(data["error"]))
    result_key = [k for k in data["result"].keys() if k != "last"][0]
    rows = []
    for price, volume, ts, side, order_type, *_ in data["result"][result_key]:
        p = float(price)
        v = float(volume)
        notional = p * v
        if notional >= min_usd:
            rows.append(
                {
                    "Time (UTC)": datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%H:%M:%S"),
                    "Side": "BUY" if side == "b" else "SELL",
                    "Type": "Market" if order_type == "m" else "Limit",
                    "Price": round(p, 2),
                    "Size": round(v, 4),
                    "Value (USD)": round(notional, 2),
                }
            )
    return pd.DataFrame(rows).iloc[::-1] if rows else pd.DataFrame()


st.sidebar.title("ATLAS")
st.sidebar.caption("Demo Mode • Personal Research Build")
page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Strategy Lab", "Whale Feed", "Atlas Coach"],
)
if st.sidebar.button("Log out"):
    st.session_state["admin_authenticated"] = False
    st.rerun()

if page == "Overview":
    st.title("Atlas Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Demo Balance", "$10,000.00", "0.0%")
    c2.metric("Daily Risk Limit", "2.0% Max", "0.0% Used")
    c3.metric("Queued Strategies", str(len(st.session_state.strategies)))
    c4.metric("Execution Mode", "Paper Only", "Safe")
    st.info(
        "Pairs and rules are intentionally unlocked. Drop ideas in Strategy Lab or test live large fills in Whale Feed."
    )

elif page == "Strategy Lab":
    st.title("Strategy Lab")
    with st.form("add_strategy", clear_on_submit=True):
        idea = st.text_area("Describe a strategy idea in plain English")
        submitted = st.form_submit_button("Add to Backtest Queue")
        if submitted and idea.strip():
            st.session_state.strategies.append({"idea": idea.strip(), "status": "Queued"})
    st.dataframe(pd.DataFrame(st.session_state.strategies), use_container_width=True)

elif page == "Whale Feed":
    st.title("Whale Buy / Sell Scanner (Kraken Public Trades)")
    col1, col2 = st.columns(2)
    pair = col1.selectbox("Public Crypto Pair", ["XBTUSD", "ETHUSD", "SOLUSD"])
    min_usd = col2.number_input("Minimum Trade Size (USD)", min_value=1000, value=25000, step=5000)
    if st.button("Scan Recent Trades"):
        try:
            df = fetch_whale_trades(pair=pair, min_usd=float(min_usd))
            if df.empty:
                st.warning(
                    "No trades above that USD threshold in the latest public batch. Lower the threshold and scan again."
                )
            else:
                st.dataframe(df, use_container_width=True)
        except Exception as exc:
            st.error(f"Could not fetch feed: {exc}")

elif page == "Atlas Coach":
    st.title("Atlas Coach")
    for msg in st.session_state.coach_log:
        st.markdown(f"**{msg['role']}:** {msg['text']}")
    with st.form("coach_form", clear_on_submit=True):
        note = st.text_input("Log a check-in, rule break, or question")
        send = st.form_submit_button("Send")
        if send and note.strip():
            st.session_state.coach_log.append({"role": "You", "text": note.strip()})
            st.session_state.coach_log.append(
                {
                    "role": "Atlas",
                    "text": "Logged. Stick to your daily loss cap—next step is wiring Gemini API and Telegram here.",
                }
            )
            st.rerun()

