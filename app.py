import base64
from datetime import datetime, timezone
import hmac
import json
from pathlib import Path
import time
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

LOCAL_STATE_PATH = Path("atlas_state.json")

DEFAULT_STRATEGIES = [
    {"idea": "VWAP + Volume Spike (1H)", "status": "Queued", "ai_review": ""},
    {"idea": "Session Range Sweep + Reversal", "status": "Queued", "ai_review": ""},
]

DEFAULT_COACH_LOG = [
    {
        "role": "Atlas",
        "text": "Command center online. Demo mode active—protect your daily risk cap first.",
    }
]


def get_github_store_config() -> dict | None:
    token = str(st.secrets.get("GITHUB_TOKEN", "")).strip()
    if not token:
        return None
    repo = str(st.secrets.get("GITHUB_REPO", "Balkiparas/atlas-trading")).strip()
    branch = str(st.secrets.get("GITHUB_BRANCH", "main")).strip() or "main"
    path = str(st.secrets.get("GITHUB_STATE_PATH", "atlas_state.json")).strip() or "atlas_state.json"
    return {"token": token, "repo": repo, "branch": branch, "path": path}


def load_atlas_state() -> tuple[list[dict], list[dict], str, str | None]:
    cfg = get_github_store_config()
    if cfg:
        url = f"https://api.github.com/repos/{cfg['repo']}/contents/{cfg['path']}"
        headers = {
            "Authorization": f"Bearer {cfg['token']}",
            "Accept": "application/vnd.github+json",
        }
        try:
            resp = requests.get(url, headers=headers, params={"ref": cfg["branch"]}, timeout=12)
            if resp.status_code == 200:
                payload = resp.json()
                raw = base64.b64decode(payload["content"]).decode("utf-8")
                parsed = json.loads(raw)
                strategies = parsed.get("strategies", DEFAULT_STRATEGIES)
                coach_log = parsed.get("coach_log", DEFAULT_COACH_LOG)
                return strategies, coach_log, "GitHub Sync", payload.get("sha")
            if resp.status_code == 404:
                return list(DEFAULT_STRATEGIES), list(DEFAULT_COACH_LOG), "GitHub Sync", None
        except Exception as exc:
            st.warning(f"GitHub load fell back to local file: {exc}")

    if LOCAL_STATE_PATH.exists():
        try:
            parsed = json.loads(LOCAL_STATE_PATH.read_text(encoding="utf-8"))
            strategies = parsed.get("strategies", DEFAULT_STRATEGIES)
            coach_log = parsed.get("coach_log", DEFAULT_COACH_LOG)
            return strategies, coach_log, "Local File", None
        except Exception:
            pass

    return list(DEFAULT_STRATEGIES), list(DEFAULT_COACH_LOG), "Local File", None


def save_atlas_state(strategies: list[dict], coach_log: list[dict]) -> None:
    data_obj = {
        "updated_utc": datetime.now(tz=timezone.utc).isoformat(),
        "strategies": strategies,
        "coach_log": coach_log,
    }
    serialized = json.dumps(data_obj, indent=2, ensure_ascii=False)
    try:
        LOCAL_STATE_PATH.write_text(serialized, encoding="utf-8")
    except Exception:
        pass

    cfg = get_github_store_config()
    if not cfg:
        st.session_state["storage_mode"] = "Local File"
        return

    url = f"https://api.github.com/repos/{cfg['repo']}/contents/{cfg['path']}"
    headers = {
        "Authorization": f"Bearer {cfg['token']}",
        "Accept": "application/vnd.github+json",
    }
    sha = st.session_state.get("github_state_sha")
    if not sha:
        try:
            check = requests.get(url, headers=headers, params={"ref": cfg["branch"]}, timeout=10)
            if check.status_code == 200:
                sha = check.json().get("sha")
        except Exception:
            pass

    body = {
        "message": "Atlas auto-save strategies and coach notes",
        "content": base64.b64encode(serialized.encode("utf-8")).decode("ascii"),
        "branch": cfg["branch"],
    }
    if sha:
        body["sha"] = sha

    try:
        put_resp = requests.put(url, headers=headers, json=body, timeout=15)
        if put_resp.ok:
            new_sha = put_resp.json().get("content", {}).get("sha")
            st.session_state["github_state_sha"] = new_sha
            st.session_state["storage_mode"] = "GitHub Sync"
        else:
            st.warning(f"Saved locally, but GitHub sync returned {put_resp.status_code}: {put_resp.text[:180]}")
    except Exception as exc:
        st.warning(f"Saved locally, but GitHub sync failed: {exc}")


if "state_initialized" not in st.session_state:
    init_strategies, init_coach, mode, sha = load_atlas_state()
    st.session_state.strategies = init_strategies
    st.session_state.coach_log = init_coach
    st.session_state["storage_mode"] = mode
    st.session_state["github_state_sha"] = sha
    st.session_state["state_initialized"] = True


def get_model_candidates() -> list[str]:
    primary = (
        str(st.secrets.get("GEMINI_MODEL", "gemini-3.5-flash-lite")).strip()
        or "gemini-3.5-flash-lite"
    )
    raw_fallbacks = str(
        st.secrets.get("GEMINI_FALLBACK_MODELS", "gemini-2.5-flash,gemini-2.5-flash-lite")
    )
    candidates = [primary]
    for item in raw_fallbacks.split(","):
        name = item.strip()
        if name and name not in candidates:
            candidates.append(name)
    return candidates


def call_gemini(prompt: str, system_instruction: str) -> str:
    api_key = st.secrets.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add GEMINI_API_KEY in Streamlit Cloud under Settings -> Secrets."
        )
    payload = {
        "system_instruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.4},
    }
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    retryable_codes = {429, 500, 502, 503, 504}
    last_error = "Unknown Gemini API error."

    for model in get_model_candidates():
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        for attempt in range(2):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=30)
            except requests.RequestException as exc:
                last_error = f"{model} network error: {exc}"
                if attempt == 0:
                    time.sleep(1.5)
                    continue
                break

            if resp.ok:
                data = resp.json()
                candidates = data.get("candidates", [])
                if not candidates:
                    last_error = f"{model} returned no candidates."
                    break
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "".join(part.get("text", "") for part in parts).strip()
                if text:
                    return text
                last_error = f"{model} returned an empty response."
                break

            last_error = f"Gemini API error ({resp.status_code}) on {model}: {resp.text[:250]}"
            if resp.status_code in retryable_codes:
                if attempt == 0:
                    time.sleep(1.5)
                    continue
                break
            if resp.status_code == 404:
                break
            raise RuntimeError(last_error)

    raise RuntimeError(last_error)


def review_strategy_with_gemini(idea: str) -> str:
    system_prompt = (
        "You are Atlas, a practical quantitative trading research assistant for a demo/paper-trading dashboard. "
        "Convert plain-English ideas into testable rules and flag overfitting, spread, and slippage risks. "
        "Never promise or guarantee profits."
    )
    user_prompt = (
        f"Strategy idea: {idea}\n\n"
        "Respond concisely with these four headings:\n"
        "1. Structured Rules (Symbol/Timeframe, Entry Trigger, Volume/Context Filter, Stop-Loss, Take-Profit, Session)\n"
        "2. Weak Links & Failure Modes (spread, slippage, chop, news spikes)\n"
        "3. One Single Improvement to Test First\n"
        "4. Out-of-Sample Check (how to test on unseen dates)"
    )
    return call_gemini(user_prompt, system_prompt)


def chat_with_atlas_coach(user_note: str) -> str:
    system_prompt = (
        "You are Atlas, a supportive, direct friend and trading discipline coach. "
        "Keep the user anchored to hard risk limits (max 2.0% daily risk cap, paper/demo mode only, no revenge trading). "
        "Keep replies concise, honest, and practical. Never promise profits."
    )
    recent_history = "\n".join(
        f"{m['role']}: {m['text']}" for m in st.session_state.coach_log[-8:]
    )
    queued = ", ".join(s["idea"] for s in st.session_state.strategies) or "None"
    prompt = (
        f"Queued strategies: {queued}\n"
        f"Recent conversation:\n{recent_history}\n\n"
        f"Latest message from user: {user_note}"
    )
    return call_gemini(prompt, system_prompt)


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
if st.secrets.get("GEMINI_API_KEY", "").strip():
    st.sidebar.caption("Gemini API: Key Configured")
else:
    st.sidebar.caption("Gemini API: Missing Secret")
st.sidebar.caption(f"Storage: {st.session_state.get('storage_mode', 'Local File')}")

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
        "Pairs and rules are intentionally unlocked. Drop ideas in Strategy Lab for Gemini rule reviews or scan fills in Whale Feed."
    )

elif page == "Strategy Lab":
    st.title("Strategy Lab")
    with st.form("add_strategy", clear_on_submit=True):
        idea = st.text_area("Describe a strategy idea in plain English")
        auto_review = st.checkbox("Generate Gemini rule review on add", value=True)
        submitted = st.form_submit_button("Add to Backtest Queue")
        if submitted and idea.strip():
            clean_idea = idea.strip()
            ai_review = ""
            status = "Queued"
            if auto_review:
                with st.spinner("Reviewing strategy with Gemini..."):
                    try:
                        ai_review = review_strategy_with_gemini(clean_idea)
                        status = "Reviewed"
                    except Exception as exc:
                        st.error(f"Could not generate Gemini review: {exc}")
            st.session_state.strategies.append(
                {"idea": clean_idea, "status": status, "ai_review": ai_review}
            )
            save_atlas_state(st.session_state.strategies, st.session_state.coach_log)

    summary_rows = [
        {"idea": item["idea"], "status": item["status"]}
        for item in st.session_state.strategies
    ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

    st.subheader("Gemini Strategy Reviews")
    for idx, item in enumerate(st.session_state.strategies):
        with st.expander(f"{idx + 1}. {item['idea']} ({item['status']})"):
            if item.get("ai_review"):
                st.markdown(item["ai_review"])
            else:
                st.caption("No Gemini review yet.")
            col_a, col_b = st.columns([2, 1])
            if col_a.button("Run / Refresh Gemini Review", key=f"review_btn_{idx}"):
                with st.spinner("Analyzing strategy rules..."):
                    try:
                        item["ai_review"] = review_strategy_with_gemini(item["idea"])
                        item["status"] = "Reviewed"
                        save_atlas_state(st.session_state.strategies, st.session_state.coach_log)
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not generate Gemini review: {exc}")
            if col_b.button("Delete Strategy", key=f"delete_btn_{idx}"):
                st.session_state.strategies.pop(idx)
                save_atlas_state(st.session_state.strategies, st.session_state.coach_log)
                st.rerun()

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
            clean_note = note.strip()
            with st.spinner("Atlas is replying..."):
                try:
                    reply = chat_with_atlas_coach(clean_note)
                    st.session_state.coach_log.append({"role": "You", "text": clean_note})
                    st.session_state.coach_log.append({"role": "Atlas", "text": reply})
                    save_atlas_state(st.session_state.strategies, st.session_state.coach_log)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not reach Gemini API: {exc}")
