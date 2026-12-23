import base64
import hmac
import json
import os
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Atlas Command Center", layout="wide")

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODELS = ["gemini-2.5-flash", "gemini-2.5-flash-lite"]
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
STATE_FILE_PATH = "atlas_state.json"

DEFAULT_STRATEGIES = [
    {"idea": "VWAP + Volume Spike (1H)", "status": "Queued", "review": ""},
    {"idea": "Session Range Sweep + Reversal", "status": "Queued", "review": ""},
]

DEFAULT_COACH_LOG = [
    {
        "role": "Atlas",
        "text": "Command center online. Demo mode active—protect your daily risk cap first.",
    }
]


def apply_dark_theme() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0b1118;
            color: #e5e7eb;
        }
        section[data-testid="stSidebar"] {
            background-color: #111827;
            border-right: 1px solid #1f2937;
        }
        div[data-testid="metric-container"] {
            background-color: #131c27;
            border: 1px solid #1f2937;
            padding: 14px 16px;
            border-radius: 10px;
        }
        div.stButton > button {
            background-color: #10b981;
            color: #062118;
            font-weight: 600;
            border: none;
            border-radius: 8px;
        }
        div.stButton > button:hover {
            background-color: #059669;
            color: #ffffff;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_secret(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.getenv(key, default).strip()


def require_admin_login() -> None:
    expected_pw = get_secret("ADMIN_PASSWORD")
    if not expected_pw:
        st.error(
            "ADMIN_PASSWORD is not configured in Streamlit Secrets. "
            "Open Settings -> Secrets and add ADMIN_PASSWORD = \"your-password\"."
        )
        st.stop()

    if st.session_state.get("authenticated", False):
        return

    st.title("Atlas Admin Login")
    st.caption("Personal Research & Paper-Trading Command Center")
    with st.form("admin_login_form"):
        entered_pw = st.text_input("Admin Password", type="password")
        submit = st.form_submit_button("Unlock Atlas")
        if submit:
            if hmac.compare_digest(entered_pw.encode("utf-8"), expected_pw.encode("utf-8")):
                st.session_state.authenticated = True
                st.rerun()
            else:
                st.error("Incorrect password.")
    st.stop()


def github_config() -> tuple[str, str, str]:
    token = get_secret("GITHUB_TOKEN")
    repo = get_secret("GITHUB_REPO", "Balkiparas/atlas-trading")
    branch = get_secret("GITHUB_BRANCH", "main")
    return token, repo, branch


def load_persistent_state() -> tuple[dict[str, Any], str]:
    token, repo, branch = github_config()
    if token and repo:
        url = f"https://github.com{repo}/contents/{STATE_FILE_PATH}"
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
        }
        try:
            resp = requests.get(url, headers=headers, params={"ref": branch}, timeout=10)
            if resp.status_code == 200:
                payload = resp.json()
                raw = base64.b64decode(payload["content"]).decode("utf-8")
                data = json.loads(raw)
                st.session_state.github_file_sha = payload.get("sha", "")
                return data, "GitHub Sync"
            if resp.status_code == 404:
                st.session_state.github_file_sha = ""
                return {
                    "strategies": DEFAULT_STRATEGIES,
                    "coach_log": DEFAULT_COACH_LOG,
                }, "GitHub Sync"
        except Exception:
            pass

    if os.path.exists(STATE_FILE_PATH):
        try:
            with open(STATE_FILE_PATH, "r", encoding="utf-8") as fh:
                return json.load(fh), "Local File"
        except Exception:
            pass

    return {
        "strategies": DEFAULT_STRATEGIES,
        "coach_log": DEFAULT_COACH_LOG,
    }, "Session Only"


def save_persistent_state() -> None:
    state_payload = {
        "strategies": st.session_state.strategies,
        "coach_log": st.session_state.coach_log,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    serialized = json.dumps(state_payload, indent=2)

    token, repo, branch = github_config()
    if token and repo:
        url = f"https://github.com{repo}/contents/{STATE_FILE_PATH}"
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
        }
        sha = st.session_state.get("github_file_sha", "")
        if not sha:
            try:
                check = requests.get(url, headers=headers, params={"ref": branch}, timeout=10)
                if check.status_code == 200:
                    sha = check.json().get("sha", "")
            except Exception:
                sha = ""

        body: dict[str, Any] = {
            "message": "Update Atlas state",
            "content": base64.b64encode(serialized.encode("utf-8")).decode("ascii"),
            "branch": branch,
        }
        if sha:
            body["sha"] = sha

        try:
            put_resp = requests.put(url, headers=headers, json=body, timeout=12)
            if put_resp.status_code in (200, 201):
                st.session_state.github_file_sha = put_resp.json().get("content", {}).get("sha", "")
                st.session_state.storage_mode = "GitHub Sync"
                return
        except Exception:
            pass

    try:
        with open(STATE_FILE_PATH, "w", encoding="utf-8") as fh:
            fh.write(serialized)
        st.session_state.storage_mode = "Local File"
    except Exception:
        st.session_state.storage_mode = "Session Only"


def get_model_chain() -> list[str]:
    primary = get_secret("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    fallback_raw = get_secret("GEMINI_FALLBACK_MODELS", ",".join(DEFAULT_FALLBACK_MODELS))
    fallbacks = [m.strip() for m in fallback_raw.split(",") if m.strip()]
    ordered: list[str] = []
    for m in [primary] + fallbacks:
        if m and m not in ordered:
            ordered.append(m)
    return ordered


def call_gemini(prompt: str, system_instruction: str) -> str:
    api_key = get_secret("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing in Streamlit Secrets.")

    models = get_model_chain()
    last_error = "Unknown Gemini error"

    for model_name in models:
        url = (
            f"https://googleapis.com"
            f"{model_name}:generateContent?key={api_key}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.4, "maxOutputTokens": 900},
        }
        for attempt in range(2):
            try:
                resp = requests.post(url, json=payload, timeout=25)
                if resp.status_code == 200:
                    data = resp.json()
                    candidates = data.get("candidates", [])
                    if candidates:
                        parts = candidates[0].get("content", {}).get("parts", [])
                        text = "".join(p.get("text", "") for p in parts).strip()
                        if text:
                            return text
                    raise RuntimeError(f"Empty response from {model_name}.")

                last_error = f"Gemini API error ({resp.status_code}) on {model_name}: {resp.text[:300]}"
                if resp.status_code in RETRYABLE_STATUS_CODES and attempt == 0:
                    time.sleep(1.5)
                    continue
                break
            except requests.RequestException as exc:
                last_error = f"Network error on {model_name}: {exc}"
                if attempt == 0:
                    time.sleep(1.5)
                    continue
                break

    raise RuntimeError(last_error)


def review_strategy_with_gemini(idea: str) -> str:
    system_prompt = (
        "You are Atlas, a disciplined quantitative trading research assistant. "
        "Keep answers concise, structured, and realistic. Never promise profits."
    )
    user_prompt = (
        f"Strategy idea: {idea}\n\n"
        "Respond using these 4 short sections:\n"
        "1. **Testable Rules:** Convert into explicit entry, stop-loss, take-profit, and session filters.\n"
        "2. **Main Weak Links:** Identify spread, slippage, choppy-market, or overfitting risks.\n"
        "3. **Single Tweak to Test First:** Propose exactly ONE concrete filter or parameter to compare.\n"
        "4. **Out-of-Sample Check:** Explain how to validate on unseen dates before demo use."
    )
    return call_gemini(user_prompt, system_prompt)


def chat_with_atlas_coach(user_message: str) -> str:
    recent_history = st.session_state.coach_log[-8:]
    history_lines = "\n".join(f"{m['role']}: {m['text']}" for m in recent_history)
    queued = ", ".join(s["idea"] for s in st.session_state.strategies) or "None"

    system_prompt = (
        "You are Atlas, a supportive, direct trading accountability coach and friend. "
        "Demo mode is active with a hard 2.0% daily risk cap. Keep replies practical, "
        "short (under 140 words), and focused on discipline, risk rules, and backtesting."
    )
    user_prompt = (
        f"Queued strategies: {queued}\n"
