import base64
import json
import os
import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests
import streamlit as st

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODELS = ["gemini-2.5-flash", "gemini-2.5-flash-lite"]
RETRYABLE_CODES = {429, 500, 502, 503, 504}
STATE_FILE = "atlas_state.json"

DEFAULT_STRATEGIES = [
    {"idea": "VWAP + Volume Spike (1H)", "status": "Queued", "review": ""},
    {"idea": "Session Range Sweep + Reversal", "status": "Queued", "review": ""},
]
DEFAULT_COACH_LOG = [
    {"role": "Atlas", "text": "Command center online. Demo mode active—protect your daily risk cap first."}
]


def get_secret(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.getenv(key, default).strip()


def _github_url(repo: str) -> str:
    host = chr(46).join(["api", "github", "com"])
    return f"https://{host}/repos/{repo}/contents/{STATE_FILE}"


def load_persistent_state() -> tuple[dict[str, Any], str]:
    token = get_secret("GITHUB_TOKEN")
    repo = get_secret("GITHUB_REPO", "Balkiparas/atlas-trading")
    branch = get_secret("GITHUB_BRANCH", "main")
    if token and repo:
        url = _github_url(repo)
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
        try:
            resp = requests.get(url, headers=headers, params={"ref": branch}, timeout=10)
            if resp.status_code == 200:
                payload = resp.json()
                data = json.loads(base64.b64decode(payload["content"]).decode("utf-8"))
                st.session_state.github_file_sha = payload.get("sha", "")
                return data, "GitHub Sync"
            if resp.status_code == 404:
                st.session_state.github_file_sha = ""
                return {"strategies": DEFAULT_STRATEGIES, "coach_log": DEFAULT_COACH_LOG}, "GitHub Sync"
        except Exception:
            pass
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as fh:
                return json.load(fh), "Local File"
        except Exception:
            pass
    return {"strategies": DEFAULT_STRATEGIES, "coach_log": DEFAULT_COACH_LOG}, "Session Only"

def save_persistent_state() -> None:
    payload_obj = {
        "strategies": st.session_state.strategies,
        "coach_log": st.session_state.coach_log,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    serialized = json.dumps(payload_obj, indent=2)
    token = get_secret("GITHUB_TOKEN")
    repo = get_secret("GITHUB_REPO", "Balkiparas/atlas-trading")
    branch = get_secret("GITHUB_BRANCH", "main")
    if token and repo:
        url = _github_url(repo)
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
        sha = st.session_state.get("github_file_sha", "")
        if not sha:
            try:
                chk = requests.get(url, headers=headers, params={"ref": branch}, timeout=10)
                if chk.status_code == 200:
                    sha = chk.json().get("sha", "")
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
        with open(STATE_FILE, "w", encoding="utf-8") as fh:
            fh.write(serialized)
        st.session_state.storage_mode = "Local File"
    except Exception:
        st.session_state.storage_mode = "Session Only"


def call_gemini(prompt: str, system_instruction: str) -> str:
    api_key = get_secret("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing in Streamlit Secrets.")
    primary = get_secret("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    fb_raw = get_secret("GEMINI_FALLBACK_MODELS", ",".join(DEFAULT_FALLBACK_MODELS))
    models = list(dict.fromkeys([primary] + [m.strip() for m in fb_raw.split(",") if m.strip()]))
    host = chr(46).join(["generativelanguage", "googleapis", "com"])
    last_err = "Unknown Gemini error"
    for model_name in models:
        url = f"https://{host}/v1beta/models/{model_name}:generateContent?key={api_key}"
        body = {
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.4, "maxOutputTokens": 900},
        }
        for attempt in range(2):
            try:
                resp = requests.post(url, json=body, timeout=25)
                if resp.status_code == 200:
                    cands = resp.json().get("candidates", [])
                    if cands:
                        parts = cands[0].get("content", {}).get("parts", [])
                        txt = "".join(p.get("text", "") for p in parts).strip()
                        if txt:
                            return txt
                    raise RuntimeError(f"Empty response from {model_name}.")
                last_err = f"Gemini error ({resp.status_code}) on {model_name}: {resp.text[:250]}"
                if resp.status_code in RETRYABLE_CODES and attempt == 0:
                    time.sleep(1.5)
                    continue
                break
            except requests.RequestException as exc:
                last_err = f"Network error on {model_name}: {exc}"
                if attempt == 0:
                    time.sleep(1.5)
                    continue
                break
    raise RuntimeError(last_err)


def fetch_whale_trades(pair: str = "XBTUSD", min_usd: float = 25000.0) -> pd.DataFrame:
    host = chr(46).join(["api", "kraken", "com"])
    url = f"https://{host}/0/public/Trades?pair={pair}"
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    if data.get("error"):
        raise RuntimeError(", ".join(data["error"]))
    r_key = [k for k in data["result"].keys() if k != "last"][0]
    rows = []
    for price, volume, ts, side, o_type, *_ in data["result"][r_key]:
        p, v = float(price), float(volume)
        if p * v >= min_usd:
            rows.append({
                "Time (UTC)": datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%H:%M:%S"),
                "Side": "BUY" if side == "b" else "SELL",
                "Type": "Market" if o_type == "m" else "Limit",
                "Price": round(p, 2),
                "Size": round(v, 4),
                "Value (USD)": round(p * v, 2),
            })
    return pd.DataFrame(rows).iloc[::-1] if rows else pd.DataFrame()

