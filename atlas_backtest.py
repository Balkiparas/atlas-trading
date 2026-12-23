from typing import Any
import numpy as np
import pandas as pd
import requests
import yfinance as yf


def fetch_kraken_ohlc(pair: str = "XBTUSD", interval: int = 60) -> pd.DataFrame:
    host = chr(46).join(["api", "kraken", "com"])
    url = f"https://{host}/0/public/OHLC?pair={pair}&interval={interval}"
    resp = requests.get(url, timeout=12)
    resp.raise_for_status()
    data = resp.json()
    if data.get("error"):
        raise RuntimeError(", ".join(data["error"]))
    r_key = [k for k in data["result"].keys() if k != "last"][0]
    df = pd.DataFrame(data["result"][r_key], columns=["ts", "open", "high", "low", "close", "vwap", "volume", "count"])
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df["time"] = pd.to_datetime(df["ts"].astype(int), unit="s", utc=True)
    df = df.sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)
    return df.iloc[:-1][["time", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def fetch_yahoo_ohlc(ticker: str = "GC=F", interval: str = "1h") -> pd.DataFrame:
    period_map = {"15m": "60d", "1h": "730d", "4h": "730d", "1d": "5y"}
    yf_interval = "1h" if interval == "4h" else interval
    df = yf.download(ticker, period=period_map[interval], interval=yf_interval, progress=False, auto_adjust=False)
    if df is None or df.empty:
        raise RuntimeError(f"No data returned from Yahoo Finance for {ticker}.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [str(c).lower() for c in df.columns]
    df = df.reset_index()
    t_col = "datetime" if "datetime" in df.columns else "date"
    df["time"] = pd.to_datetime(df[t_col], utc=True)
    for c in ["open", "high", "low", "close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(1.0) if "volume" in df.columns else 1.0
    df = df.dropna(subset=["time", "open", "high", "low", "close"]).sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)
    if interval == "4h":
        df = df.set_index("time").resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna().reset_index()
    return df.iloc[:-1][["time", "open", "high", "low", "close", "volume"]].reset_index(drop=True)
