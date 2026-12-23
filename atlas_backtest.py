from typing import Any
import numpy as np
import pandas as pd
import requests


def fetch_kraken_ohlc(pair: str = "XBTUSD", interval: int = 60) -> pd.DataFrame:
    url = "https://kraken.com" + f"/0/public/OHLC?pair={pair}&interval={interval}"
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
