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
    df = yf.Ticker(ticker).history(period=period_map[interval], interval=yf_interval, auto_adjust=False)
    if df is None or df.empty:
        raise RuntimeError(f"No data returned from Yahoo Finance for {ticker}.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(c[0]).strip().lower() for c in df.columns]
    else:
        df.columns = [str(c).strip().lower() for c in df.columns]
    out = pd.DataFrame({"time": pd.to_datetime(df.index, utc=True)})
    for c in ["open", "high", "low", "close"]:
        if c not in df.columns:
            raise RuntimeError(f"Missing column '{c}' in Yahoo data (found: {list(df.columns)})")
        out[c] = pd.to_numeric(df[c].values, errors="coerce")
    out["volume"] = pd.to_numeric(df["volume"].values, errors="coerce") if "volume" in df.columns else 1.0
    out["volume"] = out["volume"].fillna(1.0)
    out = out.dropna(subset=["time", "open", "high", "low", "close"]).sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)
    if interval == "4h":
        out = out.set_index("time").resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna().reset_index()
    return out.iloc[:-1][["time", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def parse_uploaded_ohlcv(uploaded_file: Any) -> pd.DataFrame:
    text = uploaded_file.getvalue().decode("utf-8-sig", errors="replace")
    lines = text.splitlines()
    first = lines[0] if lines else ""
    sep = "\t" if "\t" in first else (";" if first.count(";") > first.count(",") else ",")
    uploaded_file.seek(0)
    df = pd.read_csv(uploaded_file, sep=sep)
    df = df.rename(columns={c: str(c).strip().strip("<>").lower() for c in df.columns})
    if "date" in df.columns and "time" in df.columns:
        dt = pd.to_datetime(df["date"].astype(str).str.strip() + " " + df["time"].astype(str).str.strip(), errors="coerce", utc=True)
    else:
        t_col = next((c for c in ["time", "datetime", "date", "timestamp"] if c in df.columns), None)
        if t_col is None:
            raise ValueError("Missing Date/Time column in CSV.")
        raw_t = df[t_col]
        if pd.api.types.is_numeric_dtype(raw_t):
            dt = pd.to_datetime(raw_t, unit="ms" if raw_t.dropna().median() > 1e11 else "s", errors="coerce", utc=True)
        else:
            dt = pd.to_datetime(raw_t, errors="coerce", utc=True)
    out = pd.DataFrame({"time": dt})
    for col in ["open", "high", "low", "close"]:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
        out[col] = pd.to_numeric(df[col], errors="coerce")
    v_col = next((c for c in ["volume", "tickvol", "vol", "tick_volume"] if c in df.columns), None)
    out["volume"] = pd.to_numeric(df[v_col], errors="coerce").fillna(1.0) if v_col else 1.0
    out = out.dropna(subset=["time", "open", "high", "low", "close"]).sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)
    if len(out) < 60:
        raise ValueError(f"Need at least 60 valid bars (found {len(out)}).")
    return out

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()
    tr = pd.concat([d["high"] - d["low"], (d["high"] - d["close"].shift(1)).abs(), (d["low"] - d["close"].shift(1)).abs()], axis=1).max(axis=1)
    d["atr14"] = tr.rolling(14).mean()
    d["vol_ma20"] = d["volume"].rolling(20).mean()
    tp = (d["high"] + d["low"] + d["close"]) / 3.0
    day_key = d["time"].dt.date
    d["vwap"] = ((tp * d["volume"]).groupby(day_key).cumsum() / d["volume"].groupby(day_key).cumsum().replace(0, np.nan)).fillna(tp)
    return d

def generate_signal(row: pd.Series, prev: pd.Series, template: str) -> str:
    if pd.isna(row["atr14"]) or row["atr14"] <= 0:
        return "NONE"
    if template == "VWAP + Volume Spike":
        vol_ok = row["volume"] > (1.3 * row["vol_ma20"]) if pd.notna(row["vol_ma20"]) else True
        if row["close"] > row["vwap"] and prev["close"] <= prev["vwap"] and vol_ok:
            return "LONG"
        if row["close"] < row["vwap"] and prev["close"] >= prev["vwap"] and vol_ok:
            return "SHORT"
    elif template == "Candle Sweep + Reversal":
        if row["low"] < prev["low"] and row["close"] > prev["low"] and row["close"] > row["open"]:
            return "LONG"
        if row["high"] > prev["high"] and row["close"] < prev["high"] and row["close"] < row["open"]:
            return "SHORT"
    elif template == "EMA 20/50 Trend Pullback":
        if row["ema20"] > row["ema50"] and row["low"] <= row["ema20"] and row["close"] > row["ema20"]:
            return "LONG"
        if row["ema20"] < row["ema50"] and row["high"] >= row["ema20"] and row["close"] < row["ema20"]:
            return "SHORT"
    return "NONE"

def run_backtest_slice(df: pd.DataFrame, template: str, rr: float, atr_m: float, risk_pct: float, fee_bps: float, cap: float = 10000.0):
    equity, peak, max_dd, cost_rate = cap, cap, 0.0, fee_bps / 10000.0
    trades, eq_pts, pos = [], [], None
    for i in range(1, len(df)):
        row, prev = df.iloc[i], df.iloc[i - 1]
        if pos is not None:
            exit_p, outcome = None, ""
            if pos["side"] == "LONG":
                sl_hit, tp_hit = row["low"] <= pos["sl"], row["high"] >= pos["tp"]
            else:
                sl_hit, tp_hit = row["high"] >= pos["sl"], row["low"] <= pos["tp"]
            if sl_hit and tp_hit:
                exit_p, outcome = pos["sl"], "SL (tie)"
            elif sl_hit:
                exit_p, outcome = pos["sl"], "SL"
            elif tp_hit:
                exit_p, outcome = pos["tp"], "TP"
            if exit_p is not None:
                entry, units = pos["entry"], pos["units"]
                gross = (exit_p - entry) * units if pos["side"] == "LONG" else (entry - exit_p) * units
                net = gross - (entry * units + exit_p * units) * cost_rate
                equity += net
                peak = max(peak, equity)
                max_dd = max(max_dd, ((peak - equity) / peak) * 100.0 if peak > 0 else 0.0)
                trades.append({
                    "Entry Time (UTC)": pos["entry_time"].strftime("%Y-%m-%d %H:%M"),
                    "Exit Time (UTC)": row["time"].strftime("%Y-%m-%d %H:%M"),
                    "Side": pos["side"],
                    "Entry": round(entry, 4),
                    "Exit": round(exit_p, 4),
                    "Result": outcome,
                    "Net PnL ($)": round(net, 2),
                    "Equity ($)": round(equity, 2),
                })
                pos = None
        if pos is None and i < len(df) - 1:
            sig = generate_signal(row, prev, template)
            if sig in ("LONG", "SHORT"):
                nxt = df.iloc[i + 1]
                entry, stop_d = float(nxt["open"]), float(row["atr14"]) * atr_m
                if stop_d > 0 and equity > 0:
                    units = (equity * (risk_pct / 100.0)) / stop_d
                    sl = entry - stop_d if sig == "LONG" else entry + stop_d
                    tp = entry + (stop_d * rr) if sig == "LONG" else entry - (stop_d * rr)
                    pos = {"side": sig, "entry": entry, "sl": sl, "tp": tp, "units": units, "entry_time": nxt["time"]}
        eq_pts.append({"time": row["time"], "Equity": equity})
    t_df, e_df = pd.DataFrame(trades), pd.DataFrame(eq_pts)
    n = len(t_df)
    if n > 0:
        wins, losses = t_df[t_df["Net PnL ($)"] > 0], t_df[t_df["Net PnL ($)"] <= 0]
        wr = (len(wins) / n) * 100.0
        gp, gl = float(wins["Net PnL ($)"].sum()), abs(float(losses["Net PnL ($)"].sum()))
        pf = (gp / gl) if gl > 0 else 99.0
        ret = ((equity - cap) / cap) * 100.0
    else:
        wr, pf, ret = 0.0, 0.0, 0.0
    summary = {
        "Trades": n,
        "Win Rate (%)": round(wr, 1),
        "Profit Factor": round(pf, 2),
        "Net Return (%)": round(ret, 2),
        "Max Drawdown (%)": round(max_dd, 2),
        "Ending Equity ($)": round(equity, 2),
    }
    return summary, t_df, e_df

