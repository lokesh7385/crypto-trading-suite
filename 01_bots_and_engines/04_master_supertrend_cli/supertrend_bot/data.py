from __future__ import annotations

from typing import Optional
import pandas as pd
import requests
from urllib.parse import urlencode


def get_exchange(name: str):
    # Placeholder kept for compatibility; now we implement minimal REST clients
    return name.lower()


def fetch_ohlcv_df(exchange: str, symbol: str, timeframe: str, limit: int = 500) -> pd.DataFrame:
    exch = exchange.lower()
    if exch == "binance":
        # Binance klines endpoint. Symbol must be like BTCUSDT
        symbol_binance = symbol.replace("/", "")
        params = {
            "symbol": symbol_binance,
            "interval": timeframe,
            "limit": limit,
        }
        url = f"https://api.binance.com/api/v3/klines?{urlencode(params)}"
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        # 
        # [
        #   [
        #     1499040000000,      // Open time
        #     "0.01634790",       // Open
        #     "0.80000000",       // High
        #     "0.01575800",       // Low
        #     "0.01577100",       // Close
        #     "148976.11427815",  // Volume
        #     1499644799999,      // Close time
        #     ...
        #   ]
        # ]
        rows = []
        for k in data:
            rows.append([
                int(k[0]),
                float(k[1]),
                float(k[2]),
                float(k[3]),
                float(k[4]),
                float(k[5]),
            ])
        df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        return df.set_index("timestamp").sort_index()
    else:
        raise ValueError(f"Unsupported exchange without ccxt: {exchange}")
