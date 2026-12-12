"""Multi-stream asynchronous data loader and local DuckDB caching for Bybit V5 Linear Perps."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any, Dict, List, Optional
import aiohttp
import duckdb
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = "data/market_cache.duckdb"
BASE_URL = "https://api.bybit.com"

KLINE_COLUMNS = [
    "startTime",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "turnover",
]


def calculate_clv_and_delta(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate Close Location Value (CLV) and intrabar Order Flow Delta.

    Formula per SKILL.md:
        clv = ((close - low) - (high - close)) / np.where((high - low) == 0, 1.0, (high - low))
        delta = volume * clv

    CRITICAL RULE:
        Bybit /v5/market/kline does NOT return taker_buy_volume.
        Order Flow Delta must be estimated using Close Location Value.
    """
    close = df["close"].to_numpy(dtype=np.float64)
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    volume = df["volume"].to_numpy(dtype=np.float64)

    hl_range = high - low
    denominator = np.where(hl_range == 0.0, 1.0, hl_range)
    numerator = (close - low) - (high - close)

    clv = numerator / denominator
    delta = volume * clv

    df["clv"] = clv
    df["delta"] = delta
    return df


class BybitDataLoader:
    """Asynchronous multi-stream downloader and DuckDB cache manager for Bybit V5 Linear."""

    def __init__(
        self,
        db_path: str = DEFAULT_DB_PATH,
        concurrency_limit: int = 5,
        testnet: bool = False,
    ) -> None:
        self.db_path = db_path
        self.concurrency_limit = concurrency_limit
        self.testnet = testnet
        self.base_url = "https://api-testnet.bybit.com" if testnet else BASE_URL
        self.semaphore = asyncio.Semaphore(concurrency_limit)
        
        # Ensure data cache directory exists
        if db_path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
            
        self._init_db()

    def _get_connection(self) -> duckdb.DuckDBPyConnection:
        """Create or return a thread/process safe connection to DuckDB."""
        return duckdb.connect(self.db_path)

    def _init_db(self) -> None:
        """Initialize DuckDB table schema for merged multi-stream market data."""
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS market_data_15m (
                    symbol VARCHAR,
                    timestamp BIGINT,
                    datetime TIMESTAMP,
                    open DOUBLE,
                    high DOUBLE,
                    low DOUBLE,
                    close DOUBLE,
                    volume DOUBLE,
                    turnover DOUBLE,
                    clv DOUBLE,
                    delta DOUBLE,
                    open_interest DOUBLE,
                    funding_rate DOUBLE,
                    PRIMARY KEY (symbol, timestamp)
                )
            """)

    async def _get_with_retry(
        self,
        session: aiohttp.ClientSession,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        max_retries: int = 5,
    ) -> Dict[str, Any]:
        """Execute HTTP GET with semaphore concurrency limit and exponential backoff on rate limits."""
        async with self.semaphore:
            backoff = 1.0
            for attempt in range(max_retries):
                try:
                    async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            if data.get("retCode") == 0:
                                return data
                            elif data.get("retCode") == 10002: # Bybit rate limit
                                logger.warning("Rate limit hit (10002) for %s, backing off %.1fs", url, backoff)
                                await asyncio.sleep(backoff)
                                backoff = min(backoff * 2.0, 16.0)
                                continue
                            else:
                                logger.error("Bybit API error retCode=%s retMsg=%s", data.get("retCode"), data.get("retMsg"))
                                return data
                        elif resp.status == 429:
                            logger.warning("HTTP 429 received for %s, backing off %.1fs", url, backoff)
                            await asyncio.sleep(backoff)
                            backoff = min(backoff * 2.0, 16.0)
                        else:
                            logger.warning("HTTP %s for %s, attempt %d/%d", resp.status, url, attempt + 1, max_retries)
                            await asyncio.sleep(backoff)
                            backoff = min(backoff * 1.5, 8.0)
                except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                    logger.debug("Request error %s for %s, attempt %d/%d", exc, url, attempt + 1, max_retries)
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 1.5, 8.0)
            logger.error("Exceeded max retries for %s params=%s", url, params)
            return {}

    async def fetch_klines_stream(
        self,
        session: aiohttp.ClientSession,
        symbol: str,
        target_start_ms: int,
        target_end_ms: int,
        interval: str = "15",
    ) -> pd.DataFrame:
        """Fetch 15-minute klines backward from target_end_ms to target_start_ms."""
        url = f"{self.base_url}/v5/market/kline"
        all_bars: List[List[Any]] = []
        current_end = target_end_ms

        while True:
            params = {
                "category": "linear",
                "symbol": symbol,
                "interval": interval,
                "limit": 1000,
                "end": current_end,
            }
            res = await self._get_with_retry(session, url, params)
            raw_list = res.get("result", {}).get("list", [])
            if not raw_list:
                break

            all_bars.extend(raw_list)
            earliest_in_page = int(raw_list[-1][0])

            if earliest_in_page <= target_start_ms or len(raw_list) < 1000:
                break

            current_end = earliest_in_page - 1
            # Small yield to event loop
            await asyncio.sleep(0.02)

        if not all_bars:
            return pd.DataFrame(columns=KLINE_COLUMNS)

        df = pd.DataFrame(all_bars, columns=KLINE_COLUMNS)
        df["startTime"] = df["startTime"].astype(np.int64)
        for col in ["open", "high", "low", "close", "volume", "turnover"]:
            df[col] = df[col].astype(np.float64)

        # Drop duplicates, filter range, and sort chronologically
        df = df.drop_duplicates(subset=["startTime"])
        df = df[(df["startTime"] >= target_start_ms) & (df["startTime"] <= target_end_ms)]
        df = df.sort_values("startTime").reset_index(drop=True)
        df = df.rename(columns={"startTime": "timestamp"})

        # Compute CLV and Delta
        df = calculate_clv_and_delta(df)
        return df

    async def fetch_open_interest_stream(
        self,
        session: aiohttp.ClientSession,
        symbol: str,
        target_start_ms: int,
        target_end_ms: int,
        interval_time: str = "15min",
    ) -> pd.DataFrame:
        """Fetch 15-minute Open Interest backwards using cursor and timestamp."""
        url = f"{self.base_url}/v5/market/open-interest"
        all_oi: List[Dict[str, Any]] = []
        cursor: Optional[str] = None
        current_end = target_end_ms

        while True:
            params: Dict[str, Any] = {
                "category": "linear",
                "symbol": symbol,
                "intervalTime": interval_time,
                "limit": 200,
            }
            if cursor:
                params["cursor"] = cursor
            else:
                params["endTime"] = current_end

            res = await self._get_with_retry(session, url, params)
            page_list = res.get("result", {}).get("list", [])
            if not page_list:
                break

            all_oi.extend(page_list)
            earliest_ts = int(page_list[-1]["timestamp"])

            next_cursor = res.get("result", {}).get("nextPageCursor")
            if earliest_ts <= target_start_ms or len(page_list) < 200 or not next_cursor:
                # If cursor is absent but still haven't reached target_start_ms, use endTime fallback
                if earliest_ts > target_start_ms and len(page_list) == 200:
                    current_end = earliest_ts - 1
                    cursor = None
                    await asyncio.sleep(0.02)
                    continue
                break

            cursor = next_cursor
            await asyncio.sleep(0.02)

        if not all_oi:
            return pd.DataFrame(columns=["timestamp", "open_interest"])

        df = pd.DataFrame(all_oi)
        df["timestamp"] = df["timestamp"].astype(np.int64)
        df["open_interest"] = df["openInterest"].astype(np.float64)
        df = df.drop_duplicates(subset=["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)
        return df[["timestamp", "open_interest"]]

    async def fetch_funding_stream(
        self,
        session: aiohttp.ClientSession,
        symbol: str,
        target_start_ms: int,
        target_end_ms: int,
    ) -> pd.DataFrame:
        """Fetch funding rate history backwards to cover target_start_ms."""
        url = f"{self.base_url}/v5/market/funding/history"
        all_funding: List[Dict[str, Any]] = []
        current_end = target_end_ms

        while True:
            params: Dict[str, Any] = {
                "category": "linear",
                "symbol": symbol,
                "limit": 200,
                "endTime": current_end,
            }
            res = await self._get_with_retry(session, url, params)
            page_list = res.get("result", {}).get("list", [])
            if not page_list:
                break

            all_funding.extend(page_list)
            earliest_ts = int(page_list[-1]["fundingRateTimestamp"])

            if earliest_ts <= target_start_ms or len(page_list) < 200:
                break

            current_end = earliest_ts - 1
            await asyncio.sleep(0.02)

        if not all_funding:
            return pd.DataFrame(columns=["timestamp", "funding_rate"])

        df = pd.DataFrame(all_funding)
        df["timestamp"] = df["fundingRateTimestamp"].astype(np.int64)
        df["funding_rate"] = df["fundingRate"].astype(np.float64)
        df = df.drop_duplicates(subset=["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)
        return df[["timestamp", "funding_rate"]]

    async def fetch_and_merge_symbol(
        self,
        session: aiohttp.ClientSession,
        symbol: str,
        days: int = 14,
        end_time_ms: Optional[int] = None,
    ) -> pd.DataFrame:
        """Fetch klines, open interest, and funding rate, merging into a unified 15m dataset."""
        now_ms = end_time_ms if end_time_ms else int(time.time() * 1000)
        target_start_ms = now_ms - (days * 86_400 * 1000)

        # Download all 3 streams concurrently for this symbol
        kline_task = self.fetch_klines_stream(session, symbol, target_start_ms, now_ms)
        oi_task = self.fetch_open_interest_stream(session, symbol, target_start_ms, now_ms)
        funding_task = self.fetch_funding_stream(session, symbol, target_start_ms, now_ms)

        kline_df, oi_df, funding_df = await asyncio.gather(kline_task, oi_task, funding_task)

        if kline_df.empty:
            logger.warning("Kline stream empty for %s", symbol)
            return pd.DataFrame()

        # 1. Merge Open Interest onto the Kline 15m grid
        if not oi_df.empty:
            merged = pd.merge(kline_df, oi_df, on="timestamp", how="left")
            merged["open_interest"] = merged["open_interest"].ffill().bfill()
        else:
            merged = kline_df.copy()
            merged["open_interest"] = 0.0

        # 2. Merge Funding Rate forward-filled onto the 15m grid
        if not funding_df.empty:
            merged = pd.merge_asof(
                merged.sort_values("timestamp"),
                funding_df.sort_values("timestamp"),
                on="timestamp",
                direction="backward",
            )
            merged["funding_rate"] = merged["funding_rate"].bfill().fillna(0.0)
        else:
            merged["funding_rate"] = 0.0

        merged["symbol"] = symbol
        merged["datetime"] = pd.to_datetime(merged["timestamp"], unit="ms", utc=True)

        # Organize final columns
        final_cols = [
            "symbol",
            "timestamp",
            "datetime",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "turnover",
            "clv",
            "delta",
            "open_interest",
            "funding_rate",
        ]
        return merged[final_cols].sort_values("timestamp").reset_index(drop=True)

    def is_cached(self, symbol: str, days: int, end_time_ms: Optional[int] = None) -> bool:
        """Check if sufficient continuous 15m data is cached locally in DuckDB."""
        now_ms = end_time_ms if end_time_ms else int(time.time() * 1000)
        target_start_ms = now_ms - (days * 86_400 * 1000)
        expected_rows = int((days * 24 * 4) * 0.90)  # 90% threshold for fresh/holiday tolerance

        try:
            with self._get_connection() as conn:
                res = conn.execute("""
                    SELECT count(*), max(timestamp)
                    FROM market_data_15m
                    WHERE symbol = ? AND timestamp >= ?
                """, [symbol, target_start_ms]).fetchone()

                if not res or res[0] is None:
                    return False
                count, max_ts = res
                if count >= expected_rows and max_ts is not None:
                    # Check that cache is within 2 hours of requested end
                    if (now_ms - max_ts) <= (2 * 3600 * 1000):
                        return True
        except Exception as exc:
            logger.debug("Cache check error: %s", exc)
        return False

    def get_cached_symbol_data(
        self,
        symbol: str,
        days: int = 14,
        end_time_ms: Optional[int] = None,
    ) -> pd.DataFrame:
        """Retrieve symbol data directly from DuckDB cache."""
        now_ms = end_time_ms if end_time_ms else int(time.time() * 1000)
        target_start_ms = now_ms - (days * 86_400 * 1000)

        with self._get_connection() as conn:
            query = """
                SELECT * FROM market_data_15m
                WHERE symbol = ? AND timestamp >= ? AND timestamp <= ?
                ORDER BY timestamp ASC
            """
            return conn.execute(query, [symbol, target_start_ms, now_ms]).fetchdf()

    def store_market_data(self, df: pd.DataFrame) -> int:
        """Upsert merged multi-stream market data into DuckDB."""
        if df.empty:
            return 0

        with self._get_connection() as conn:
            conn.register("incoming_market_data", df)
            conn.execute("""
                INSERT OR REPLACE INTO market_data_15m
                SELECT * FROM incoming_market_data
            """)
            conn.unregister("incoming_market_data")
        return len(df)

    async def get_symbol_data_async(
        self,
        session: aiohttp.ClientSession,
        symbol: str,
        days: int = 14,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Fetch symbol data using cache-first pattern."""
        if not force_refresh and self.is_cached(symbol, days):
            logger.info("Loading %s directly from local DuckDB cache", symbol)
            return self.get_cached_symbol_data(symbol, days)

        logger.info("Downloading %s fresh from Bybit V5 endpoints (%d days)", symbol, days)
        df = await self.fetch_and_merge_symbol(session, symbol, days=days)
        if not df.empty:
            self.store_market_data(df)
        return df

    async def load_universe_data(
        self,
        symbols: List[str],
        days: int = 14,
        force_refresh: bool = False,
    ) -> Dict[str, pd.DataFrame]:
        """Load multi-stream data for a list of symbols concurrently with rate limiting."""
        results: Dict[str, pd.DataFrame] = {}
        headers = {"User-Agent": "Mozilla/5.0"}
        connector = aiohttp.TCPConnector(limit=self.concurrency_limit * 2)

        async with aiohttp.ClientSession(headers=headers, connector=connector) as session:
            tasks = [
                self.get_symbol_data_async(session, sym, days=days, force_refresh=force_refresh)
                for sym in symbols
            ]
            dfs = await asyncio.gather(*tasks, return_exceptions=True)

            for sym, res in zip(symbols, dfs):
                if isinstance(res, Exception):
                    logger.error("Failed downloading %s: %s", sym, res)
                    results[sym] = pd.DataFrame()
                elif isinstance(res, pd.DataFrame):
                    results[sym] = res

        return results

    def delete_symbols(self, symbols: List[str]) -> int:
        """Delete all cached rows for specified symbols from DuckDB."""
        if not symbols:
            return 0
        with self._get_connection() as conn:
            placeholders = ", ".join(["?"] * len(symbols))
            res = conn.execute(f"SELECT count(*) FROM market_data_15m WHERE symbol IN ({placeholders})", symbols).fetchone()
            count = res[0] if res else 0
            if count > 0:
                conn.execute(f"DELETE FROM market_data_15m WHERE symbol IN ({placeholders})", symbols)
        return count

    def load_universe_data_sync(
        self,
        symbols: List[str],
        days: int = 14,
        force_refresh: bool = False,
    ) -> Dict[str, pd.DataFrame]:
        """Synchronous convenience wrapper around load_universe_data."""
        return asyncio.run(self.load_universe_data(symbols, days=days, force_refresh=force_refresh))

