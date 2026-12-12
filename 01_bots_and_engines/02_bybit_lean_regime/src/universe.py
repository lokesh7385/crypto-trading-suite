"""Universe selection and filtering for Bybit V5 Linear Perpetual markets."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Set
import aiohttp
import pandas as pd
from pybit.unified_trading import HTTP

logger = logging.getLogger(__name__)

EXCLUDED_MAJORS: Set[str] = {"BTCUSDT", "ETHUSDT", "SOLUSDT"}

# Tokenized TradFi, equity, and commodity perpetuals explicitly excluded
TRADFI_EXCLUSIONS: Set[str] = {
    "SOXLUSDT",
    "TSLAUSDT",
    "NVDAUSDT",
    "AAPLUSDT",
    "MSFTUSDT",
    "AMZNUSDT",
    "GOOGLUSDT",
    "METAUSDT",
    "MSTRUSDT",
    "COINUSDT",
    "SPYUSDT",
    "QQQUSDT",
    "CRCLUSDT",
    "XAUUSDT",
    "XAGUSDT",
    "PAXGUSDT",
    "XAUTUSDT",
    "CLUSDT",
    "KORUUSDT",
    "SPCXUSDT",
    "SNDKUSDT",
}

STABLECOIN_BASES: Set[str] = {
    "USDC",
    "USDE",
    "FDUSD",
    "USDD",
    "EUR",
    "BUSD",
    "TUSD",
    "DAI",
    "CUSD",
    "PYUSD",
    "USTC",
    "USDY",
    "USD",
}


def is_stablecoin(symbol: str, quote_coin: str = "USDT") -> bool:
    """Identify stablecoin perpetual contracts."""
    if not symbol.endswith(quote_coin):
        return True
    base = symbol[:-len(quote_coin)].upper()
    if base in STABLECOIN_BASES:
        return True
    # Catch any base containing common stablecoin substrings
    if any(s in base for s in ["USD", "EUR", "DAI"]):
        return True
    return False


class UniverseSelector:
    """Manages tradable linear perpetual contract universe on Bybit V5.
    
    Filters for high-liquidity, high-volatility native crypto mid-cap contracts,
    strictly excluding majors (BTC, ETH, SOL), stablecoin pairs, and tokenized TradFi/commodities.
    """

    def __init__(
        self,
        quote_coin: str = "USDT",
        min_24h_turnover: float = 25_000_000.0,
        min_24h_volatility: float = 0.04,
        testnet: bool = False,
    ) -> None:
        self.quote_coin = quote_coin
        self.min_24h_turnover = min_24h_turnover
        self.min_24h_volatility = min_24h_volatility
        self.testnet = testnet
        self.client = HTTP(testnet=testnet)
        self.base_url = "https://api-testnet.bybit.com" if testnet else "https://api.bybit.com"

    def filter_and_rank_tickers(self, tickers: List[Dict[str, Any]], top_n: int = 30) -> pd.DataFrame:
        """Filter tickers by turnover and volatility, then rank by composite score.
        
        Guarantees top_n clean native crypto perpetuals by prioritizing contracts
        meeting strict $25M turnover and 4% volatility, and backfilling from the next
        best liquid candidates if weekend volume reduces candidate counts.
        """
        clean_tickers: List[Dict[str, Any]] = []

        for t in tickers:
            symbol = t.get("symbol", "")
            if not symbol.endswith(self.quote_coin):
                continue
            if symbol in EXCLUDED_MAJORS or symbol in TRADFI_EXCLUSIONS or is_stablecoin(symbol, self.quote_coin):
                continue

            try:
                turnover = float(t.get("turnover24h", 0.0))
                high = float(t.get("highPrice24h", 0.0))
                low = float(t.get("lowPrice24h", 0.0))
                last_price = float(t.get("lastPrice", 0.0))

                if low <= 0 or high < low:
                    continue

                volatility = (high - low) / low

                clean_tickers.append({
                    "symbol": symbol,
                    "last_price": last_price,
                    "high_price_24h": high,
                    "low_price_24h": low,
                    "turnover_24h": turnover,
                    "volatility_24h": volatility,
                })
            except (ValueError, TypeError):
                continue

        if not clean_tickers:
            logger.warning("No clean crypto tickers found.")
            return pd.DataFrame(columns=[
                "symbol", "last_price", "high_price_24h", "low_price_24h",
                "turnover_24h", "volatility_24h", "rank_turnover", "rank_vol", "composite_score"
            ])

        all_clean_df = pd.DataFrame(clean_tickers)

        # Primary tier: strictly meeting turnover >= 25M and volatility >= 0.04
        primary_tier = all_clean_df[
            (all_clean_df["turnover_24h"] >= self.min_24h_turnover) &
            (all_clean_df["volatility_24h"] >= self.min_24h_volatility)
        ].copy()

        # If primary tier has enough, use it; otherwise augment from top turnover candidates
        if len(primary_tier) >= top_n:
            pool_df = primary_tier
        else:
            # Augment pool with top liquid candidates to guarantee top_n
            remaining = all_clean_df[~all_clean_df["symbol"].isin(primary_tier["symbol"])].copy()
            # Sort remaining by turnover descending
            remaining = remaining.sort_values("turnover_24h", ascending=False)
            needed = top_n - len(primary_tier)
            pool_df = pd.concat([primary_tier, remaining.head(needed)], ignore_index=True)

        # Calculate composite ranking
        pool_df["rank_turnover"] = pool_df["turnover_24h"].rank(pct=True)
        pool_df["rank_vol"] = pool_df["volatility_24h"].rank(pct=True)
        pool_df["composite_score"] = 0.5 * pool_df["rank_turnover"] + 0.5 * pool_df["rank_vol"]

        pool_df = pool_df.sort_values("composite_score", ascending=False).reset_index(drop=True)
        if top_n > 0:
            pool_df = pool_df.head(top_n)

        return pool_df

    def get_midcap_universe_df(self, top_n: int = 30) -> pd.DataFrame:
        """Query Bybit tickers and return ranked clean crypto mid-cap DataFrame."""
        try:
            response = self.client.get_tickers(category="linear")
            if response.get("retCode") == 0:
                tickers = response.get("result", {}).get("list", [])
                return self.filter_and_rank_tickers(tickers, top_n=top_n)
            else:
                logger.error("Failed to query Bybit tickers: %s", response.get("retMsg"))
                return pd.DataFrame()
        except Exception as exc:
            logger.error("Error querying Bybit tickers: %s", exc)
            return pd.DataFrame()

    def get_midcap_universe(self, top_n: int = 30) -> List[str]:
        """Return Top N clean crypto mid-cap symbols as a list."""
        df = self.get_midcap_universe_df(top_n=top_n)
        if df.empty:
            logger.warning("Defaulting to sample native crypto mid-cap symbols.")
            return [
                "ICNTUSDT", "TIAUSDT", "QUSDT", "WLDUSDT", "NEARUSDT",
                "ZECUSDT", "SANDUSDT", "BTWUSDT", "PUMPFUNUSDT", "STRKUSDT",
                "DNAUSDT", "ENAUSDT", "INJUSDT", "SUIUSDT", "1000PEPEUSDT",
                "UNIUSDT", "APTUSDT", "RENDERUSDT", "GALAUSDT", "AVAXUSDT",
                "DOGEUSDT", "OPUSDT", "ARBUSDT", "LINKUSDT", "SEIUSDT",
                "KASUSDT", "LDOUSDT", "FILUSDT", "AAVEUSDT", "FETUSDT"
            ][:top_n]
        return df["symbol"].tolist()

    async def get_midcap_universe_async(self, top_n: int = 30) -> List[str]:
        """Fetch and rank clean mid-cap universe asynchronously via aiohttp."""
        url = f"{self.base_url}/v5/market/tickers?category=linear"
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        if data.get("retCode") == 0:
                            tickers = data.get("result", {}).get("list", [])
                            df = self.filter_and_rank_tickers(tickers, top_n=top_n)
                            return df["symbol"].tolist()
                    logger.error("HTTP error fetching tickers: %s", resp.status)
                    return []
        except Exception as exc:
            logger.error("Async error fetching tickers: %s", exc)
            return []
