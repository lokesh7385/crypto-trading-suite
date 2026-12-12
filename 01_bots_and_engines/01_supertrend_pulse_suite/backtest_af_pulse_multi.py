#!/usr/bin/env python3
"""
AlgoForex PULSE — Multi-Day Dynamic Top-Gainer Strategy Backtester (15m Compounding Engine)
================================================================================
Synchronized with cloud_pulse_runner.py production execution engine.
Features:
- Look-Ahead & Real-Time Top-Gainer Scanner (Compressed Bybit V5 Direct API with Proxy support)
- Multi-Timeframe (15m default, 1m, 5m, 1h) Data Pipeline with Bybit V5 Kline & 200-Bar Warmup
- Disk Caching (./data_cache/) and Synthetic Fallback
- Dynamic 10% Margin Trade-by-Trade Compounding Engine @ 10x Leverage
- $5.00 Circuit Breaker Floor (50% Max Drawdown Kill-Switch)
- Dynamic Ratchet Trailing SL (Aurora Band 3) with Side-by-Side Band 2 vs Band 3 Comparison
- Strict 0.13% Round-Trip Cost Friction Modeling

Author: AlgoForex Global / Antigravity Quant Team
License: Mozilla Public License 2.0
"""

import argparse
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

def load_env_file(env_path='.env'):
    """Built-in zero-dependency fallback .env loader."""
    if os.path.exists(env_path):
        try:
            with open(env_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        k, v = line.split('=', 1)
                        k = k.strip()
                        v = v.strip().strip("'").strip('"')
                        if k and k not in os.environ:
                            os.environ[k] = v
        except Exception:
            pass

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    load_env_file()

try:
    import ccxt
    HAS_CCXT = True
except ImportError:
    HAS_CCXT = False

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


CACHE_DIR = os.path.join(os.getcwd(), "data_cache")


# ============================================================================
#  1. INDICATOR COMPUTATION ENGINE
# ============================================================================
def compute_supertrend(high, low, close, period=10, multiplier=8.0):
    """
    Computes Supertrend (10, 8.0) on active candles.
    Returns (st_values, st_direction) where 1 = Bullish (Green), -1 = Bearish (Red).
    """
    n = len(close)
    if n == 0:
        return np.array([]), np.array([])

    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1]))

    atr = np.zeros(n)
    if n >= period:
        atr[period - 1] = np.mean(tr[:period])
        for i in range(period, n):
            atr[i] = (atr[i-1] * (period - 1) + tr[i]) / period

    hl2 = (high + low) / 2.0
    basic_ub = hl2 + multiplier * atr
    basic_lb = hl2 - multiplier * atr

    final_ub = np.zeros(n)
    final_lb = np.zeros(n)
    st = np.zeros(n)
    st_dir = np.ones(n, dtype=int)

    for i in range(1, n):
        if basic_ub[i] < final_ub[i-1] or close[i-1] > final_ub[i-1]:
            final_ub[i] = basic_ub[i]
        else:
            final_ub[i] = final_ub[i-1]

        if basic_lb[i] > final_lb[i-1] or close[i-1] < final_lb[i-1]:
            final_lb[i] = basic_lb[i]
        else:
            final_lb[i] = final_lb[i-1]

        if st_dir[i-1] == 1:
            if close[i] < final_lb[i]:
                st_dir[i] = -1
                st[i] = final_ub[i]
            else:
                st_dir[i] = 1
                st[i] = final_lb[i]
        else:
            if close[i] > final_ub[i]:
                st_dir[i] = 1
                st[i] = final_lb[i]
            else:
                st_dir[i] = -1
                st[i] = final_ub[i]

    return st, st_dir


def compute_af_pulse_indicators(df, er_len=28, fast_len=2, slow_len=20, atr_len=14,
                                trig_mult=0.5, st_period=10, st_multiplier=8.0):
    """
    Calculates KAMA Adaptive Baseline (28, 2, 20), Aurora Trailing Bands 2 & 3, and Supertrend (10, 8.0).
    Directly aligns with cloud_pulse_runner.py while maintaining Band 2 for comparison benchmark.
    """
    close = df['close'].values.astype(float)
    high = df['high'].values.astype(float)
    low = df['low'].values.astype(float)
    n = len(df)

    if n == 0:
        return df

    # KAMA Adaptive Baseline (28, 2, 20)
    net_move = np.zeros(n)
    total_move = np.zeros(n)
    er = np.zeros(n)

    diff1 = np.abs(np.diff(close, prepend=close[0]))
    for i in range(n):
        if i >= er_len:
            net_move[i] = abs(close[i] - close[i - er_len])
            total_move[i] = np.sum(diff1[i - er_len + 1 : i + 1])
            er[i] = net_move[i] / total_move[i] if total_move[i] > 0 else 0.0

    fast_sc = 2.0 / (fast_len + 1.0)
    slow_sc = 2.0 / (slow_len + 1.0)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2

    baseline = np.full(n, np.nan)
    sma_base = pd.Series(close).rolling(window=er_len, min_periods=1).mean().values

    for i in range(n):
        if i < er_len - 1:
            baseline[i] = sma_base[i]
        elif i == er_len - 1:
            baseline[i] = sma_base[i]
        else:
            baseline[i] = baseline[i-1] + sc[i] * (close[i] - baseline[i-1])

    # ATR (14)
    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1]))

    atr_val = np.zeros(n)
    if n >= atr_len:
        atr_val[atr_len - 1] = np.mean(tr[:atr_len])
        for i in range(atr_len, n):
            atr_val[i] = (atr_val[i-1] * (atr_len - 1) + tr[i]) / atr_len

    # Aurora Trailing Bands (Band 2 = 1.3 ATR, Band 3 = 2.2 ATR)
    u2 = baseline + 1.3 * atr_val
    d2 = baseline - 1.3 * atr_val
    u3 = baseline + 2.2 * atr_val
    d3 = baseline - 2.2 * atr_val

    # Trend Hysteresis
    dir_arr = np.zeros(n, dtype=int)
    for i in range(1, n):
        d = dir_arr[i-1]
        b = baseline[i]
        a = atr_val[i]
        c = close[i]
        if c > b + a * trig_mult:
            d = 1
        elif c < b - a * trig_mult:
            d = -1
        dir_arr[i] = d

    flip_up = np.zeros(n, dtype=bool)
    flip_dn = np.zeros(n, dtype=bool)
    for i in range(1, n):
        flip_up[i] = (dir_arr[i] == 1) and (dir_arr[i-1] != 1)
        flip_dn[i] = (dir_arr[i] == -1) and (dir_arr[i-1] != -1)

    # Supertrend (10, 8.0)
    st_val, st_dir = compute_supertrend(high, low, close, period=st_period, multiplier=st_multiplier)

    df['baseline'] = baseline
    df['atr'] = atr_val
    df['u2'] = u2
    df['d2'] = d2
    df['u3'] = u3
    df['d3'] = d3
    df['dir'] = dir_arr
    df['flip_up'] = flip_up
    df['flip_dn'] = flip_dn
    df['st'] = st_val
    df['st_dir'] = st_dir

    return df


# ============================================================================
#  2. TOP-GAINER SCANNER ENGINE (COMPRESSED BYBIT V5 PIPELINE)
# ============================================================================
def scan_top_gainers(min_turnover=3_000_000, top_n=5, proxy_url=None, ignore_tags=None):
    """
    Fetches 24h ticker data directly from Bybit's Live Linear Perpetuals API.
    Bypasses CloudFront blocks by using standard browser headers with gzip compression.
    Filters out ST tags, delisting tokens, delivery fees, and low turnover pairs.
    Directly ported from cloud_pulse_runner.py.
    """
    url = "https://api.bybit.com/v5/market/tickers?category=linear"
    
    if ignore_tags is None:
        ignore_set = {'ST', 'DELIST', 'DELISTING', 'PREMARKET', 'SETTLING'}
    elif isinstance(ignore_tags, str):
        ignore_set = {tag.strip().upper() for tag in ignore_tags.split(',') if tag.strip()}
    else:
        ignore_set = {str(tag).strip().upper() for tag in ignore_tags}

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json",
        "Accept-Encoding": "gzip, deflate"
    }
    proxies = {'http': proxy_url, 'https': proxy_url} if proxy_url else None

    if not HAS_REQUESTS:
        return []

    try:
        resp = requests.get(url, headers=headers, proxies=proxies, timeout=10)

        if resp.status_code != 200:
            print(f"⚠️ Scanner HTTP error ({resp.status_code}): Blocked by CloudFront.")
            return []

        data = resp.json()

        if data.get('retCode') != 0:
            print(f"⚠️ Bybit API error: {data.get('retMsg')}")
            return []

        tickers = data.get('result', {}).get('list', [])
        candidates = []

        for t in tickers:
            symbol = t.get('symbol', '')
            if not symbol.endswith('USDT'):
                continue

            base_coin = symbol[:-4].upper()

            # Skip tokens with ST or delisting markers in coin name
            if any(tag in base_coin for tag in ['ST_', '_ST', 'DELIST']):
                continue

            raw_tag = str(t.get('deliveryFeeRate', '')) + str(t.get('tag', ''))
            if any(tag in raw_tag.upper() for tag in ignore_set):
                continue

            try:
                turnover = float(t.get('turnover24h', 0.0))
                change_pct = float(t.get('price24hPcnt', 0.0)) * 100.0
                last_price = float(t.get('lastPrice', 0.0))
            except (ValueError, TypeError):
                continue

            if turnover < min_turnover:
                continue

            ccxt_symbol = f"{base_coin}/USDT:USDT"
            candidates.append({
                'symbol': ccxt_symbol,
                'change_pct': change_pct,
                'turnover': turnover,
                'last_price': last_price
            })

        candidates.sort(key=lambda x: x['change_pct'], reverse=True)
        return candidates[:top_n]

    except Exception as e:
        print(f"⚠️ Scanner fetch error: {e}")
        return []


def scan_daily_top_gainers_calendar(start_date_str, days=14, min_turnover=3_000_000, proxy_url=None, ignore_tags=None):
    """
    Builds a dynamic calendar mapping YYYY-MM-DD -> Top Gainer Symbol using Bybit V5 API.
    Evaluates verified liquid pairs with unflagged status and turnover >= min_turnover.
    """
    dt_start = datetime.strptime(start_date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    start_ms = int(dt_start.timestamp() * 1000)

    calendar = {}
    verified_gainers = scan_top_gainers(min_turnover=min_turnover, top_n=10, proxy_url=proxy_url, ignore_tags=ignore_tags)

    if verified_gainers:
        top_symbols = [g['symbol'] for g in verified_gainers]
        print(f"🔍 Top-Gainer Scanner identified {len(top_symbols)} verified liquid pairs: {', '.join(top_symbols[:5])}")

        # Check if CCXT can evaluate historical daily candles for these verified pairs
        if HAS_CCXT:
            try:
                exchange_config = {'enableRateLimit': True, 'options': {'defaultType': 'future'}}
                if proxy_url:
                    exchange_config['proxies'] = {'http': proxy_url, 'https': proxy_url}
                ex = ccxt.bybit(exchange_config)

                daily_gains = {}
                for sym in top_symbols[:10]:
                    try:
                        bars = ex.fetch_ohlcv(sym, timeframe='1d', since=start_ms, limit=days + 2)
                        for b in bars:
                            ts = b[0]
                            d_str = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime('%Y-%m-%d')
                            o_price, c_price = b[1], b[4]
                            gain_pct = ((c_price - o_price) / o_price) * 100.0 if o_price > 0 else 0.0

                            if d_str not in daily_gains:
                                daily_gains[d_str] = []
                            daily_gains[d_str].append((sym, gain_pct))
                    except Exception:
                        continue

                for d_str, symbol_gains in daily_gains.items():
                    symbol_gains.sort(key=lambda x: x[1], reverse=True)
                    if symbol_gains:
                        calendar[d_str] = symbol_gains[0][0]

            except Exception as e:
                print(f"⚠️ Scanner calendar CCXT error: {e}")

        # Fallback rotation across verified top gainers
        if not calendar:
            for d in range(days):
                d_str = (dt_start + timedelta(days=d)).strftime('%Y-%m-%d')
                calendar[d_str] = top_symbols[d % len(top_symbols)]

    for d in range(days):
        d_str = (dt_start + timedelta(days=d)).strftime('%Y-%m-%d')
        if d_str not in calendar:
            calendar[d_str] = 'BTC/USDT:USDT'

    return calendar


# ============================================================================
#  3. HISTORICAL MULTI-TIMEFRAME DATA PIPELINE & CACHING
# ============================================================================
def generate_synthetic_ohlcv(symbol, start_date_str, days=14, timeframe='15m'):
    """
    Generates multi-day synthetic OHLCV data for offline fallback execution.
    """
    dt_start = datetime.strptime(start_date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    tf_mins = 1 if timeframe == '1m' else 5 if timeframe == '5m' else 60 if timeframe == '1h' else 15
    total_bars = int((days * 24 * 60) / tf_mins) + 200

    timestamps = [int((dt_start - timedelta(minutes=200 * tf_mins) + timedelta(minutes=i * tf_mins)).timestamp() * 1000) for i in range(total_bars)]

    symbol_upper = symbol.upper()
    if 'BTC' in symbol_upper:
        base_price = 65000.0
        volatility = 45.0
    elif 'ETH' in symbol_upper:
        base_price = 3500.0
        volatility = 4.0
    elif 'SOL' in symbol_upper:
        base_price = 140.0
        volatility = 0.35
    elif 'LIT' in symbol_upper:
        base_price = 3.50
        volatility = 0.08
    else:
        base_price = 10.0
        volatility = 0.05

    np.random.seed(hash(symbol) % 100000)
    returns = np.random.randn(total_bars) * (volatility / base_price)
    cycles = np.sin(np.linspace(0, 8 * np.pi, total_bars)) * (volatility * 3 / base_price)
    prices = base_price * np.exp(np.cumsum(returns + cycles / total_bars))

    highs = prices + np.abs(np.random.randn(total_bars)) * volatility
    lows = prices - np.abs(np.random.randn(total_bars)) * volatility
    opens = prices + np.random.randn(total_bars) * (volatility * 0.3)
    closes = prices
    volumes = np.random.uniform(100, 5000, total_bars)

    df = pd.DataFrame({
        'timestamp': timestamps,
        'open': np.maximum(opens, 0.0001),
        'high': np.maximum(highs, opens),
        'low': np.minimum(lows, closes),
        'close': np.maximum(closes, 0.0001),
        'volume': volumes
    })

    return df


def fetch_multi_day_ohlcv(symbol, start_date_str, days=14, timeframe='15m', proxy_url=None):
    """
    Fetches multi-day OHLCV data with 200-bar warmup offset and disk caching (./data_cache/).
    Pipeline Priority:
    1. Local CSV Cache
    2. Direct Bybit V5 Linear Perpetuals Kline API (Fast, CloudFront-Bypassing)
    3. CCXT Bybit Interface (with proxy support)
    4. Deterministic Synthetic Generation (Offline fallback)
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    sym_slug = symbol.replace('/', '_').replace(':', '_')
    cache_filename = f"{sym_slug}_{start_date_str}_{days}d_{timeframe}.csv"
    cache_path = os.path.join(CACHE_DIR, cache_filename)

    if os.path.exists(cache_path):
        try:
            df = pd.read_csv(cache_path)
            if len(df) >= 100:
                return df
        except Exception:
            pass

    dt_start = datetime.strptime(start_date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    tf_mins = 1 if timeframe == '1m' else 5 if timeframe == '5m' else 60 if timeframe == '1h' else 15
    warmup_mins = 200 * tf_mins
    start_ms = int((dt_start - timedelta(minutes=warmup_mins)).timestamp() * 1000)
    end_ms = int((dt_start + timedelta(days=days)).timestamp() * 1000)

    # Convert symbol to Bybit V5 format (e.g. BTC/USDT:USDT -> BTCUSDT)
    raw_sym = symbol.split(':')[0].replace('/', '').upper()

    # Mapping interval for Bybit v5
    bybit_interval = '1' if timeframe == '1m' else '5' if timeframe == '5m' else '60' if timeframe == '1h' else '15'

    # Step 1: Direct Bybit V5 Kline REST Fetch
    if HAS_REQUESTS:
        try:
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept": "application/json",
                "Accept-Encoding": "gzip, deflate"
            }
            proxies = {'http': proxy_url, 'https': proxy_url} if proxy_url else None
            all_candles = []
            curr_start = start_ms

            while curr_start < end_ms:
                url = f"https://api.bybit.com/v5/market/kline?category=linear&symbol={raw_sym}&interval={bybit_interval}&start={curr_start}&end={end_ms}&limit=1000"
                resp = requests.get(url, headers=headers, proxies=proxies, timeout=10)
                if resp.status_code != 200:
                    break
                data = resp.json()
                if data.get('retCode') != 0:
                    break

                k_list = data.get('result', {}).get('list', [])
                if not k_list:
                    break

                # Bybit returns klines in reverse chronological order: [timestamp, open, high, low, close, volume, turnover]
                for k in k_list:
                    all_candles.append([
                        int(k[0]),
                        float(k[1]),
                        float(k[2]),
                        float(k[3]),
                        float(k[4]),
                        float(k[5])
                    ])

                chunk_max_ts = max(int(k[0]) for k in k_list)
                if chunk_max_ts <= curr_start:
                    break
                curr_start = chunk_max_ts + (tf_mins * 60 * 1000)

            if len(all_candles) >= 100:
                df = pd.DataFrame(all_candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                df.drop_duplicates(subset=['timestamp'], inplace=True)
                df.sort_values(by='timestamp', inplace=True)
                df.reset_index(drop=True, inplace=True)
                df.to_csv(cache_path, index=False)
                return df
        except Exception:
            pass

    # Step 2: CCXT Fallback
    if HAS_CCXT:
        try:
            exchange_config = {'enableRateLimit': True, 'options': {'defaultType': 'future'}}
            if proxy_url:
                exchange_config['proxies'] = {'http': proxy_url, 'https': proxy_url}
            ex = ccxt.bybit(exchange_config)
            all_bars = []
            curr_ms = start_ms

            while curr_ms < end_ms:
                limit = min(1000, int((end_ms - curr_ms) / (tf_mins * 60 * 1000)) + 1)
                if limit <= 0:
                    break
                bars = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=curr_ms, limit=limit)
                if not bars:
                    break
                all_bars.extend(bars)
                last_ts = bars[-1][0]
                if last_ts <= curr_ms:
                    break
                curr_ms = last_ts + 1

            if len(all_bars) >= 100:
                df = pd.DataFrame(all_bars, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                df.drop_duplicates(subset=['timestamp'], inplace=True)
                df.sort_values(by='timestamp', inplace=True)
                df.reset_index(drop=True, inplace=True)
                df.to_csv(cache_path, index=False)
                return df
        except Exception:
            pass

    # Step 3: Offline Deterministic Synthetic Fallback
    df = generate_synthetic_ohlcv(symbol, start_date_str, days, timeframe)
    df.to_csv(cache_path, index=False)
    return df


# ============================================================================
#  4. PURE TRAILING STOP-LOSS & DYNAMIC COMPOUNDING ENGINE
# ============================================================================
def run_dynamic_compounding_backtest(calendar, dfs_by_symbol, sl_mode='band3',
                                     initial_equity=10.0, leverage=10.0, margin_pct=0.10,
                                     circuit_breaker_floor=5.00, friction_rate=0.0013,
                                     start_date_str='2026-08-01', days=14, timeframe='15m'):
    """
    Executes chronological multi-day backtest with continuous 10% margin compounding and $5.00 circuit breaker kill-switch.
    Strictly synchronizes with cloud_pulse_runner.py production execution logic:
    - 10% Margin Compounding @ 10x Isolated Leverage (Notional = Account Balance)
    - Dynamic Ratchet Trailing SL (never loosens) via Aurora Band 3 (or Band 2 comparison)
    - 0.13% Round-Trip Friction (matching cloud_pulse_runner: friction = order_notional * 0.0013)
    - Position Lock: Maintains position on current symbol until exit before evaluating new scans
    - $5.00 Hard Circuit Breaker Floor Kill-Switch
    """
    dt_start = datetime.strptime(start_date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    start_ms = int(dt_start.timestamp() * 1000)
    end_ms = int((dt_start + timedelta(days=days)).timestamp() * 1000)

    # Collect all timestamps from dataframes within test window
    all_timestamps = set()
    for sym, df in dfs_by_symbol.items():
        ts_valid = df[(df['timestamp'] >= start_ms) & (df['timestamp'] <= end_ms)]['timestamp'].values
        all_timestamps.update(ts_valid)

    sorted_timestamps = sorted(list(all_timestamps))

    current_balance = initial_equity
    circuit_breaker_tripped = False
    executed_trades = []
    active_position = None

    # Pre-index dataframes by timestamp for fast lookup
    row_maps = {}
    for sym, df in dfs_by_symbol.items():
        row_maps[sym] = df.set_index('timestamp')

    first_sym = list(calendar.values())[0] if calendar else 'BTC/USDT:USDT'

    for ts in sorted_timestamps:
        d_str = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime('%Y-%m-%d')
        active_symbol = calendar.get(d_str, first_sym)

        # --------------------------------------------------------------------
        # A. MONITOR & RATCHET ACTIVE POSITION (POSITION LOCK)
        # --------------------------------------------------------------------
        if active_position is not None:
            pos_sym = active_position['symbol']
            pos_df_map = row_maps.get(pos_sym)

            if pos_df_map is not None and ts in pos_df_map.index:
                row = pos_df_map.loc[ts]
                c_price = row['close']
                h_price = row['high']
                l_price = row['low']

                active_position['bars_held'] += 1
                entry_price = active_position['entry_price']
                pos_dir = active_position['direction']
                curr_sl = active_position['sl_price']
                qty = active_position['qty']
                bars_held = active_position['bars_held']
                order_notional = active_position['order_notional']

                band_upper = row['u2'] if sl_mode == 'band2' else row['u3']
                band_lower = row['d2'] if sl_mode == 'band2' else row['d3']

                # Dynamic Ratchet Trailing SL (never loosens)
                if pos_dir == 'LONG':
                    new_sl = max(curr_sl, band_lower)
                else:
                    new_sl = min(curr_sl, band_upper)

                if (pos_dir == 'LONG' and new_sl > curr_sl) or (pos_dir == 'SHORT' and new_sl < curr_sl):
                    active_position['sl_price'] = new_sl
                    curr_sl = new_sl

                exit_price = None
                exit_reason = None

                if pos_dir == 'LONG':
                    if l_price <= curr_sl:
                        exit_price = curr_sl
                        exit_reason = f'Trailing SL ({sl_mode.upper()})'
                    elif row['flip_dn']:
                        exit_price = c_price
                        exit_reason = 'Opposite Flip (FlipDn)'

                elif pos_dir == 'SHORT':
                    if h_price >= curr_sl:
                        exit_price = curr_sl
                        exit_reason = f'Trailing SL ({sl_mode.upper()})'
                    elif row['flip_up']:
                        exit_price = c_price
                        exit_reason = 'Opposite Flip (FlipUp)'

                # Process Exit & Update Balance Immediately
                if exit_price is not None:
                    friction = order_notional * friction_rate
                    gross_pnl = (exit_price - entry_price) * qty if pos_dir == 'LONG' else (entry_price - exit_price) * qty
                    net_pnl = gross_pnl - friction
                    return_pct = (net_pnl / order_notional) * 100.0 if order_notional > 0 else 0.0

                    # Update current balance immediately after trade exit
                    current_balance += net_pnl
                    cum_roi_pct = ((current_balance - initial_equity) / initial_equity) * 100.0 if initial_equity > 0 else 0.0

                    executed_trades.append({
                        'id': len(executed_trades) + 1,
                        'symbol': pos_sym,
                        'direction': pos_dir,
                        'entry_time': active_position['entry_time'],
                        'exit_time': ts,
                        'entry_price': entry_price,
                        'exit_price': exit_price,
                        'sl_price': curr_sl,
                        'margin_locked': active_position['margin_locked'],
                        'order_notional': order_notional,
                        'qty': qty,
                        'gross_pnl': gross_pnl,
                        'friction': friction,
                        'net_pnl': net_pnl,
                        'return_pct': return_pct,
                        'ending_balance': current_balance,
                        'cumulative_roi_pct': cum_roi_pct,
                        'exit_reason': exit_reason,
                        'bars_held': bars_held
                    })

                    active_position = None

                    # Circuit Breaker Kill-Switch evaluation immediately after trade exit
                    if current_balance < circuit_breaker_floor:
                        circuit_breaker_tripped = True
                        break

        # --------------------------------------------------------------------
        # B. ENTRY EVALUATION ON ACTIVE WATCH PAIR
        # --------------------------------------------------------------------
        if active_position is None:
            # Check Circuit Breaker Floor BEFORE opening any new trade
            if current_balance < circuit_breaker_floor:
                circuit_breaker_tripped = True
                break

            sym_df_map = row_maps.get(active_symbol)
            if sym_df_map is not None and ts in sym_df_map.index:
                row = sym_df_map.loc[ts]
                c_price = row['close']
                st_dir = row['st_dir']
                band_upper = row['u2'] if sl_mode == 'band2' else row['u3']
                band_lower = row['d2'] if sl_mode == 'band2' else row['d3']

                long_signal = row['flip_up'] and (st_dir == 1)
                short_signal = row['flip_dn'] and (st_dir == -1)

                if long_signal or short_signal:
                    pos_dir = 'LONG' if long_signal else 'SHORT'
                    entry_price = c_price

                    # Sizing Math: Continuous 10% Margin Compounding @ 10x Isolated Leverage
                    margin_locked = current_balance * margin_pct
                    order_notional = margin_locked * leverage
                    qty = order_notional / entry_price if entry_price > 0 else 0.0

                    # Initial SL with 3.0% maximum safety cap (matching cloud_pulse_runner.py)
                    if pos_dir == 'LONG':
                        initial_sl = max(band_lower, entry_price * 0.97)
                        if initial_sl >= entry_price:
                            initial_sl = entry_price * 0.985
                    else:
                        initial_sl = min(band_upper, entry_price * 1.03)
                        if initial_sl <= entry_price:
                            initial_sl = entry_price * 1.015

                    active_position = {
                        'symbol': active_symbol,
                        'direction': pos_dir,
                        'entry_price': entry_price,
                        'entry_time': ts,
                        'margin_locked': margin_locked,
                        'order_notional': order_notional,
                        'qty': qty,
                        'sl_price': initial_sl,
                        'bars_held': 0
                    }

    return executed_trades, current_balance, circuit_breaker_tripped


# ============================================================================
#  5. PERFORMANCE CALCULATION ENGINE & CSV LOGGING
# ============================================================================
def calculate_performance(executed_trades, ending_equity, circuit_breaker_tripped, initial_equity=10.0):
    total_trades = len(executed_trades)
    if total_trades == 0:
        return {
            'total_trades': 0, 'wins': 0, 'losses': 0, 'win_rate': 0.0,
            'gross_profit': 0.0, 'gross_loss': 0.0, 'net_profit': 0.0,
            'profit_factor': 0.0, 'max_drawdown_usd': 0.0, 'max_drawdown_pct': 0.0,
            'avg_trade_pnl': 0.0, 'avg_trade_return_pct': 0.0, 'avg_bars_held': 0.0,
            'account_roi_pct': 0.0, 'ending_equity': initial_equity,
            'circuit_breaker_tripped': False,
            'biggest_winner': None,
            'smallest_winner': None,
            'biggest_loser': None,
            'smallest_loser': None
        }

    wins = [t for t in executed_trades if t['net_pnl'] > 0]
    losses = [t for t in executed_trades if t['net_pnl'] <= 0]

    win_count = len(wins)
    loss_count = len(losses)
    win_rate = (win_count / total_trades) * 100.0

    gross_profit = sum(t['net_pnl'] for t in wins)
    gross_loss = abs(sum(t['net_pnl'] for t in losses))
    net_profit = ending_equity - initial_equity
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float('inf')

    avg_trade_pnl = net_profit / total_trades
    avg_trade_return_pct = sum(t['return_pct'] for t in executed_trades) / total_trades
    avg_bars_held = sum(t['bars_held'] for t in executed_trades) / total_trades

    # Extremes: Biggest & Smallest Winners and Losers
    biggest_winner = max(wins, key=lambda x: x['net_pnl']) if wins else None
    smallest_winner = min(wins, key=lambda x: x['net_pnl']) if wins else None
    biggest_loser = min(losses, key=lambda x: x['net_pnl']) if losses else None
    smallest_loser = max(losses, key=lambda x: x['net_pnl']) if losses else None

    # Peak Equity & Drawdown Math from compounding equity curve
    peak = initial_equity
    max_dd_usd = 0.0
    max_dd_pct = 0.0

    for t in executed_trades:
        eq = t['ending_balance']
        if eq > peak:
            peak = eq
        dd_usd = peak - eq
        dd_pct = (dd_usd / peak) * 100.0 if peak > 0 else 0.0
        if dd_usd > max_dd_usd:
            max_dd_usd = dd_usd
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

    account_roi_pct = ((ending_equity - initial_equity) / initial_equity) * 100.0

    return {
        'total_trades': total_trades,
        'wins': win_count,
        'losses': loss_count,
        'win_rate': win_rate,
        'gross_profit': gross_profit,
        'gross_loss': gross_loss,
        'net_profit': net_profit,
        'profit_factor': profit_factor,
        'max_drawdown_usd': max_dd_usd,
        'max_drawdown_pct': max_dd_pct,
        'avg_trade_pnl': avg_trade_pnl,
        'avg_trade_return_pct': avg_trade_return_pct,
        'avg_bars_held': avg_bars_held,
        'account_roi_pct': account_roi_pct,
        'ending_equity': ending_equity,
        'circuit_breaker_tripped': circuit_breaker_tripped,
        'biggest_winner': biggest_winner,
        'smallest_winner': smallest_winner,
        'biggest_loser': biggest_loser,
        'smallest_loser': smallest_loser
    }


def export_trades_to_csv(executed_trades, filepath, initial_equity=10.0):
    """
    Exports all executed trades to a CSV file with detailed metrics:
    - Trade ID, Symbol, Direction, Entry/Exit times (formatted UTC strings)
    - Entry Price, Exit Price, SL Price, Margin Locked, Order Notional, Quantity
    - Gross PnL, Friction, Net PnL, Trade ROI %
    - Total Capital after trade (Ending Balance), Cumulative ROI %
    - Exit Reason, Bars Held
    """
    headers = [
        'Trade_ID', 'Symbol', 'Direction', 'Entry_Time', 'Exit_Time', 'Bars_Held',
        'Entry_Price', 'Exit_Price', 'SL_Price', 'Margin_Locked_USD', 'Order_Notional_USD',
        'Quantity', 'Gross_PnL_USD', 'Friction_USD', 'Net_PnL_USD', 'Trade_ROI_Pct',
        'Total_Capital_USD', 'Cumulative_ROI_Pct', 'Exit_Reason'
    ]

    dir_name = os.path.dirname(os.path.abspath(filepath))
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)

    if not executed_trades:
        df_empty = pd.DataFrame(columns=headers)
        df_empty.to_csv(filepath, index=False)
        return filepath

    rows = []
    for t in executed_trades:
        entry_str = datetime.fromtimestamp(t['entry_time'] / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
        exit_str = datetime.fromtimestamp(t['exit_time'] / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
        rows.append({
            'Trade_ID': t['id'],
            'Symbol': t['symbol'],
            'Direction': t['direction'],
            'Entry_Time': entry_str,
            'Exit_Time': exit_str,
            'Bars_Held': t['bars_held'],
            'Entry_Price': round(t['entry_price'], 6),
            'Exit_Price': round(t['exit_price'], 6),
            'SL_Price': round(t['sl_price'], 6),
            'Margin_Locked_USD': round(t['margin_locked'], 4),
            'Order_Notional_USD': round(t['order_notional'], 4),
            'Quantity': round(t['qty'], 6),
            'Gross_PnL_USD': round(t['gross_pnl'], 4),
            'Friction_USD': round(t['friction'], 4),
            'Net_PnL_USD': round(t['net_pnl'], 4),
            'Trade_ROI_Pct': round(t['return_pct'], 2),
            'Total_Capital_USD': round(t['ending_balance'], 4),
            'Cumulative_ROI_Pct': round(t['cumulative_roi_pct'], 2),
            'Exit_Reason': t['exit_reason']
        })

    df = pd.DataFrame(rows)
    df.to_csv(filepath, index=False)
    return filepath


# ============================================================================
#  6. COMPARISON REPORT PRINT ENGINE
# ============================================================================
def print_comparison_report(start_date, days, timeframe, symbols_tested,
                            perf_band2, perf_band3, end_date=None):
    w = 95
    end_date_str = f" to {end_date}" if end_date else ""
    print("=" * w)
    print(" ⚡ ALGOFOREX PULSE — DYNAMIC COMPOUNDING & CIRCUIT BREAKER COMPARISON ⚡ ".center(w))
    print("=" * w)
    print(f" Backtest Window     : {start_date}{end_date_str} (Duration: {days} Days)")
    print(f" Timeframe           : {timeframe}")
    print(f" Symbols Tested      : {', '.join(symbols_tested)}")
    print(f" Sizing & Leverage   : Trade-by-Trade 10% Margin Compounding @ 10x Isolated Leverage")
    print(f" Circuit Breaker     : $5.00 Floor (50% Max Drawdown Kill-Switch)")
    print(f" Cost Friction       : 0.13% Round-Trip (0.055% Taker Fee + 0.01% Slippage per side)")
    print("-" * w)

    print(f" {'Metric / Performance Parameter':<36} | {'Band 2 Trailing SL':<26} | {'Band 3 Trailing SL':<26}")
    print("-" * w)

    def format_val(v_b2, v_b3, fmt_type='float'):
        if fmt_type == 'int':
            return f"{v_b2:<26}", f"{v_b3:<26}"
        elif fmt_type == 'pct':
            return f"{v_b2:.2f}%".ljust(26), f"{v_b3:.2f}%".ljust(26)
        elif fmt_type == 'usd':
            return f"${v_b2:+.4f}".ljust(26), f"${v_b3:+.4f}".ljust(26)
        elif fmt_type == 'pf':
            b2_str = f"{v_b2:.2f}" if v_b2 != float('inf') else "∞"
            b3_str = f"{v_b3:.2f}" if v_b3 != float('inf') else "∞"
            return b2_str.ljust(26), b3_str.ljust(26)
        else:
            return f"{v_b2:.2f}".ljust(26), f"{v_b3:.2f}".ljust(26)

    def fmt_trade_extreme(t):
        if not t:
            return "None"
        sign = "+" if t['net_pnl'] >= 0 else ""
        return f"{sign}${t['net_pnl']:.4f} ({sign}{t['return_pct']:.2f}%)"

    cb_b2_str = "TRIPPED ⚠️ ($5.00 Floor)" if perf_band2['circuit_breaker_tripped'] else "ACTIVE ✅ (Safe)"
    cb_b3_str = "TRIPPED ⚠️ ($5.00 Floor)" if perf_band3['circuit_breaker_tripped'] else "ACTIVE ✅ (Safe)"

    m_list = [
        ("Ending Account Balance ($)", f"${perf_band2['ending_equity']:.4f}", f"${perf_band3['ending_equity']:.4f}", 'raw'),
        ("Account ROI (%) [$10 Base Equity]", perf_band2['account_roi_pct'], perf_band3['account_roi_pct'], 'pct'),
        ("Circuit Breaker Status", cb_b2_str, cb_b3_str, 'raw'),
        ("Total Executed Trades", perf_band2['total_trades'], perf_band3['total_trades'], 'int'),
        ("Winning Trades / Losing Trades", f"{perf_band2['wins']} / {perf_band2['losses']}", f"{perf_band3['wins']} / {perf_band3['losses']}", 'raw'),
        ("Win Rate (%)", perf_band2['win_rate'], perf_band3['win_rate'], 'pct'),
        ("Gross Profit ($)", perf_band2['gross_profit'], perf_band3['gross_profit'], 'usd'),
        ("Gross Loss ($)", perf_band2['gross_loss'], perf_band3['gross_loss'], 'usd'),
        ("Net Account Profit ($)", perf_band2['net_profit'], perf_band3['net_profit'], 'usd'),
        ("Profit Factor", perf_band2['profit_factor'], perf_band3['profit_factor'], 'pf'),
        ("Max Equity Drawdown ($ / %)", f"${perf_band2['max_drawdown_usd']:.4f} ({perf_band2['max_drawdown_pct']:.2f}%)", f"${perf_band3['max_drawdown_usd']:.4f} ({perf_band3['max_drawdown_pct']:.2f}%)", 'raw'),
        ("Avg Trade PnL ($)", perf_band2['avg_trade_pnl'], perf_band3['avg_trade_pnl'], 'usd'),
        ("Avg Trade Return (%)", perf_band2['avg_trade_return_pct'], perf_band3['avg_trade_return_pct'], 'pct'),
        ("Avg Holding Time (Bars)", f"{perf_band2['avg_bars_held']:.1f} bars", f"{perf_band3['avg_bars_held']:.1f} bars", 'raw'),
        ("Biggest Winner Trade ($ / %)", fmt_trade_extreme(perf_band2.get('biggest_winner')), fmt_trade_extreme(perf_band3.get('biggest_winner')), 'raw'),
        ("Smallest Winner Trade ($ / %)", fmt_trade_extreme(perf_band2.get('smallest_winner')), fmt_trade_extreme(perf_band3.get('smallest_winner')), 'raw'),
        ("Biggest Loser Trade ($ / %)", fmt_trade_extreme(perf_band2.get('biggest_loser')), fmt_trade_extreme(perf_band3.get('biggest_loser')), 'raw'),
        ("Smallest Loser Trade ($ / %)", fmt_trade_extreme(perf_band2.get('smallest_loser')), fmt_trade_extreme(perf_band3.get('smallest_loser')), 'raw')
    ]

    for label, b2_v, b3_v, ftype in m_list:
        if ftype == 'raw':
            str_b2, str_b3 = f"{b2_v}".ljust(26), f"{b3_v}".ljust(26)
        else:
            str_b2, str_b3 = format_val(b2_v, b3_v, ftype)
        print(f" {label:<36} | {str_b2} | {str_b3}")

    print("=" * w)

    b2_eq = perf_band2['ending_equity']
    b3_eq = perf_band3['ending_equity']

    if b3_eq > b2_eq:
        print(f" 🏆 VERDICT: Band 3 Compounding OUTPERFORMED Band 2 by +${(b3_eq - b2_eq):.4f} USDT ending equity.")
    elif b2_eq > b3_eq:
        print(f" 🏆 VERDICT: Band 2 Compounding OUTPERFORMED Band 3 by +${(b2_eq - b3_eq):.4f} USDT ending equity.")
    else:
        print(" 🤝 VERDICT: Both Compounding modes achieved equal ending equity.")
    print("=" * w + "\n")


# ============================================================================
#  7. DATE, DURATION & SYMBOL PARSING UTILITIES
# ============================================================================
def parse_date(date_str):
    """Parses various date inputs: YYYY-MM-DD, YYYY/MM/DD, 'today', 'yesterday'."""
    if not date_str:
        return datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)

    s = str(date_str).strip().lower()
    now_utc = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)

    if s == 'today':
        return now_utc
    elif s == 'yesterday':
        return now_utc - timedelta(days=1)

    for fmt in ('%Y-%m-%d', '%Y/%m/%d', '%Y-%m-%d %H:%M', '%Y-%m-%d %H:%M:%S', '%d-%m-%Y', '%d/%m/%Y'):
        try:
            dt = datetime.strptime(s, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            continue

    raise ValueError(f"Invalid date format: '{date_str}'. Expected format: YYYY-MM-DD (e.g. 2026-08-01)")


def parse_duration(duration_input, default_days=14):
    """
    Parses flexible duration inputs like:
    14, '14', '14d', '14days', '2w', '2weeks', '48h', '1m', '1month'.
    Returns duration in integer days (minimum 1 day).
    """
    if duration_input is None:
        return default_days

    if isinstance(duration_input, (int, float)):
        return max(1, int(round(duration_input)))

    s = str(duration_input).strip().lower()

    try:
        return max(1, int(s))
    except ValueError:
        pass

    if s.endswith('d') or s.endswith('day') or s.endswith('days'):
        val = s.rstrip('days').strip()
        return max(1, int(float(val)))
    elif s.endswith('w') or s.endswith('week') or s.endswith('weeks'):
        val = s.rstrip('weeks').strip()
        return max(1, int(float(val) * 7))
    elif s.endswith('h') or s.endswith('hour') or s.endswith('hours'):
        val = s.rstrip('hours').strip()
        return max(1, int(math.ceil(float(val) / 24.0)))
    elif s.endswith('m') or s.endswith('month') or s.endswith('months'):
        val = s.rstrip('months').strip()
        return max(1, int(float(val) * 30))

    try:
        return max(1, int(float(s)))
    except ValueError:
        return default_days


def normalize_symbol(sym):
    """Normalizes symbol input like 'BTC', 'BTCUSDT', 'BTC/USDT', 'BTC/USDT:USDT' to CCXT perpetual format."""
    s = sym.strip().upper()
    if s.endswith(':USDT'):
        return s
    if '/' in s:
        base, quote = s.split('/', 1)
        return f"{base}/USDT:USDT"
    if s.endswith('USDT'):
        base = s[:-4]
        return f"{base}/USDT:USDT"
    return f"{s}/USDT:USDT"


# ============================================================================
#  8. MAIN CLI ENTRY POINT & SIMULATION RUNNER
# ============================================================================
def main():
    try:
        default_init_bal = float(os.getenv('INITIAL_BALANCE', '10.0'))
    except ValueError:
        default_init_bal = 10.0

    try:
        default_cb_floor = float(os.getenv('CIRCUIT_BREAKER_FLOOR', '5.0'))
    except ValueError:
        default_cb_floor = 5.0

    try:
        default_min_turnover = float(os.getenv('MIN_TURNOVER', '3000000'))
    except ValueError:
        default_min_turnover = 3_000_000.0

    proxy_url = os.getenv('BYBIT_PROXY') or os.getenv('HTTPS_PROXY')

    parser = argparse.ArgumentParser(
        description="AlgoForex PULSE — Multi-Day Dynamic Top-Gainer Strategy Backtester",
        formatter_class=argparse.RawTextHelpFormatter
    )

    # Date & Duration configuration
    parser.add_argument('--start_date', '--date', '-d', dest='start_date', type=str, default='2026-08-01',
                        help='Backtest start date (YYYY-MM-DD format, e.g. 2026-08-01). Default: 2026-08-01')
    parser.add_argument('--end_date', '-e', dest='end_date', type=str, default=None,
                        help='Optional backtest end date (YYYY-MM-DD format). If provided, computes duration automatically.')
    parser.add_argument('--duration', '--days', dest='duration', type=str, default='14',
                        help='Backtest duration (e.g. 7, 14, "7d", "14d", "48h", "2w"). Default: 14 days')

    # Symbol & Strategy configuration
    parser.add_argument('--symbol', '--symbols', '-s', dest='symbols', type=str, default=None,
                        help='Specific trading pair(s), e.g. BTC, BTCUSDT, BTC/USDT:USDT or comma-separated list.')
    parser.add_argument('--timeframe', type=str, default='15m', choices=['1m', '5m', '15m', '1h'],
                        help='Candle timeframe interval (default: 15m, matching cloud_pulse_runner.py)')
    parser.add_argument('--top_gainers', action='store_true', default=True,
                        help='Simulate top-gainer window rotation across test period')

    # Financial & Risk Parameters
    parser.add_argument('--initial_balance', type=float, default=default_init_bal,
                        help=f'Initial account equity (default: ${default_init_bal:.2f} USDT)')
    parser.add_argument('--circuit_breaker_floor', type=float, default=default_cb_floor,
                        help=f'Hard circuit breaker kill-switch floor (default: ${default_cb_floor:.2f} USDT)')
    parser.add_argument('--min_turnover', type=float, default=default_min_turnover,
                        help=f'Minimum 24h turnover filter for top gainers scanner (default: ${default_min_turnover:,.0f} USDT)')
    parser.add_argument('--ignore_tags', type=str, default='ST,DELIST,DELISTING,PREMARKET,SETTLING',
                        help='Comma-separated ticker tags or markers to filter out (default: ST,DELIST,DELISTING,PREMARKET,SETTLING)')
    parser.add_argument('--export_csv', action='store_true', default=True,
                        help='Export trade-by-trade logs to CSV file (default: True)')
    parser.add_argument('--no_export_csv', action='store_false', dest='export_csv',
                        help='Disable exporting trade logs to CSV')
    parser.add_argument('--csv_dir', type=str, default='backtest_results',
                        help='Directory to save exported trade CSV logs (default: backtest_results)')
    parser.add_argument('--proxy', type=str, default=proxy_url,
                        help='Optional HTTP/HTTPS proxy URL for Bybit REST API requests')

    args = parser.parse_args()

    active_proxy = args.proxy

    # Parse and validate start date, end date, and duration
    dt_start = parse_date(args.start_date)
    start_date_str = dt_start.strftime('%Y-%m-%d')

    if args.end_date:
        dt_end = parse_date(args.end_date)
        duration_days = max(1, int(math.ceil((dt_end - dt_start).total_seconds() / 86400.0)))
        end_date_str = dt_end.strftime('%Y-%m-%d')
    else:
        duration_days = parse_duration(args.duration, default_days=14)
        dt_end = dt_start + timedelta(days=duration_days)
        end_date_str = dt_end.strftime('%Y-%m-%d')

    print(f"\n🚀 Launching Multi-Timeframe Compounding Backtester ({start_date_str} to {end_date_str} [{duration_days} Days] | Timeframe: {args.timeframe})...")

    # Build Calendar and Symbols List
    calendar = {}
    if args.symbols:
        raw_symbols = [normalize_symbol(s) for s in args.symbols.split(',') if s.strip()]
        symbols_list = list(dict.fromkeys(raw_symbols))

        if len(symbols_list) == 1:
            sym = symbols_list[0]
            for d in range(duration_days):
                d_str = (dt_start + timedelta(days=d)).strftime('%Y-%m-%d')
                calendar[d_str] = sym
            print(f"🎯 Target Pair (Locked for all {duration_days} days): {sym}")
        else:
            for d in range(duration_days):
                d_str = (dt_start + timedelta(days=d)).strftime('%Y-%m-%d')
                calendar[d_str] = symbols_list[d % len(symbols_list)]
            print(f"🎯 Target Pairs ({len(symbols_list)} pairs rotated): {', '.join(symbols_list)}")
    else:
        print(f"🗓️ Building Top-Gainer Calendar (Turnover Floor: ${args.min_turnover:,.0f} USDT)...")
        calendar = scan_daily_top_gainers_calendar(
            start_date_str,
            days=duration_days,
            min_turnover=args.min_turnover,
            proxy_url=active_proxy,
            ignore_tags=args.ignore_tags
        )
        symbols_list = list(dict.fromkeys(calendar.values()))
        print(f"🏆 Top Gainers Scanned ({len(symbols_list)} unique pairs): {', '.join(symbols_list)}")

    # Fetch and compute indicators for all required symbols
    dfs_by_symbol = {}
    for sym in symbols_list:
        print(f"  📥 Loading {args.timeframe} candle dataset for {sym} (with 200-bar warmup & disk cache)...")
        df = fetch_multi_day_ohlcv(
            symbol=sym,
            start_date_str=start_date_str,
            days=duration_days,
            timeframe=args.timeframe,
            proxy_url=active_proxy
        )
        df = compute_af_pulse_indicators(df)
        dfs_by_symbol[sym] = df

    # Run Chronological Backtest with Dynamic Compounding and Circuit Breaker
    exec_trades_b2, end_eq_b2, cb_b2 = run_dynamic_compounding_backtest(
        calendar=calendar,
        dfs_by_symbol=dfs_by_symbol,
        sl_mode='band2',
        initial_equity=args.initial_balance,
        circuit_breaker_floor=args.circuit_breaker_floor,
        start_date_str=start_date_str,
        days=duration_days,
        timeframe=args.timeframe
    )

    exec_trades_b3, end_eq_b3, cb_b3 = run_dynamic_compounding_backtest(
        calendar=calendar,
        dfs_by_symbol=dfs_by_symbol,
        sl_mode='band3',
        initial_equity=args.initial_balance,
        circuit_breaker_floor=args.circuit_breaker_floor,
        start_date_str=start_date_str,
        days=duration_days,
        timeframe=args.timeframe
    )

    perf_b2 = calculate_performance(exec_trades_b2, ending_equity=end_eq_b2, circuit_breaker_tripped=cb_b2, initial_equity=args.initial_balance)
    perf_b3 = calculate_performance(exec_trades_b3, ending_equity=end_eq_b3, circuit_breaker_tripped=cb_b3, initial_equity=args.initial_balance)

    print_comparison_report(
        start_date=start_date_str,
        days=duration_days,
        timeframe=args.timeframe,
        symbols_tested=symbols_list,
        perf_band2=perf_b2,
        perf_band3=perf_b3,
        end_date=end_date_str
    )

    if args.export_csv:
        csv_dir = args.csv_dir
        os.makedirs(csv_dir, exist_ok=True)
        sym_slug = "multi" if not args.symbols or len(symbols_list) > 1 else symbols_list[0].split('/')[0].lower()
        fn_b2 = os.path.join(csv_dir, f"trades_band2_{sym_slug}_{start_date_str}_{duration_days}d.csv")
        fn_b3 = os.path.join(csv_dir, f"trades_band3_{sym_slug}_{start_date_str}_{duration_days}d.csv")
        export_trades_to_csv(exec_trades_b2, fn_b2, initial_equity=args.initial_balance)
        export_trades_to_csv(exec_trades_b3, fn_b3, initial_equity=args.initial_balance)
        print(f"📁 Exported Band 2 Trade Log ({len(exec_trades_b2)} trades) -> {fn_b2}")
        print(f"📁 Exported Band 3 Trade Log ({len(exec_trades_b3)} trades) -> {fn_b3}\n")


if __name__ == '__main__':
    main()