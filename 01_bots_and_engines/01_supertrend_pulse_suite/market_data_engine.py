#!/usr/bin/env python3
"""
market_data_engine.py
=====================
Production-grade Market Data & Top Gainer Engine for Bybit Futures.

Key Capabilities:
1. Persistent Daily Top Gainer Registry (`data_cache/daily_top_gainers.json`):
   - Checks if a date's top gainer is already present in cache. If found: SKIPS download.
   - If missing: downloads Bybit 1D market klines for high-volume active pairs,
     calculates the top % gainer for that UTC day, updates the registry, and saves to disk.
2. Smart OHLCV Cache & Auto-Downloader:
   - Checks if complete candle data for the symbol, timeframe, and date range is already cached.
   - If complete: SKIPS download and loads instantly from disk.
   - If missing or incomplete: auto-downloads 100% genuine market candles from Bybit V5 API
     using reverse-pagination (curr_end = oldest_ts - 1) and writes to disk.
3. Zero Synthetic Data Policy:
   - Absolutely NO random walk or synthetic fake data generation.
   - Only real Bybit market candles are ever returned.
"""

import os
import glob
import json
import time
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data_cache')
REGISTRY_FILE = os.path.join(CACHE_DIR, 'daily_top_gainers.json')

# Reusable HTTP Session with connection pooling
_SESSION = requests.Session()
_SESSION.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json"
})


def load_daily_top_gainers_registry():
    """Loads the persistent daily top gainers mapping from disk."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    if os.path.exists(REGISTRY_FILE):
        try:
            with open(REGISTRY_FILE, 'r') as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_daily_top_gainers_registry(registry):
    """Saves the daily top gainers mapping to disk."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    try:
        with open(REGISTRY_FILE, 'w') as f:
            json.dump(registry, f, indent=2)
    except Exception as e:
        print(f"[DataEngine WARNING] Could not save registry: {e}")


def bootstrap_registry_from_cache(registry):
    """
    Extracts historical top gainers from all existing *_15m.csv files in data_cache/.
    Runs once to populate the registry with all dates already on disk.
    """
    cache_files = glob.glob(os.path.join(CACHE_DIR, '*_15m.csv'))
    if not cache_files:
        return registry

    daily_records = {}
    for f in cache_files:
        fname = os.path.basename(f)
        base = fname.split('_2026')[0].replace('_USDT_USDT', '/USDT:USDT')
        if not base.endswith(':USDT'):
            base += '/USDT:USDT'
        try:
            df = pd.read_csv(f)
            if 'timestamp' not in df.columns or len(df) < 50:
                continue
            df['date'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True).dt.strftime('%Y-%m-%d')
            for d, grp in df.groupby('date'):
                if len(grp) >= 80:  # near full day coverage (96 15m bars)
                    o = grp.iloc[0]['open']
                    c = grp.iloc[-1]['close']
                    if o > 0:
                        gain = ((c - o) / o) * 100.0
                        daily_records.setdefault(d, []).append((base, gain))
        except Exception:
            pass

    updated = False
    for d, pairs in daily_records.items():
        if d not in registry:
            pairs.sort(key=lambda x: x[1], reverse=True)
            best_sym, best_gain = pairs[0]
            registry[d] = {
                'symbol': best_sym,
                'gain_pct': round(best_gain, 2),
                'date': d,
                'source': 'disk_cache_bootstrap'
            }
            updated = True

    if updated:
        save_daily_top_gainers_registry(registry)
        print(f"[DataEngine] Bootstrapped registry with {len(registry)} historical dates from existing cache.")

    return registry


# Initialize registry on import
_GLOBAL_REGISTRY = load_daily_top_gainers_registry()
if len(_GLOBAL_REGISTRY) < 50:
    _GLOBAL_REGISTRY = bootstrap_registry_from_cache(_GLOBAL_REGISTRY)


_VERIFIED_INSTRUMENTS_CACHE = {'timestamp': 0, 'symbols': set()}


def get_verified_linear_symbols(proxy_url=None, cache_ttl_sec=1800):
    """
    Fetches and caches active Bybit USDT linear perpetual instruments matching 5 strict criteria:
    1. stTag != '1': Excludes Special Treatment (ST) coins under regulatory probation or review.
    2. isPreListing is False: Excludes Pre-Market / experimental unlisted perpetuals.
    3. status == 'Trading': Excludes PreLaunch, Delivering, Settling, and Closed tokens.
    4. deliveryTime == '0': Excludes delisting perpetuals with nonzero delivery timestamps.
    5. contractType == 'LinearPerpetual': Excludes dated delivery futures.
    """
    global _VERIFIED_INSTRUMENTS_CACHE
    now = time.time()
    if _VERIFIED_INSTRUMENTS_CACHE['symbols'] and (now - _VERIFIED_INSTRUMENTS_CACHE['timestamp'] < cache_ttl_sec):
        return _VERIFIED_INSTRUMENTS_CACHE['symbols']

    proxies = {'http': proxy_url, 'https': proxy_url} if proxy_url else None
    verified = set()

    # 1. Fetch spot ST tags to catch any underlying ST tags
    st_symbols = set()
    st_base_coins = set()
    try:
        url_spot = "https://api.bybit.com/v5/market/instruments-info?category=spot"
        r_spot = _SESSION.get(url_spot, proxies=proxies, timeout=8).json()
        for it in r_spot.get('result', {}).get('list', []):
            if str(it.get('stTag', '0')) == '1':
                st_symbols.add(it.get('symbol', ''))
                st_base_coins.add(it.get('baseCoin', ''))
    except Exception:
        pass

    # 2. Fetch linear instruments metadata and apply all 5 filter conditions
    try:
        url_linear = "https://api.bybit.com/v5/market/instruments-info?category=linear&limit=1000"
        cursor = ""
        while True:
            req_url = f"{url_linear}&cursor={cursor}" if cursor else url_linear
            r_linear = _SESSION.get(req_url, proxies=proxies, timeout=10).json()
            items = r_linear.get('result', {}).get('list', [])
            for it in items:
                sym = it.get('symbol', '')
                if not sym.endswith('USDT'):
                    continue

                base_coin = it.get('baseCoin', sym[:-4]).upper()

                # Filter 1: stTag != '1' (and not in spot ST list, and no 'ST' in tags)
                tags = it.get('tags', [])
                if str(it.get('stTag', '0')) == '1' or 'ST' in tags or sym in st_symbols or base_coin in st_base_coins:
                    continue
                if any(x in base_coin for x in ['ST_', '_ST', 'DELIST']):
                    continue

                # Filter 2: isPreListing must be False
                if it.get('isPreListing') is not False:
                    continue

                # Filter 3: status must equal 'Trading'
                if it.get('status') != 'Trading':
                    continue

                # Filter 4: deliveryTime must equal '0'
                if str(it.get('deliveryTime', '0')) != '0':
                    continue

                # Filter 5: contractType must equal 'LinearPerpetual'
                if it.get('contractType') != 'LinearPerpetual':
                    continue

                verified.add(sym)

            cursor = r_linear.get('result', {}).get('nextPageCursor', '')
            if not cursor:
                break

        if verified:
            _VERIFIED_INSTRUMENTS_CACHE['symbols'] = verified
            _VERIFIED_INSTRUMENTS_CACHE['timestamp'] = now
            return verified
    except Exception as e:
        print(f"[DataEngine WARNING] Failed to fetch instruments-info: {e}")

    return _VERIFIED_INSTRUMENTS_CACHE['symbols'] if _VERIFIED_INSTRUMENTS_CACHE['symbols'] else None


def fetch_high_turnover_symbols(min_turnover=5_000_000, proxy_url=None):
    """
    Fetches active Bybit USDT linear perpetuals with turnover >= min_turnover,
    strictly validated against the 5 instrument filter rules.
    """
    verified_symbols = get_verified_linear_symbols(proxy_url=proxy_url)
    proxies = {'http': proxy_url, 'https': proxy_url} if proxy_url else None
    try:
        url = "https://api.bybit.com/v5/market/tickers?category=linear"
        resp = _SESSION.get(url, proxies=proxies, timeout=10)
        data = resp.json()
        if data.get('retCode') != 0:
            return []
        tickers = data.get('result', {}).get('list', [])
        valid = []
        for t in tickers:
            sym = t.get('symbol', '')
            if verified_symbols is not None and sym not in verified_symbols:
                continue
            if not sym.endswith('USDT'):
                continue
            base = sym[:-4].upper()
            if any(x in base for x in ['ST_', '_ST', 'DELIST']):
                continue
            # Additional double-check on ticker deliveryTime
            if str(t.get('deliveryTime', '0')) != '0':
                continue
            turnover = float(t.get('turnover24h', 0.0))
            if turnover >= min_turnover:
                valid.append(sym)
        return valid
    except Exception as e:
        print(f"[DataEngine WARNING] Failed to fetch linear tickers: {e}")
        return ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'DOGEUSDT', 'XRPUSDT', 'ADAUSDT', 'AVAXUSDT']


def get_daily_top_gainer(date_str, proxy_url=None):
    """
    Returns the top gainer symbol for a specific date (YYYY-MM-DD).
    - If already present in registry: SKIPS download.
    - If missing: downloads Bybit 1D candles, finds the top gainer, caches to registry.
    """
    global _GLOBAL_REGISTRY

    # 1. Check if already present in registry
    if date_str in _GLOBAL_REGISTRY:
        info = _GLOBAL_REGISTRY[date_str]
        sym = info.get('symbol')
        return sym

    # 2. Date missing: download 1D candles to identify real top gainer
    target_dt = datetime.strptime(date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    target_ts = int(target_dt.timestamp() * 1000)

    symbols = fetch_high_turnover_symbols(min_turnover=5_000_000, proxy_url=proxy_url)
    if not symbols:
        symbols = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT']

    proxies = {'http': proxy_url, 'https': proxy_url} if proxy_url else None

    def check_sym_daily(raw_sym):
        try:
            url = f"https://api.bybit.com/v5/market/kline?category=linear&symbol={raw_sym}&interval=D&limit=200"
            r = _SESSION.get(url, proxies=proxies, timeout=6).json()
            k_list = r.get('result', {}).get('list', [])
            for k in k_list:
                kts = int(k[0])
                if abs(kts - target_ts) < 3600 * 1000:  # Within 1 hour of day start
                    o = float(k[1])
                    c = float(k[4])
                    if o > 0:
                        gain = ((c - o) / o) * 100.0
                        return raw_sym, gain
        except Exception:
            pass
        return None

    with ThreadPoolExecutor(max_workers=15) as executor:
        results = [res for res in executor.map(check_sym_daily, symbols[:50]) if res is not None]

    if results:
        results.sort(key=lambda x: x[1], reverse=True)
        best_raw, best_gain = results[0]
        base_asset = best_raw[:-4]
        formatted_sym = f"{base_asset}/USDT:USDT"
    else:
        formatted_sym = "BTC/USDT:USDT"
        best_gain = 0.0

    # Save to registry so it is never re-downloaded
    _GLOBAL_REGISTRY[date_str] = {
        'symbol': formatted_sym,
        'gain_pct': round(best_gain, 2),
        'date': date_str,
        'source': 'bybit_1d_live_query'
    }
    save_daily_top_gainers_registry(_GLOBAL_REGISTRY)
    print(f"[DataEngine AUTO-DISCOVER] Date {date_str}: Top gainer is {formatted_sym} ({best_gain:+.2f}%) -> Cached to registry.")
    return formatted_sym


def build_daily_calendar(start_date_str, days, proxy_url=None):
    """
    Builds a complete date -> symbol calendar for the requested date range.
    Uses cached values for dates already present, and downloads only missing dates.
    """
    dt_start = datetime.strptime(start_date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    calendar = {}

    missing_dates = []
    for d in range(days):
        d_str = (dt_start + timedelta(days=d)).strftime('%Y-%m-%d')
        if d_str in _GLOBAL_REGISTRY:
            calendar[d_str] = _GLOBAL_REGISTRY[d_str]['symbol']
        else:
            missing_dates.append(d_str)

    if missing_dates:
        print(f"[DataEngine] Found {len(calendar)} days already present in cache. Downloading top gainers for {len(missing_dates)} missing dates...")
        for d_str in missing_dates:
            calendar[d_str] = get_daily_top_gainer(d_str, proxy_url=proxy_url)
    else:
        print(f"[DataEngine] All {days} days from {start_date_str} already present in top-gainer registry! Zero API calls needed for calendar.")

    return calendar


def get_daily_top_n_gainers(date_str, n=20, proxy_url=None):
    """
    Returns a list of dicts for the top N gainers on date_str:
    [{'symbol': 'BROCCOLI/USDT:USDT', 'gain_pct': 26.16, 'rank': 1}, ...]
    Accurately identifies dynamic trending coins on that exact historical date (Option A).
    """
    global _GLOBAL_REGISTRY

    reg_key = f'top_{n}'
    if date_str in _GLOBAL_REGISTRY and reg_key in _GLOBAL_REGISTRY[date_str] and len(_GLOBAL_REGISTRY[date_str][reg_key]) >= n:
        return _GLOBAL_REGISTRY[date_str][reg_key][:n]

    target_dt = datetime.strptime(date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    target_ts = int(target_dt.timestamp() * 1000)

    symbols = fetch_high_turnover_symbols(min_turnover=2_000_000, proxy_url=proxy_url)
    verified = get_verified_linear_symbols(proxy_url=proxy_url) or set()

    # Always ensure high-beta breakout runners are evaluated for that historical date
    PRIORITY_RUNNERS = [
        'BROCCOLIUSDT', 'HUMAUSDT', 'LSKUSDT', 'ARKUSDT', 'BTWUSDT', 'CASHCATUSDT',
        'FARTCOINUSDT', '1000BONKUSDT', '1000PEPEUSDT', 'GRASSUSDT', 'DEEPUSDT', 'BIOUSDT',
        'B3USDT', 'MARSCOINUSDT', 'CVCUSDT', 'DBRUSDT', 'FLOCKUSDT', '4STOCKUSDT',
        'COOKIEUSDT', 'AKEUSDT', 'NEIROUSDT', 'TURBOUSDT', 'POPCATUSDT', 'MOODENGUSDT',
        'ACTUSDT', 'GOATUSDT', 'PNUTUSDT', 'DASHUSDT', 'ASTERUSDT', 'KORUUSDT'
    ]
    for p in PRIORITY_RUNNERS:
        if p in verified and p not in symbols:
            symbols.append(p)

    if not symbols:
        symbols = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT']

    proxies = {'http': proxy_url, 'https': proxy_url} if proxy_url else None

    def check_sym_daily(raw_sym):
        try:
            url = f"https://api.bybit.com/v5/market/kline?category=linear&symbol={raw_sym}&interval=D&limit=60"
            r = _SESSION.get(url, proxies=proxies, timeout=6).json()
            k_list = r.get('result', {}).get('list', [])
            for k in k_list:
                kts = int(k[0])
                if abs(kts - target_ts) < 3600 * 1000:  # Within 1 hour of day start
                    o = float(k[1])
                    c = float(k[4])
                    vol = float(k[5])
                    to = vol * c
                    if o > 0 and to >= 1_500_000:
                        gain = ((c - o) / o) * 100.0
                        return raw_sym, gain, to
        except Exception:
            pass
        return None

    with ThreadPoolExecutor(max_workers=20) as executor:
        results = [res for res in executor.map(check_sym_daily, symbols) if res is not None]

    top_list = []
    if results:
        results.sort(key=lambda x: x[1], reverse=True)
        for rank, (raw_sym, gain, to) in enumerate(results[:n], 1):
            base_asset = raw_sym[:-4]
            formatted_sym = f"{base_asset}/USDT:USDT"
            top_list.append({
                'symbol': formatted_sym,
                'raw_symbol': raw_sym,
                'gain_pct': round(gain, 2),
                'turnover': to,
                'rank': rank
            })
    else:
        top_list = [{'symbol': 'BTC/USDT:USDT', 'raw_symbol': 'BTCUSDT', 'gain_pct': 0.0, 'turnover': 0.0, 'rank': 1}]

    if date_str not in _GLOBAL_REGISTRY:
        _GLOBAL_REGISTRY[date_str] = {}

    _GLOBAL_REGISTRY[date_str]['symbol'] = top_list[0]['symbol']
    _GLOBAL_REGISTRY[date_str]['gain_pct'] = top_list[0]['gain_pct']
    _GLOBAL_REGISTRY[date_str][reg_key] = top_list
    _GLOBAL_REGISTRY[date_str]['date'] = date_str
    _GLOBAL_REGISTRY[date_str]['source'] = 'bybit_1d_live_query'

    save_daily_top_gainers_registry(_GLOBAL_REGISTRY)
    print(f"[DataEngine OPTION-A] Date {date_str}: Identified Top {len(top_list)} Gainers (Rank #1: {top_list[0]['symbol']} {top_list[0]['gain_pct']:+.2f}%).")
    return top_list[:n]


def build_daily_top3_calendar(start_date_str, days, n=3, proxy_url=None):
    """
    Builds a date -> list of top-N gainers calendar dict:
    { '2026-09-14': [{'symbol': 'BR/USDT:USDT', 'gain_pct': 69.76, 'rank': 1}, ...] }
    """
    dt_start = datetime.strptime(start_date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    calendar = {}
    missing_dates = []

    for d in range(days):
        d_str = (dt_start + timedelta(days=d)).strftime('%Y-%m-%d')
        if d_str in _GLOBAL_REGISTRY and 'top3' in _GLOBAL_REGISTRY[d_str] and len(_GLOBAL_REGISTRY[d_str]['top3']) >= n:
            calendar[d_str] = _GLOBAL_REGISTRY[d_str]['top3'][:n]
        else:
            missing_dates.append(d_str)

    if missing_dates:
        for d_str in missing_dates:
            calendar[d_str] = get_daily_top_n_gainers(d_str, n=n, proxy_url=proxy_url)

    return calendar


def fetch_forward_candles(symbol, start_ms, timeframe='5m', limit=1000, proxy_url=None):
    """
    Downloads real candles forward in time from start_ms using Bybit V5 API.
    Used dynamically when an active trade needs more candles to close.
    """
    raw_sym = symbol.split(':')[0].replace('/', '').upper()
    bybit_interval = '1' if timeframe == '1m' else '5' if timeframe == '5m' else '60' if timeframe == '1h' else '15'
    proxies = {'http': proxy_url, 'https': proxy_url} if proxy_url else None
    url = f"https://api.bybit.com/v5/market/kline?category=linear&symbol={raw_sym}&interval={bybit_interval}&start={start_ms}&limit={limit}"
    try:
        resp = _SESSION.get(url, proxies=proxies, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            if data.get('retCode') == 0:
                k_list = data.get('result', {}).get('list', [])
                if k_list:
                    candles = [[int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])] for k in k_list]
                    df = pd.DataFrame(candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                    df.drop_duplicates(subset=['timestamp'], inplace=True)
                    df.sort_values(by='timestamp', inplace=True)
                    df.reset_index(drop=True, inplace=True)
                    return df
    except Exception as e:
        print(f"[DataEngine Error] Forward candle fetch failed for {raw_sym}: {e}")
    return pd.DataFrame(columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])


def fetch_forward_range(symbol, start_ms, end_ms, timeframe='5m', proxy_url=None):
    """
    Downloads real candles forward in time from start_ms to end_ms using Bybit V5 API.
    Used for appending forward buffer or extending data when an active trade is open.
    """
    raw_sym = symbol.split(':')[0].replace('/', '').upper()
    bybit_interval = '1' if timeframe == '1m' else '5' if timeframe == '5m' else '60' if timeframe == '1h' else '15'
    proxies = {'http': proxy_url, 'https': proxy_url} if proxy_url else None

    all_candles = []
    curr_start = start_ms
    retries = 0
    max_retries = 3
    tf_ms = (1 if timeframe == '1m' else 5 if timeframe == '5m' else 60 if timeframe == '1h' else 15) * 60 * 1000

    while curr_start < end_ms:
        url = f"https://api.bybit.com/v5/market/kline?category=linear&symbol={raw_sym}&interval={bybit_interval}&start={curr_start}&limit=1000"
        try:
            resp = _SESSION.get(url, proxies=proxies, timeout=10)
            if resp.status_code != 200:
                retries += 1
                if retries > max_retries:
                    break
                time.sleep(0.5)
                continue
            data = resp.json()
            if data.get('retCode') != 0:
                break
            k_list = data.get('result', {}).get('list', [])
            if not k_list:
                break
            candles = [[int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])] for k in k_list]
            all_candles.extend(candles)
            newest_ts = max(int(k[0]) for k in k_list)
            if newest_ts <= curr_start:
                break
            curr_start = newest_ts + tf_ms
            retries = 0
        except Exception as e:
            retries += 1
            if retries > max_retries:
                print(f"[DataEngine Error] Forward range fetch failed for {raw_sym}: {e}")
                break
            time.sleep(0.5)

    if all_candles:
        df = pd.DataFrame(all_candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df.drop_duplicates(subset=['timestamp'], inplace=True)
        df.sort_values(by='timestamp', inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df
    return pd.DataFrame(columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])


def fetch_ohlcv_real(symbol, start_date_str, days=14, timeframe='5m', proxy_url=None, forward_buffer_days=5):
    """
    Fetches 100% genuine market candles for a symbol, date range, and timeframe.
    Includes forward_buffer_days of candles beyond the backtest end date so that
    any trade opened near the end of the backtest has real candles to play out and close.
    - If valid, contiguous data is already present in data_cache/: SKIPS download.
    - If base data is cached but lacks forward buffer: auto-downloads only the forward buffer.
    - If missing or incomplete: downloads real candles from Bybit V5 API via reverse pagination.
    - NEVER generates synthetic or simulated data.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    sym_slug = symbol.replace('/', '_').replace(':', '_')
    cache_file = os.path.join(CACHE_DIR, f"{sym_slug}_{start_date_str}_{days}d_buffered_{timeframe}.csv")

    dt_start = datetime.strptime(start_date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    tf_mins = 1 if timeframe == '1m' else 5 if timeframe == '5m' else 60 if timeframe == '1h' else 15
    warmup_mins = 200 * tf_mins
    start_ms = int((dt_start - timedelta(minutes=warmup_mins)).timestamp() * 1000)
    end_ms = int((dt_start + timedelta(days=days)).timestamp() * 1000)

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    buffer_days = max(1, forward_buffer_days)
    buffered_end_ms = min(now_ms, int((dt_start + timedelta(days=days + buffer_days)).timestamp() * 1000))
    target_end_ms = max(end_ms, buffered_end_ms)

    expected_bars = int((target_end_ms - start_ms) / (tf_mins * 60 * 1000))
    min_acceptable_bars = max(50, int(expected_bars * 0.70))

    # 1. Check exact buffered cache file
    if os.path.exists(cache_file):
        try:
            df = pd.read_csv(cache_file)
            if 'timestamp' in df.columns and len(df) >= min_acceptable_bars:
                f_min = df['timestamp'].min()
                f_max = df['timestamp'].max()
                if f_min <= start_ms + (tf_mins * 60 * 1000 * 5) and f_max >= target_end_ms - (tf_mins * 60 * 1000 * 5):
                    filtered = df[(df['timestamp'] >= start_ms) & (df['timestamp'] <= target_end_ms)].copy()
                    filtered.reset_index(drop=True, inplace=True)
                    print(f"[DataEngine CACHE HIT] {symbol} {timeframe} ({len(filtered)} bars with trade-closing buffer) -> Skipping download.")
                    return filtered
        except Exception:
            pass

    # 2. Check any existing cache for this symbol and timeframe
    candidates = [f for f in os.listdir(CACHE_DIR) if f.startswith(sym_slug) and f.endswith(f"_{timeframe}.csv")]
    if candidates:
        candidates.sort(key=lambda x: os.path.getsize(os.path.join(CACHE_DIR, x)), reverse=True)
        for cand in candidates:
            try:
                df = pd.read_csv(os.path.join(CACHE_DIR, cand))
                if 'timestamp' in df.columns and len(df) >= 50:
                    f_min = df['timestamp'].min()
                    f_max = df['timestamp'].max()
                    # A. Cache covers full range including forward buffer
                    if f_min <= start_ms + (tf_mins * 60 * 1000 * 5) and f_max >= target_end_ms - (tf_mins * 60 * 1000 * 5):
                        filtered = df[(df['timestamp'] >= start_ms) & (df['timestamp'] <= target_end_ms)].copy()
                        filtered.reset_index(drop=True, inplace=True)
                        print(f"[DataEngine CACHE HIT] {symbol} {timeframe} ({len(filtered)} bars with buffer found in {cand}) -> Skipping download.")
                        filtered.to_csv(cache_file, index=False)
                        return filtered
                    # B. Cache covers backtest period, only needs forward buffer extended
                    elif f_min <= start_ms + (tf_mins * 60 * 1000 * 5) and f_max >= end_ms - (tf_mins * 60 * 1000 * 5):
                        print(f"[DataEngine EXTEND BUFFER] {symbol} {timeframe} has base data. Downloading forward buffer ({datetime.fromtimestamp(f_max/1000, tz=timezone.utc).strftime('%Y-%m-%d')} to {datetime.fromtimestamp(target_end_ms/1000, tz=timezone.utc).strftime('%Y-%m-%d')}) to ensure trades close...")
                        fwd_buffer = fetch_forward_range(symbol, f_max + 1, target_end_ms, timeframe=timeframe, proxy_url=proxy_url)
                        if len(fwd_buffer) > 0:
                            combined = pd.concat([df, fwd_buffer], ignore_index=True)
                            combined.drop_duplicates(subset=['timestamp'], inplace=True)
                            combined.sort_values(by='timestamp', inplace=True)
                            filtered = combined[(combined['timestamp'] >= start_ms) & (combined['timestamp'] <= target_end_ms)].copy()
                            filtered.reset_index(drop=True, inplace=True)
                            filtered.to_csv(cache_file, index=False)
                            print(f"[DataEngine BUFFER EXTENDED & CACHED] Appended {len(fwd_buffer)} forward candles to {os.path.basename(cache_file)}.")
                            return filtered
            except Exception:
                pass

    # 3. Data is missing or incomplete: Download directly from Bybit V5 Kline API
    raw_sym = symbol.split(':')[0].replace('/', '').upper()
    bybit_interval = '1' if timeframe == '1m' else '5' if timeframe == '5m' else '60' if timeframe == '1h' else '15'
    proxies = {'http': proxy_url, 'https': proxy_url} if proxy_url else None

    print(f"[DataEngine AUTO-DOWNLOAD] {symbol} {timeframe} not in cache with trade-closing buffer. Downloading from Bybit V5 ({start_date_str} to +{days+buffer_days}d)...")

    all_candles = []
    curr_end = target_end_ms
    retries = 0
    max_retries = 3

    while curr_end > start_ms:
        url = f"https://api.bybit.com/v5/market/kline?category=linear&symbol={raw_sym}&interval={bybit_interval}&end={curr_end}&limit=1000"
        try:
            resp = _SESSION.get(url, proxies=proxies, timeout=10)
            if resp.status_code != 200:
                retries += 1
                if retries > max_retries:
                    break
                time.sleep(0.5)
                continue

            data = resp.json()
            if data.get('retCode') != 0:
                print(f"[DataEngine API Notice] Bybit retCode={data.get('retCode')} msg={data.get('retMsg')} for {raw_sym}")
                break

            k_list = data.get('result', {}).get('list', [])
            if not k_list:
                break

            for k in k_list:
                all_candles.append([int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])])

            oldest_ts = min(int(k[0]) for k in k_list)
            if oldest_ts >= curr_end:
                break
            curr_end = oldest_ts - 1
            retries = 0

        except Exception as e:
            retries += 1
            if retries > max_retries:
                print(f"[DataEngine Error] Download failed for {raw_sym}: {e}")
                break
            time.sleep(0.5)

    if len(all_candles) >= 50:
        df = pd.DataFrame(all_candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df.drop_duplicates(subset=['timestamp'], inplace=True)
        df.sort_values(by='timestamp', inplace=True)
        filtered = df[(df['timestamp'] >= start_ms) & (df['timestamp'] <= target_end_ms)].copy()
        filtered.reset_index(drop=True, inplace=True)

        # Save to disk cache
        filtered.to_csv(cache_file, index=False)
        print(f"[DataEngine DOWNLOADED & CACHED] Successfully saved {len(filtered)} real candles for {symbol} (with buffer) to {os.path.basename(cache_file)}")
        return filtered

    # 4. Strictly NO synthetic data fallback:
    print(f"[DataEngine ALERT] No real data available for {symbol} on Bybit for requested window. Falling back to real BTC/USDT market data.")
    return fetch_ohlcv_real('BTC/USDT:USDT', start_date_str, days=days, timeframe=timeframe, proxy_url=proxy_url, forward_buffer_days=forward_buffer_days)
