#!/usr/bin/env python3
"""
fetch_pit_universe.py
======================
Milestone 1: Point-in-Time (PIT) Universe Ingestion Engine

Fetches and caches 5m OHLCV data for a candidate pool of the top 60–80 liquid
Bybit USDT linear perpetuals across the target backtest period plus a 24-hour (288-bar)
warm-up buffer to eliminate lookahead bias.
"""

import argparse
import os
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from market_data_engine import (
    CACHE_DIR,
    fetch_ohlcv_real,
    get_verified_linear_symbols,
    get_daily_top_n_gainers,
)


def get_top_liquid_linear_symbols(n=80, proxy_url=None):
    """
    Retrieves the top N liquid Bybit USDT linear perpetual contracts,
    strictly validated with the 5 Bybit quality tag filters:
    - stTag != '1' (No Special Treatment probation coins)
    - isPreListing == False (No Pre-Market / experimental contracts)
    - status == 'Trading' (No delivering / settling / closed contracts)
    - deliveryTime == '0' (No delisting perpetuals)
    - contractType == 'LinearPerpetual' (No quarterly delivery futures)
    """
    verified_symbols = get_verified_linear_symbols(proxy_url=proxy_url)
    proxies = {'http': proxy_url, 'https': proxy_url} if proxy_url else None
    url = "https://api.bybit.com/v5/market/tickers?category=linear"

    try:
        resp = requests.get(url, proxies=proxies, timeout=10)
        data = resp.json()
        if data.get('retCode') != 0:
            print(f"[PIT Ingestion] Bybit tickers API error: {data.get('retMsg')}")
            return []

        tickers = data.get('result', {}).get('list', [])
        candidates = []
        for t in tickers:
            raw_sym = t.get('symbol', '')
            if raw_sym not in verified_symbols:
                continue
            if not raw_sym.endswith('USDT'):
                continue

            try:
                turnover = float(t.get('turnover24h', 0.0))
                change_pct = float(t.get('price24hPcnt', 0.0)) * 100.0
            except (ValueError, TypeError):
                turnover = 0.0
                change_pct = 0.0

            base = raw_sym[:-4]
            formatted_sym = f"{base}/USDT:USDT"
            candidates.append({
                'raw_symbol': raw_sym,
                'symbol': formatted_sym,
                'turnover24h': turnover,
                'change_pct': change_pct,
                'base': base.upper()
            })

        # Option B: High-Beta & Breakout Altcoin Universe Expansion (80-100 Coins)
        # 1. Top liquid perpetuals by 24h turnover
        top_turnover = sorted(candidates, key=lambda x: x['turnover24h'], reverse=True)[:50]

        # 2. Top percentage gainers (min $2M turnover)
        top_gainers = sorted([c for c in candidates if c['turnover24h'] >= 2_000_000], key=lambda x: x['change_pct'], reverse=True)[:35]

        # 3. Known high-beta trending meme / runner tokens
        PRIORITY_RUNNERS = {
            'BROCCOLI', 'HUMA', 'LSK', 'ARK', 'BTW', 'CASHCAT', 'FARTCOIN',
            '1000BONK', '1000PEPE', 'GRASS', 'DEEP', 'BIO', 'B3', 'MARSCOIN',
            'CVC', 'DBR', 'FLOCK', '4STOCK', 'COOKIE', 'AKE', 'NEIRO', 'TURBO',
            'POPCAT', 'MOODENG', 'ACT', 'GOAT', 'PNUT', 'DASH', 'ASTER', 'KORU'
        }
        priority_matches = [c for c in candidates if c['base'] in PRIORITY_RUNNERS]

        # Combine with deduplication preserving priority
        combined_dict = {}
        for c in priority_matches:
            combined_dict[c['symbol']] = c
        for c in top_gainers:
            if c['symbol'] not in combined_dict:
                combined_dict[c['symbol']] = c
        for c in top_turnover:
            if c['symbol'] not in combined_dict:
                combined_dict[c['symbol']] = c

        selected = list(combined_dict.values())[:n]
        print(f"[PIT Ingestion] Identified {len(selected)} verified liquid & high-beta linear perpetuals (Universe Size: {len(selected)}/{n}).")
        return selected

    except Exception as e:
        print(f"[PIT Ingestion Error] Failed to fetch liquid tickers: {e}")
        return []


def ingest_pit_universe(start_date_str, duration_days=14, top_n=80, proxy_url=None, max_workers=8):
    """
    Downloads and caches 5m OHLCV data for the top N liquid symbols.
    Includes:
    - 24-hour (288-bar) warm-up buffer before start_date_str (starting 1 day prior)
    - 6-day trade-closing buffer after start_date_str + duration_days
    """
    os.makedirs(CACHE_DIR, exist_ok=True)

    dt_start = datetime.strptime(start_date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    # Warm-up buffer: 1 day prior to calculate rolling 24h metrics from bar 0 of start_date
    warmup_dt = dt_start - timedelta(days=1)
    warmup_date_str = warmup_dt.strftime('%Y-%m-%d')
    total_fetch_days = duration_days + 1  # 1 day warmup + duration

    print("=" * 80)
    print(f" 📦 PIT UNIVERSE INGESTION: {start_date_str} (+{duration_days}d) | Warm-up: {warmup_date_str} ".center(80))
    print(f" 🎯 Target Universe: Top {top_n} Liquid Verified Bybit USDT Perpetuals | 5m Candles".center(80))
    print("=" * 80)

    liquid_symbols = get_top_liquid_linear_symbols(n=top_n, proxy_url=proxy_url)
    if not liquid_symbols:
        print("[PIT Ingestion Error] No liquid symbols retrieved. Aborting.")
        return {}

    pkl_filename = f"pit_universe_5m_{start_date_str}_{duration_days}d_{top_n}syms.pkl"
    pkl_path = os.path.join(CACHE_DIR, pkl_filename)

    universe_dfs = {}
    total_syms = len(liquid_symbols)

    def fetch_symbol_task(item, idx):
        sym = item['symbol']
        raw = item['raw_symbol']
        try:
            df = fetch_ohlcv_real(
                symbol=sym,
                start_date_str=warmup_date_str,
                days=total_fetch_days,
                timeframe='5m',
                proxy_url=proxy_url
            )
            if df is not None and len(df) > 0:
                df = df.copy()
                df.sort_values(by='timestamp', inplace=True)
                df.drop_duplicates(subset=['timestamp'], inplace=True)
                df.reset_index(drop=True, inplace=True)
                return sym, df, None
            return sym, None, "Empty DataFrame"
        except Exception as e:
            return sym, None, str(e)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_symbol_task, item, idx): item for idx, item in enumerate(liquid_symbols, 1)}
        completed = 0
        for future in as_completed(futures):
            completed += 1
            sym, df, err = future.result()
            if df is not None:
                universe_dfs[sym] = df
                bars = len(df)
                if completed % 10 == 0 or completed == total_syms:
                    print(f"  [{completed:02d}/{total_syms:02d}] Ingested {sym:20s} ({bars} 5m bars)")
            else:
                print(f"  ⚠️ [{completed:02d}/{total_syms:02d}] Failed {sym}: {err}")

    elapsed = time.time() - t0
    print(f"\n✅ Successfully ingested {len(universe_dfs)}/{total_syms} symbols in {elapsed:.2f}s.")

    # Save to high-speed pickle cache for instantaneous reads
    with open(pkl_path, 'wb') as f:
        pickle.dump({
            'start_date': start_date_str,
            'duration_days': duration_days,
            'warmup_date': warmup_date_str,
            'universe_symbols': list(universe_dfs.keys()),
            'data': universe_dfs
        }, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"💾 PIT universe cache saved to: {pkl_path} ({os.path.getsize(pkl_path) / (1024 * 1024):.2f} MB)")
    return universe_dfs


def load_or_fetch_daily_pit_universe(start_date_str, duration_days=1, top_n=20, timeframe='1m', proxy_url=None, max_workers=8):
    """
    Milestone 1 Option A: Day-by-Day Historical Universe Discovery Engine.
    For each calendar day in the backtest range, queries Bybit daily candles to discover
    the dynamic top N gainers on that exact date (e.g. BROCCOLI, ARK, LSK on Sep 24; BTW, CASHCAT on Sep 25).
    Loads OHLCV data for those specific symbols with a 24-hour warm-up buffer.
    Caches the consolidated universe as:
      data_cache/pit_universe_{timeframe}_{start_date}_{duration}d_option_a_top{top_n}.pkl
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    pkl_filename = f"pit_universe_{timeframe}_{start_date_str}_{duration_days}d_option_a_top{top_n}.pkl"
    pkl_path = os.path.join(CACHE_DIR, pkl_filename)

    if os.path.exists(pkl_path):
        print(f"📦 [Option A Cache] Loading daily PIT universe from: {pkl_filename} ...")
        try:
            with open(pkl_path, 'rb') as f:
                bundle = pickle.load(f)
            return bundle.get('data', {})
        except Exception as e:
            print(f"⚠️ [Option A Cache] Failed to load {pkl_filename}: {e}. Re-ingesting...")

    dt_start = datetime.strptime(start_date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    warmup_dt = dt_start - timedelta(days=1)
    warmup_date_str = warmup_dt.strftime('%Y-%m-%d')
    total_fetch_days = duration_days + 1

    print("=" * 85)
    print(f" 🌟 OPTION A: DAY-BY-DAY HISTORICAL UNIVERSE DISCOVERY ({timeframe}) ".center(85))
    print(f" Period: {start_date_str} to +{duration_days}d | Warm-up: {warmup_date_str} | Top {top_n} Gainers/Day ".center(85))
    print("=" * 85)

    daily_gainers_by_date = {}
    unique_symbols = set()

    for d in range(duration_days):
        d_str = (dt_start + timedelta(days=d)).strftime('%Y-%m-%d')
        daily_top = get_daily_top_n_gainers(d_str, n=top_n, proxy_url=proxy_url)
        daily_gainers_by_date[d_str] = daily_top
        sym_count = 0
        for item in daily_top:
            sym = item.get('symbol')
            if sym:
                unique_symbols.add(sym)
                sym_count += 1
        top_name = daily_top[0]['symbol'] if daily_top else 'None'
        top_gain = daily_top[0].get('gain_pct', 0.0) if daily_top else 0.0
        print(f"  📅 {d_str}: Identified {sym_count} dynamic gainers (Top #1: {top_name} {top_gain:+.2f}%)")

    symbols_list = sorted(list(unique_symbols))
    print(f"\n🎯 [Option A] Total unique dynamic gainer symbols across {duration_days} days: {len(symbols_list)}")
    print(f"   Symbols: {', '.join([s.split('/')[0] for s in symbols_list[:15]])}{'...' if len(symbols_list) > 15 else ''}\n")

    universe_dfs = {}

    def fetch_symbol_task(sym):
        try:
            df = fetch_ohlcv_real(
                symbol=sym,
                start_date_str=warmup_date_str,
                days=total_fetch_days,
                timeframe=timeframe,
                proxy_url=proxy_url
            )
            if df is not None and len(df) > 0:
                df = df.copy()
                df.sort_values(by='timestamp', inplace=True)
                df.drop_duplicates(subset=['timestamp'], inplace=True)
                df.reset_index(drop=True, inplace=True)
                return sym, df, None
            return sym, None, "Empty DataFrame"
        except Exception as e:
            return sym, None, str(e)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_symbol_task, sym): sym for sym in symbols_list}
        completed = 0
        for future in as_completed(futures):
            completed += 1
            sym, df, err = future.result()
            if df is not None:
                universe_dfs[sym] = df
                bars = len(df)
                if completed % 10 == 0 or completed == len(symbols_list):
                    print(f"  [{completed:02d}/{len(symbols_list):02d}] Loaded {sym:20s} ({bars} {timeframe} bars)")
            else:
                print(f"  ⚠️ [{completed:02d}/{len(symbols_list):02d}] Failed {sym}: {err}")

    elapsed = time.time() - t0
    print(f"\n✅ [Option A] Successfully ingested {len(universe_dfs)}/{len(symbols_list)} dynamic symbols in {elapsed:.2f}s.")

    # Save to high-speed pickle cache
    with open(pkl_path, 'wb') as f:
        pickle.dump({
            'start_date': start_date_str,
            'duration_days': duration_days,
            'warmup_date': warmup_date_str,
            'top_n': top_n,
            'timeframe': timeframe,
            'daily_gainers_by_date': daily_gainers_by_date,
            'universe_symbols': list(universe_dfs.keys()),
            'data': universe_dfs
        }, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"💾 [Option A] Universe cache saved: {pkl_filename} ({os.path.getsize(pkl_path) / (1024 * 1024):.2f} MB)")
    return universe_dfs


def main():
    parser = argparse.ArgumentParser(description="Ingest 5m/1m OHLCV Data for Point-in-Time Liquid Universe")
    parser.add_argument('--start_date', '-d', type=str, default='2026-08-01', help='Backtest start date (YYYY-MM-DD)')
    parser.add_argument('--duration', type=str, default='14d', help='Duration in days (e.g. 14d, 7d, 30d)')
    parser.add_argument('--top_n', type=int, default=80, help='Number of liquid symbols to ingest (Default: 80)')
    parser.add_argument('--timeframe', type=str, default='5m', help='Timeframe (1m or 5m; Default: 5m)')
    parser.add_argument('--option_a', action='store_true', default=False, help='Use Option A: Day-by-Day Historical Universe Discovery')
    parser.add_argument('--proxy', type=str, default=None, help='Proxy URL')
    parser.add_argument('--workers', type=int, default=8, help='Parallel download workers (Default: 8)')

    args = parser.parse_args()
    proxy_url = args.proxy or os.environ.get('HTTPS_PROXY') or os.environ.get('HTTP_PROXY')
    duration_days = int(args.duration.rstrip('d')) if args.duration.endswith('d') else int(args.duration)

    if args.option_a:
        load_or_fetch_daily_pit_universe(
            start_date_str=args.start_date,
            duration_days=duration_days,
            top_n=args.top_n,
            timeframe=args.timeframe,
            proxy_url=proxy_url,
            max_workers=args.workers
        )
    else:
        ingest_pit_universe(
            start_date_str=args.start_date,
            duration_days=duration_days,
            top_n=args.top_n,
            proxy_url=proxy_url,
            max_workers=args.workers
        )


if __name__ == '__main__':
    main()
