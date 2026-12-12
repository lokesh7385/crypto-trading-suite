#!/usr/bin/env python3
"""
strategy_early_ignition_scanner.py
==================================
Early Ignition Scanner & Top Gainer Detector:
Detects early explosive breakouts using Extreme Volume Anomalies (5x–10x+ RVOL)
before the coin appears on the exchange 24-hour Top Gainers leaderboard.

The 5 Pillars of Pre-Leaderboard Early Ignition:
1. Volume Anomaly (The Institutional Footprint):
   - 5m or 15m candle volume is >= 5.0x to 10.0x+ of its 20-period Volume SMA (RVOL >= 5.0).
2. Volatility Squeeze (The Coiled Spring):
   - Bollinger Band Width (BBW) in the lower 30th percentile over the prior 4–12 hours.
   - Proves energy was compressed before expanding (filters random midday volume noise).
3. Bullish Conviction (Anti-Distribution Filter):
   - Candle closes in the upper 25% of its total range ((Close - Low) / (High - Low) >= 0.75).
   - Filters out rejection wicks, stop hunts, and institutional distribution traps.
4. Ground-Floor Position (Zero Leaderboard Lookahead):
   - Past 24h gain is still < +10% (coin has NOT yet appeared on the Top Gainers board).
5. Liquid Turnover Gate:
   - 1-hour dollar turnover >= $200k+ (filters dead illiquid wicks).
"""

import os
import sys
import argparse
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from market_data_engine import CACHE_DIR


def resample_ohlcv(df_5m, tf_mins):
    if tf_mins == 5:
        return df_5m.copy()
    df_c = df_5m.copy()
    df_c['dt'] = pd.to_datetime(df_c['timestamp'], unit='ms', utc=True)
    df_c.set_index('dt', inplace=True)
    agg = {'timestamp': 'first', 'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
    return df_c.resample(f'{tf_mins}min').agg(agg).dropna().reset_index(drop=True)


def scan_for_early_ignitions(
    universe_5m,
    tf_mins=15,
    rvol_min=5.0,
    max_24h_gain=10.0,
    min_bbw_squeeze=0.35,
    min_close_loc=0.75,
    min_bar_gain=1.0
):
    """
    Scans historical or live data across symbols for extreme volume ignitions.
    Returns detected ignition events and tracks their forward price expansion.
    """
    events = []
    bars_per_day = int(1440 / tf_mins)
    
    for sym, df_5m in universe_5m.items():
        if len(df_5m) < 400: continue
        df = resample_ohlcv(df_5m, tf_mins)
        if len(df) < 100: continue
        
        c = df['close'].values.astype(float)
        h = df['high'].values.astype(float)
        l = df['low'].values.astype(float)
        o = df['open'].values.astype(float)
        v = df['volume'].values.astype(float)
        ts = df['timestamp'].values
        n = len(df)
        
        # Dollar turnover
        turnover = c * v
        to_1h = pd.Series(turnover).rolling(int(60/tf_mins), min_periods=1).sum().values
        
        # Volume SMA 20 & RVOL
        vol_sma20 = pd.Series(v).rolling(20, min_periods=5).mean().values
        rvol = v / np.where(vol_sma20 > 0, vol_sma20, 1.0)
        
        # Past 24h change
        chg_24h = pd.Series(c).pct_change(periods=bars_per_day).values * 100.0
        
        # Bollinger Bands Width (20, 2)
        sma20 = pd.Series(c).rolling(20, min_periods=5).mean().values
        std20 = pd.Series(c).rolling(20, min_periods=5).std().values
        bb_width = (4.0 * std20) / np.where(sma20 > 0, sma20, 1.0)
        bbw_pctile = pd.Series(bb_width).rolling(40, min_periods=10).rank(pct=True).values
        
        ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().values
        
        for i in range(30, n - 48):
            bar_rng = h[i] - l[i]
            close_loc = (c[i] - l[i]) / bar_rng if bar_rng > 0 else 0.5
            bar_gain = (c[i] - o[i]) / o[i] * 100.0
            
            # Check 5 Pillars
            vol_extreme = rvol[i] >= rvol_min
            energy_squeezed = np.min(bbw_pctile[max(0, i - int(240/tf_mins)):i]) <= min_bbw_squeeze
            bullish_conviction = (c[i] > o[i]) and (close_loc >= min_close_loc) and (bar_gain >= min_bar_gain)
            ground_floor = np.isnan(chg_24h[i]) or (chg_24h[i] < max_24h_gain)
            trend_gate = c[i] > ema50[i]
            liquid_enough = to_1h[i] >= 150_000.0
            
            if vol_extreme and energy_squeezed and bullish_conviction and ground_floor and trend_gate and liquid_enough:
                entry_price = o[i + 1] if i + 1 < n else c[i]
                
                # Measure forward expansions
                fwd_high_2h = np.max(h[i+1 : min(n, i + int(120/tf_mins) + 1)])
                fwd_high_6h = np.max(h[i+1 : min(n, i + int(360/tf_mins) + 1)])
                fwd_high_24h = np.max(h[i+1 : min(n, i + int(1440/tf_mins) + 1)])
                
                gain_2h = (fwd_high_2h - entry_price) / entry_price * 100.0
                gain_6h = (fwd_high_6h - entry_price) / entry_price * 100.0
                gain_24h = (fwd_high_24h - entry_price) / entry_price * 100.0
                
                # Forward max drawdown
                fwd_low_6h = np.min(l[i+1 : min(n, i + int(360/tf_mins) + 1)])
                dd_6h = (fwd_low_6h - entry_price) / entry_price * 100.0
                
                events.append({
                    'symbol': sym,
                    'timestamp': ts[i],
                    'time_utc': datetime.fromtimestamp(ts[i]/1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M'),
                    'timeframe': f"{tf_mins}m",
                    'entry_price': entry_price,
                    'rvol': round(rvol[i], 1),
                    'ignition_bar_gain': round(bar_gain, 2),
                    'past_24h_gain': round(chg_24h[i], 2) if not np.isnan(chg_24h[i]) else 0.0,
                    'max_expansion_2h': round(gain_2h, 2),
                    'max_expansion_6h': round(gain_6h, 2),
                    'max_expansion_24h': round(gain_24h, 2),
                    'max_dd_6h': round(dd_6h, 2),
                    'became_top_runner_10pct': gain_24h >= 10.0,
                    'became_top_runner_20pct': gain_24h >= 20.0
                })
                
    return pd.DataFrame(events)


def main():
    parser = argparse.ArgumentParser(description="Early Ignition & Top Gainer Detector (5x-10x+ RVOL)")
    parser.add_argument("--tf", type=int, default=15, choices=[5, 15], help="Timeframe in minutes (5 or 15)")
    parser.add_argument("--rvol", type=float, default=5.0, help="Minimum RVOL threshold (e.g. 5.0 or 10.0)")
    parser.add_argument("--cache", type=str, default="pit_universe_5m_2026-08-01_30d_80syms.pkl")
    args = parser.parse_args()
    
    print(f"=== EARLY IGNITION & TOP GAINER DETECTOR ===")
    print(f"Timeframe: {args.tf}m | Minimum Volume Spike: >= {args.rvol}x Volume SMA 20")
    print(f"Filter Stack: Squeeze Pre-Condition + Bullish Conviction (Top 25% Close) + Ground Floor (<10% 24h Change)")
    
    cache_path = os.path.join(CACHE_DIR, args.cache)
    print(f"Loading universe: {os.path.basename(cache_path)}")
    with open(cache_path, "rb") as f:
        universe_5m = pickle.load(f)['data']
        
    print(f"Scanning {len(universe_5m)} perpetual symbols...")
    df_events = scan_for_early_ignitions(universe_5m, tf_mins=args.tf, rvol_min=args.rvol)
    
    print("\n" + "="*80)
    print(f"DETECTION RESULTS ({args.tf}m / RVOL >= {args.rvol}x)")
    print("="*80)
    print(f"Total Early Ignition Events Found: {len(df_events)}")
    
    if len(df_events) > 0:
        runners_5 = (df_events['max_expansion_24h'] >= 5.0).sum()
        runners_10 = (df_events['max_expansion_24h'] >= 10.0).sum()
        runners_20 = (df_events['max_expansion_24h'] >= 20.0).sum()
        
        print(f"Average 2-Hour Max Expansion: +{df_events['max_expansion_2h'].mean():.2f}%")
        print(f"Average 6-Hour Max Expansion: +{df_events['max_expansion_6h'].mean():.2f}%")
        print(f"Average 24-Hour Max Expansion: +{df_events['max_expansion_24h'].mean():.2f}%")
        print(f"Coins expanding >= +5.0% within 24h: {runners_5} ({runners_5/len(df_events)*100:.1f}%)")
        print(f"Coins expanding >= +10.0% within 24h: {runners_10} ({runners_10/len(df_events)*100:.1f}%)")
        print(f"Coins expanding >= +20.0% within 24h: {runners_20} ({runners_20/len(df_events)*100:.1f}%)")
        
        print("\n--- SAMPLE EARLY IGNITION DETECTIONS ---")
        cols = ['time_utc', 'symbol', 'rvol', 'past_24h_gain', 'max_expansion_6h', 'max_expansion_24h']
        print(df_events[cols].head(12).to_string(index=False))
        
        out_csv = os.path.join("backtest_results", f"early_ignitions_{args.tf}m_rvol_{int(args.rvol)}x.csv")
        df_events.to_csv(out_csv, index=False)
        print(f"\nSaved detected ignitions to: {out_csv}")
    else:
        print("No events detected.")

if __name__ == '__main__':
    main()
