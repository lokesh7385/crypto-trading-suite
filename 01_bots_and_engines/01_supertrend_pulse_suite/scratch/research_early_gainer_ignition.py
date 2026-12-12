#!/usr/bin/env python3
"""
scratch/research_early_gainer_ignition.py
=========================================
Empirical study on 80 liquid Bybit USDT perpetuals:
1. Identify all major pump events (>15% gain over 12-24h window).
2. Analyze the 'Ignition Phase' (T-0 to T+1h):
   - Relative Volume (RVOL)
   - Volatility Expansion (ATR ratio)
   - Volume Turnover ($ traded)
   - Range Compression preceding the move (Bollinger / Keltner squeeze)
   - Early EMA alignment & Supertrend flip
3. Test a prototype 'Early Gainer Ignition Scanner' vs 'Waiting for 24h Top Gainer Board'.
"""

import pickle
import pandas as pd
import numpy as np

def load_data(pkl_path):
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    return data['data']

def analyze_pumps():
    dfs = load_data('data_cache/pit_universe_5m_2026-08-01_14d_80syms.pkl')
    
    events = []
    
    # 288 bars = 24h in 5m candles
    # 12 bars = 1h
    for sym, df in dfs.items():
        if len(df) < 350:
            continue
        
        df = df.copy()
        c = df['close'].values.astype(float)
        h = df['high'].values.astype(float)
        l = df['low'].values.astype(float)
        o = df['open'].values.astype(float)
        v = df['volume'].values.astype(float)
        ts = df['timestamp'].values
        n = len(df)
        
        # Dollar turnover per 5m bar
        turnover = c * v
        
        # 20-period volume SMA
        vol_sma20 = pd.Series(v).rolling(20, min_periods=5).mean().values
        rvol = v / np.where(vol_sma20 > 0, vol_sma20, 1.0)
        
        # 14-period ATR
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        tr[0] = h[0] - l[0]
        atr14 = pd.Series(tr).rolling(14, min_periods=5).mean().values
        
        # Bollinger Bands (20, 2)
        sma20 = pd.Series(c).rolling(20, min_periods=5).mean().values
        std20 = pd.Series(c).rolling(20, min_periods=5).std().values
        bb_upper = sma20 + 2.0 * std20
        bb_lower = sma20 - 2.0 * std20
        bb_width = (bb_upper - bb_lower) / np.where(sma20 > 0, sma20, 1.0)
        
        # Keltner Squeeze detection: BB width in lower 20th percentile of last 100 bars
        bbw_pctile = pd.Series(bb_width).rolling(100, min_periods=20).rank(pct=True).values
        
        # Rolling forward max return over the next 12h (144 bars) and 24h (288 bars)
        for i in range(100, n - 144):
            # Check if this bar begins a significant move:
            # e.g., max high over next 144 bars is >= +15% above current close
            future_max_high = np.max(h[i+1 : min(n, i+145)])
            fwd_max_gain = (future_max_high - c[i]) / c[i] * 100.0
            
            # Check 24h backward change
            past_24h_gain = (c[i] - c[max(0, i-288)]) / c[max(0, i-288)] * 100.0
            
            # If a massive pump is about to occur:
            if fwd_max_gain >= 15.0 and past_24h_gain < 10.0: # Before it becomes a recognized top gainer!
                # Check ignition metrics at this exact bar
                bar_rvol = rvol[i]
                bar_turnover_1h = np.sum(turnover[max(0, i-11):i+1])
                bar_atr_ratio = (h[i] - l[i]) / atr14[i] if atr14[i] > 0 else 1.0
                bar_bbw_pctile = bbw_pctile[i]
                bar_ret_1h = (c[i] - c[max(0, i-12)]) / c[max(0, i-12)] * 100.0
                
                events.append({
                    'symbol': sym,
                    'bar_idx': i,
                    'timestamp': ts[i],
                    'price': c[i],
                    'fwd_max_gain': fwd_max_gain,
                    'past_24h_gain': past_24h_gain,
                    'rvol': bar_rvol,
                    'atr_ratio': bar_atr_ratio,
                    'bbw_pctile': bar_bbw_pctile,
                    'ret_1h': bar_ret_1h,
                    'turnover_1h': bar_turnover_1h
                })

    df_events = pd.DataFrame(events)
    print(f'Total pre-pump ignition observations found: {len(df_events)}')
    if len(df_events) > 0:
        print('\n--- SUMMARY STATISTICS OF EARLY PUMP IGNITIONS ---')
        print(df_events[['fwd_max_gain', 'past_24h_gain', 'rvol', 'atr_ratio', 'bbw_pctile', 'ret_1h', 'turnover_1h']].describe().round(2))
        
        # Sample of specific coins that pumped:
        top_pumps = df_events.sort_values(by='fwd_max_gain', ascending=False).drop_duplicates(subset=['symbol']).head(10)
        print('\n--- TOP PUMPING COINS AND THEIR START CONDITIONS ---')
        for idx, row in top_pumps.iterrows():
            print(f"{row['symbol']}: Max Fwd Gain: +{row['fwd_max_gain']:.1f}% | Past 24h Gain: {row['past_24h_gain']:+.1f}% | RVOL: {row['rvol']:.1f}x | 1h Ret: {row['ret_1h']:+.1f}% | BBW Pctile: {row['bbw_pctile']:.2f}")

if __name__ == '__main__':
    analyze_pumps()
