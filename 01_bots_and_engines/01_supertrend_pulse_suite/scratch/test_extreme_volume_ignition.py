#!/usr/bin/env python3
"""
scratch/test_extreme_volume_ignition.py
======================================
Empirical Investigation: Extreme Volume Ignition (5x to 10x+ Volume SMA 20)
Across 80 Liquid Perpetuals on 5m and 15m Timeframes.

Objectives:
1. Identify all 5m and 15m candles where Volume >= 5.0x and >= 10.0x SMA(Volume, 20).
2. Measure:
   - What percentage of these became massive runners (> +10%, > +20%, > +50%)?
   - How does Ground-Floor positioning (24h Change < 10%) vs Overheated (24h Change > 20%) impact results?
   - How does Close Location (Upper 25% Bullish close vs Long Upper Wick) differentiate Ignitions from Climax Dumps?
3. Backtest an executable 'Extreme Volume Ignition Strategy'.
"""

import pickle
import pandas as pd
import numpy as np

def load_universe():
    with open('data_cache/pit_universe_5m_2026-08-01_30d_80syms.pkl', 'rb') as f:
        return pickle.load(f)['data']

def resample_df(df_5m, tf_mins):
    if tf_mins == 5:
        return df_5m.copy()
    df = df_5m.copy()
    df['dt'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    df.set_index('dt', inplace=True)
    agg = {'timestamp': 'first', 'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
    res = df.resample(f'{tf_mins}min').agg(agg).dropna().reset_index(drop=True)
    return res

def analyze_extreme_volume_ignitions(tf_mins=5, rvol_threshold=5.0):
    dfs_5m = load_universe()
    events = []
    
    bars_per_day = int(1440 / tf_mins)
    
    for sym, df_5m in dfs_5m.items():
        if len(df_5m) < 400: continue
        df = resample_df(df_5m, tf_mins)
        if len(df) < 100: continue
        
        c = df['close'].values.astype(float)
        h = df['high'].values.astype(float)
        l = df['low'].values.astype(float)
        o = df['open'].values.astype(float)
        v = df['volume'].values.astype(float)
        ts = df['timestamp'].values
        n = len(df)
        
        # Volume SMA 20 & RVOL
        vol_sma20 = pd.Series(v).rolling(20, min_periods=5).mean().values
        rvol = v / np.where(vol_sma20 > 0, vol_sma20, 1.0)
        
        # 24h past return
        chg_24h = pd.Series(c).pct_change(periods=bars_per_day).values * 100.0
        
        # Bollinger Bands Width (20, 2)
        sma20 = pd.Series(c).rolling(20, min_periods=5).mean().values
        std20 = pd.Series(c).rolling(20, min_periods=5).std().values
        bb_width = (4.0 * std20) / np.where(sma20 > 0, sma20, 1.0)
        bbw_pctile = pd.Series(bb_width).rolling(40, min_periods=10).rank(pct=True).values
        
        for i in range(25, n - 48): # need forward 48 bars (4h or 12h)
            if rvol[i] >= rvol_threshold:
                bar_rng = h[i] - l[i]
                close_loc = (c[i] - l[i]) / bar_rng if bar_rng > 0 else 0.5
                bar_gain = (c[i] - o[i]) / o[i] * 100.0
                
                # Forward max expansions
                fwd_high_1h = np.max(h[i+1 : min(n, i + int(60/tf_mins) + 1)])
                fwd_high_4h = np.max(h[i+1 : min(n, i + int(240/tf_mins) + 1)])
                fwd_high_12h = np.max(h[i+1 : min(n, i + int(720/tf_mins) + 1)])
                
                fwd_gain_1h = (fwd_high_1h - c[i]) / c[i] * 100.0
                fwd_gain_4h = (fwd_high_4h - c[i]) / c[i] * 100.0
                fwd_gain_12h = (fwd_high_12h - c[i]) / c[i] * 100.0
                
                # Forward min drawdown (risk)
                fwd_low_4h = np.min(l[i+1 : min(n, i + int(240/tf_mins) + 1)])
                fwd_dd_4h = (fwd_low_4h - c[i]) / c[i] * 100.0
                
                events.append({
                    'symbol': sym,
                    'timestamp': ts[i],
                    'tf': f"{tf_mins}m",
                    'rvol': rvol[i],
                    'bar_gain': bar_gain,
                    'close_loc': close_loc,
                    'chg_24h': chg_24h[i],
                    'bbw_pctile': bbw_pctile[i],
                    'fwd_gain_1h': fwd_gain_1h,
                    'fwd_gain_4h': fwd_gain_4h,
                    'fwd_gain_12h': fwd_gain_12h,
                    'fwd_dd_4h': fwd_dd_4h
                })
                
    return pd.DataFrame(events)

def backtest_extreme_ignition_strategy(tf_mins=5, rvol_min=5.0, tp_pct=0.03, sl_pct=0.015):
    """
    Backtest the Extreme Volume Ignition strategy:
    Entry: Next open after Volume >= rvol_min * SMA20, Close > Open, Close Loc >= 0.70, Past 24h Change < 10%
    """
    dfs_5m = load_universe()
    taker_fee = 0.00055
    slippage = 0.0003
    trades = []
    
    bars_per_day = int(1440 / tf_mins)
    
    for sym, df_5m in dfs_5m.items():
        if len(df_5m) < 400: continue
        df = resample_df(df_5m, tf_mins)
        if len(df) < 100: continue
        
        c = df['close'].values.astype(float)
        h = df['high'].values.astype(float)
        l = df['low'].values.astype(float)
        o = df['open'].values.astype(float)
        v = df['volume'].values.astype(float)
        n = len(df)
        
        vol_sma20 = pd.Series(v).rolling(20, min_periods=5).mean().values
        rvol = v / np.where(vol_sma20 > 0, vol_sma20, 1.0)
        chg_24h = pd.Series(c).pct_change(periods=bars_per_day).values * 100.0
        
        in_trade = False
        entry_idx = 0
        entry_p = 0.0
        sl_p = 0.0
        tp_p = 0.0
        
        for i in range(25, n - 20):
            if in_trade:
                bars_held = i - entry_idx
                cur_high = h[i]
                cur_low = l[i]
                cur_close = c[i]
                
                hit_tp = cur_high >= tp_p
                hit_sl = cur_low <= sl_p
                time_exit = bars_held >= 24 # timeout
                
                if hit_tp or hit_sl or time_exit:
                    exit_p = tp_p if hit_tp else (sl_p if hit_sl else cur_close)
                    raw_ret = (exit_p - entry_p) / entry_p
                    net_ret = raw_ret - (2 * taker_fee) - (2 * slippage)
                    max_expansion = (np.max(h[entry_idx : i+1]) - entry_p) / entry_p * 100.0
                    trades.append({
                        'net_ret': net_ret,
                        'max_expansion': max_expansion,
                        'hit_tp': hit_tp
                    })
                    in_trade = False
            else:
                bar_rng = h[i] - l[i]
                close_loc = (c[i] - l[i]) / bar_rng if bar_rng > 0 else 0.5
                is_bullish = c[i] > o[i]
                not_overheated = np.isnan(chg_24h[i]) or (chg_24h[i] < 10.0)
                
                is_ignition = (rvol[i] >= rvol_min) and is_bullish and (close_loc >= 0.70) and not_overheated
                
                if is_ignition:
                    in_trade = True
                    entry_idx = i + 1
                    entry_p = o[i + 1]
                    tp_p = entry_p * (1.0 + tp_pct)
                    # SL placed below ignition bar low or capped at sl_pct
                    sl_p = max(l[i] * 0.998, entry_p * (1.0 - sl_pct))
                    
    df_t = pd.DataFrame(trades)
    return df_t

if __name__ == '__main__':
    print("=== EMPIRICAL ANALYSIS: EXTREME VOLUME IGNITION (5x to 10x+ SMA 20) ===")
    
    for tf in [5, 15]:
        for rv in [5.0, 10.0]:
            df_ev = analyze_extreme_volume_ignitions(tf_mins=tf, rvol_threshold=rv)
            print(f"\n--- TIMEFRAME: {tf}m | RVOL >= {rv}x (Found {len(df_ev)} Events) ---")
            
            # Ground floor vs Overheated
            gf = df_ev[df_ev['chg_24h'] < 10.0]
            oh = df_ev[df_ev['chg_24h'] >= 25.0]
            
            print(f"Ground-Floor Events (<10% 24h gain): {len(gf)} | Overheated Climax Events (>=25% 24h gain): {len(oh)}")
            
            if len(gf) > 0:
                print(f"Ground-Floor 4h Max Expansion: Mean = +{gf['fwd_gain_4h'].mean():.2f}% | Median = +{gf['fwd_gain_4h'].median():.2f}%")
                print(f"Ground-Floor 12h Max Expansion: Mean = +{gf['fwd_gain_12h'].mean():.2f}% | Moves >= 10%: {(gf['fwd_gain_12h'] >= 10.0).sum()} ({(gf['fwd_gain_12h'] >= 10.0).mean()*100:.1f}%)")
            if len(oh) > 0:
                print(f"Overheated 4h Max Expansion: Mean = +{oh['fwd_gain_4h'].mean():.2f}% | Overheated 4h Max Drawdown: Mean = {oh['fwd_dd_4h'].mean():.2f}%")
                
    print("\n" + "="*80)
    print("BACKTEST: EXTREME VOLUME IGNITION SCANNER STRATEGY")
    print("="*80)
    for tf in [5, 15]:
        for rv in [5.0, 8.0, 10.0]:
            for tp in [0.020, 0.030, 0.050]:
                df_res = backtest_extreme_ignition_strategy(tf_mins=tf, rvol_min=rv, tp_pct=tp, sl_pct=0.015)
                if len(df_res) > 0:
                    arr = df_res['net_ret'].values
                    wr = np.mean(arr > 0) * 100.0
                    wins = arr[arr > 0].sum()
                    losses = abs(arr[arr <= 0].sum())
                    pf = wins / losses if losses > 0 else 0
                    print(f"TF={tf}m | RVOL>={rv}x | Target TP=+{tp*100:.1f}% (+{tp*1000:.0f}% @ 10x) | Trades={len(arr)} | WR={wr:.1f}% | PF={pf:.2f} | Max Exp Avg=+{df_res['max_expansion'].mean():.1f}%")
