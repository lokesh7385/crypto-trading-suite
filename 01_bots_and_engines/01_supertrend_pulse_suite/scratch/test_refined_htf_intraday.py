#!/usr/bin/env python3
"""
scratch/test_refined_htf_intraday.py
====================================
Refined study on 5m, 15m, 30m, and 1h:
Applying the 4 Strict Quant Filters:
1. Volatility Squeeze (Bollinger Band Width bottom 20th percentile)
2. Kaufman Efficiency Ratio (ER >= 0.25 to 0.35)
3. RVOL Spike >= 2.5x to 3.5x
4. Stage 1 / Stage 2 Asymmetric Scale-Out (e.g. 50% @ +1.5%, 50% @ +3.5% with Breakeven)
"""

import pickle
import pandas as pd
import numpy as np

def load_data():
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

def test_refined_setup(dfs, tf_mins=15, er_min=0.25, rvol_min=2.5, tp1=0.015, tp2=0.035):
    taker_fee = 0.00055
    slippage = 0.0003
    trades = []
    win_moves = []
    
    for sym, df_5m in dfs.items():
        if len(df_5m) < 500: continue
        df = resample_df(df_5m, tf_mins)
        if len(df) < 100: continue
        
        c = df['close'].values.astype(float)
        h = df['high'].values.astype(float)
        l = df['low'].values.astype(float)
        o = df['open'].values.astype(float)
        v = df['volume'].values.astype(float)
        n = len(df)
        
        # 1. Kaufman ER (period=14)
        change = np.abs(c - np.roll(c, 14))
        volatility = pd.Series(np.abs(np.diff(c, prepend=c[0]))).rolling(14).sum().values
        er = np.where(volatility > 0, change / volatility, 0.0)
        
        # 2. RVOL (20 period)
        vol_sma20 = pd.Series(v).rolling(20, min_periods=5).mean().values
        rvol = v / np.where(vol_sma20 > 0, vol_sma20, 1.0)
        
        # 3. Bollinger Band Width percentile
        sma20 = pd.Series(c).rolling(20, min_periods=5).mean().values
        std20 = pd.Series(c).rolling(20, min_periods=5).std().values
        bb_width = (4.0 * std20) / np.where(sma20 > 0, sma20, 1.0)
        bbw_pctile = pd.Series(bb_width).rolling(40, min_periods=15).rank(pct=True).values
        
        # 4. EMA 50 trend gate
        ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().values
        
        in_trade = False
        entry_p = 0.0
        sl_p = 0.0
        stage1_hit = False
        entry_idx = 0
        
        for i in range(40, n - 15):
            if in_trade:
                bars_held = i - entry_idx
                cur_high = h[i]
                cur_low = l[i]
                cur_close = c[i]
                
                # Check Stage 1 TP
                if not stage1_hit and cur_high >= entry_p * (1.0 + tp1):
                    stage1_hit = True
                    # Ratchet SL to entry + 0.1%
                    sl_p = entry_p * 1.001
                    
                hit_tp2 = cur_high >= entry_p * (1.0 + tp2)
                hit_sl = cur_low <= sl_p
                time_exit = bars_held >= 16 # Timeout
                
                if hit_tp2 or hit_sl or time_exit:
                    if stage1_hit:
                        p1 = entry_p * (1.0 + tp1)
                        p2 = entry_p * (1.0 + tp2) if hit_tp2 else (sl_p if hit_sl else cur_close)
                        avg_exit = 0.5 * p1 + 0.5 * p2
                    else:
                        avg_exit = sl_p if hit_sl else cur_close
                        
                    raw_ret = (avg_exit - entry_p) / entry_p
                    net_ret = raw_ret - (2 * taker_fee) - (2 * slippage)
                    trades.append(net_ret)
                    if net_ret > 0:
                        win_moves.append(raw_ret * 100.0)
                    in_trade = False
            else:
                # Squeeze breakout trigger
                was_squeezed = np.min(bbw_pctile[max(0, i-6):i]) <= 0.30
                is_impulse = (c[i] > o[i]) and ((c[i] - o[i]) / o[i] >= 0.008) and (c[i] > ema50[i])
                er_strong = er[i] >= er_min
                rvol_spike = rvol[i] >= rvol_min
                
                if was_squeezed and is_impulse and er_strong and rvol_spike:
                    in_trade = True
                    stage1_hit = False
                    entry_idx = i + 1
                    entry_p = o[i + 1]
                    sl_p = entry_p * 0.985 # 1.5% SL
                    
    arr = np.array(trades)
    if len(arr) > 0:
        wr = np.mean(arr > 0) * 100.0
        wins = arr[arr > 0].sum()
        losses = abs(arr[arr <= 0].sum())
        pf = wins / losses if losses > 0 else 0
        avg_win_move = np.mean(win_moves) if len(win_moves) > 0 else 0
        print(f"TF={tf_mins}m | ER>={er_min} | RVOL>={rvol_min} | Trades={len(arr)} | WR={wr:.1f}% | PF={pf:.2f} | Avg Win Move=+{avg_win_move:.2f}% (Avg 10x ROI=+{avg_win_move*10:.1f}%)")
    else:
        print(f"TF={tf_mins}m: No trades")

if __name__ == '__main__':
    dfs = load_data()
    print("=== GRID SEARCH ON 5m, 15m, 30m, 1h WITH ASYMMETRIC SCALE-OUT ===")
    for tf in [5, 15, 30, 60]:
        for er_val in [0.25, 0.35]:
            for rvol_val in [2.5, 3.5]:
                test_refined_setup(dfs, tf_mins=tf, er_min=er_val, rvol_min=rvol_val, tp1=0.012, tp2=0.035)
