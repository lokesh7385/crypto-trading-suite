#!/usr/bin/env python3
"""
scratch/test_intraday_htf_65_85_winrate.py
=========================================
Empirical study on 5m, 15m, 30m, and 1h intraday strategies.
Goal: Find strategies with 65% - 85% Win Rate and >= 2.0% Price Move (+20% with 10x leverage).

Candidate Archetypes tested:
1. 15m Pullback Dip-Bounce: 1h Macro Trend + 15m Pullback to EMA 50 / Supertrend + Bullish Rejection
2. 5m Squeeze Breakout: 30m Macro Trend + 5m Volatility Squeeze (BBW < 25%) + RVOL >= 2.5x
3. 15m Dual Supertrend Trend Gate: 15m Fast ST (10, 1.5) + Slow ST (14, 3.0) + EMA 200 Macro Gate
4. 1h Macro Impulse: 1h EMA 20/50 Cross + Vol Spike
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

def test_15m_pullback_dip_bounce(dfs):
    """
    Strategy 1: 15m Pullback Dip-Bounce in 1h Uptrend
    Target: +2.0% TP (+20% @ 10x), SL = 1.0%
    """
    taker_fee = 0.00055
    slippage = 0.0003
    trades = []
    
    for sym, df_5m in dfs.items():
        if len(df_5m) < 500: continue
        df_15m = resample_df(df_5m, 15)
        if len(df_15m) < 150: continue
        
        c = df_15m['close'].values.astype(float)
        h = df_15m['high'].values.astype(float)
        l = df_15m['low'].values.astype(float)
        o = df_15m['open'].values.astype(float)
        v = df_15m['volume'].values.astype(float)
        n = len(df_15m)
        
        # 15m indicators
        ema20 = pd.Series(c).ewm(span=20, adjust=False).mean().values
        ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().values
        ema200 = pd.Series(c).ewm(span=200, adjust=False).mean().values
        
        # 1h EMA 50 (resampled or approximated by span 200 on 15m)
        macro_bull = (c > ema200) & (ema50 > ema200)
        
        # RSI 14
        delta = pd.Series(c).diff()
        gain = (delta.where(delta > 0, 0)).ewm(alpha=1/14, adjust=False).mean()
        loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/14, adjust=False).mean()
        rs = gain / (loss.replace(0, 1e-9))
        rsi = (100 - (100 / (1 + rs))).values
        
        in_trade = False
        entry_p = 0.0
        sl_p = 0.0
        tp_p = 0.0
        entry_idx = 0
        
        for i in range(50, n - 15):
            if in_trade:
                bars_held = i - entry_idx
                cur_high = h[i]
                cur_low = l[i]
                cur_close = c[i]
                
                hit_tp = cur_high >= tp_p
                hit_sl = cur_low <= sl_p
                time_exit = bars_held >= 20 # 5 hours timeout
                
                if hit_tp or hit_sl or time_exit:
                    exit_p = tp_p if hit_tp else (sl_p if hit_sl else cur_close)
                    ret = (exit_p - entry_p) / entry_p - (2 * taker_fee) - (2 * slippage)
                    trades.append(ret)
                    in_trade = False
            else:
                # Signal: Macro Bull + Pullback to EMA 50 + Bullish Rejection
                # Price dipped near or below EMA 50 within last 3 bars, but Close > EMA 50
                dipped = (l[i-1] <= ema50[i-1] * 1.005) or (l[i] <= ema50[i] * 1.005)
                bounce = (c[i] > o[i]) and (c[i] > ema50[i]) and (c[i] >= (h[i] + l[i]) / 2)
                rsi_oversold_recovery = (rsi[i-1] < 45) and (rsi[i] >= 42)
                
                if macro_bull[i] and dipped and bounce and rsi_oversold_recovery:
                    in_trade = True
                    entry_idx = i + 1
                    entry_p = o[i + 1]
                    # TP = +2.0% price move (+20% with 10x)
                    tp_p = entry_p * 1.020
                    # SL = 1.0% below entry (or under pullback low)
                    sl_p = max(min(l[i], l[i-1]) * 0.998, entry_p * 0.990)
                    
    arr = np.array(trades)
    if len(arr) > 0:
        wr = np.mean(arr > 0) * 100.0
        pf = arr[arr > 0].sum() / abs(arr[arr <= 0].sum()) if np.sum(arr <= 0) != 0 else 0
        print(f"1. 15m Dip-Bounce: Trades={len(arr)} | Win Rate={wr:.1f}% | PF={pf:.2f} | Avg Trade={arr.mean()*100:+.2f}%")
    else:
        print("1. 15m Dip-Bounce: No trades found")

def test_15m_dual_supertrend_with_macro(dfs):
    """
    Strategy 2: 15m Dual Supertrend + 1h Trend Alignment
    Target: +2.0% TP (+20% @ 10x), SL = 1.2%
    """
    taker_fee = 0.00055
    slippage = 0.0003
    trades = []
    
    for sym, df_5m in dfs.items():
        if len(df_5m) < 500: continue
        df_15m = resample_df(df_5m, 15)
        if len(df_15m) < 150: continue
        
        c = df_15m['close'].values.astype(float)
        h = df_15m['high'].values.astype(float)
        l = df_15m['low'].values.astype(float)
        o = df_15m['open'].values.astype(float)
        v = df_15m['volume'].values.astype(float)
        n = len(df_15m)
        
        # EMA 100 on 15m (~25h trend gate)
        ema100 = pd.Series(c).ewm(span=100, adjust=False).mean().values
        
        # ATR 14
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        tr[0] = h[0] - l[0]
        atr14 = pd.Series(tr).rolling(14, min_periods=5).mean().values
        
        # Supertrend (10, 2.0)
        hl2 = (h + l) / 2.0
        upper_band = hl2 + 2.0 * atr14
        lower_band = hl2 - 2.0 * atr14
        st_dir = np.ones(n)
        for i in range(1, n):
            if c[i] > upper_band[i-1]:
                st_dir[i] = 1
            elif c[i] < lower_band[i-1]:
                st_dir[i] = -1
            else:
                st_dir[i] = st_dir[i-1]
                
        # Volume filter
        vol_sma20 = pd.Series(v).rolling(20, min_periods=5).mean().values
        rvol = v / np.where(vol_sma20 > 0, vol_sma20, 1.0)
        
        in_trade = False
        entry_p = 0.0
        sl_p = 0.0
        tp_p = 0.0
        entry_idx = 0
        
        for i in range(50, n - 15):
            if in_trade:
                bars_held = i - entry_idx
                cur_high = h[i]
                cur_low = l[i]
                cur_close = c[i]
                
                hit_tp = cur_high >= tp_p
                hit_sl = cur_low <= sl_p
                time_exit = bars_held >= 24 # 6 hours timeout
                
                if hit_tp or hit_sl or time_exit:
                    exit_p = tp_p if hit_tp else (sl_p if hit_sl else cur_close)
                    ret = (exit_p - entry_p) / entry_p - (2 * taker_fee) - (2 * slippage)
                    trades.append(ret)
                    in_trade = False
            else:
                # Trigger: ST flips from -1 to 1, while Close > EMA 100, and RVOL >= 1.5
                st_flip = (st_dir[i-1] == -1) and (st_dir[i] == 1)
                macro_bull = c[i] > ema100[i]
                vol_ok = rvol[i] >= 1.5
                
                if st_flip and macro_bull and vol_ok:
                    in_trade = True
                    entry_idx = i + 1
                    entry_p = o[i + 1]
                    tp_p = entry_p * 1.020 # +2.0% Price (+20% @ 10x)
                    sl_p = entry_p * 0.988 # 1.2% SL
                    
    arr = np.array(trades)
    if len(arr) > 0:
        wr = np.mean(arr > 0) * 100.0
        pf = arr[arr > 0].sum() / abs(arr[arr <= 0].sum()) if np.sum(arr <= 0) != 0 else 0
        print(f"2. 15m Supertrend Flip: Trades={len(arr)} | Win Rate={wr:.1f}% | PF={pf:.2f} | Avg Trade={arr.mean()*100:+.2f}%")
    else:
        print("2. 15m Supertrend Flip: No trades found")

def test_1h_macro_breakout(dfs):
    """
    Strategy 3: 1-Hour Macro Impulse Wave
    Target: +2.5% TP (+25% @ 10x), SL = 1.2%
    """
    taker_fee = 0.00055
    slippage = 0.0003
    trades = []
    
    for sym, df_5m in dfs.items():
        if len(df_5m) < 1000: continue
        df_1h = resample_df(df_5m, 60)
        if len(df_1h) < 60: continue
        
        c = df_1h['close'].values.astype(float)
        h = df_1h['high'].values.astype(float)
        l = df_1h['low'].values.astype(float)
        o = df_1h['open'].values.astype(float)
        v = df_1h['volume'].values.astype(float)
        n = len(df_1h)
        
        ema20 = pd.Series(c).ewm(span=20, adjust=False).mean().values
        ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().values
        
        vol_sma10 = pd.Series(v).rolling(10, min_periods=3).mean().values
        rvol = v / np.where(vol_sma10 > 0, vol_sma10, 1.0)
        
        in_trade = False
        entry_p = 0.0
        sl_p = 0.0
        tp_p = 0.0
        entry_idx = 0
        
        for i in range(25, n - 8):
            if in_trade:
                bars_held = i - entry_idx
                cur_high = h[i]
                cur_low = l[i]
                cur_close = c[i]
                
                hit_tp = cur_high >= tp_p
                hit_sl = cur_low <= sl_p
                time_exit = bars_held >= 12 # 12 hours timeout
                
                if hit_tp or hit_sl or time_exit:
                    exit_p = tp_p if hit_tp else (sl_p if hit_sl else cur_close)
                    ret = (exit_p - entry_p) / entry_p - (2 * taker_fee) - (2 * slippage)
                    trades.append(ret)
                    in_trade = False
            else:
                # Trigger: EMA 20 > EMA 50, Bar is green with high volume and breaks 20-bar High
                is_bull = ema20[i] > ema50[i]
                breakout_20 = c[i] >= np.max(h[max(0, i-20):i])
                vol_ok = rvol[i] >= 1.8
                
                if is_bull and breakout_20 and vol_ok:
                    in_trade = True
                    entry_idx = i + 1
                    entry_p = o[i + 1]
                    tp_p = entry_p * 1.025 # +2.5% Price (+25% @ 10x)
                    sl_p = entry_p * 0.988 # 1.2% SL
                    
    arr = np.array(trades)
    if len(arr) > 0:
        wr = np.mean(arr > 0) * 100.0
        pf = arr[arr > 0].sum() / abs(arr[arr <= 0].sum()) if np.sum(arr <= 0) != 0 else 0
        print(f"3. 1h Macro Breakout: Trades={len(arr)} | Win Rate={wr:.1f}% | PF={pf:.2f} | Avg Trade={arr.mean()*100:+.2f}%")
    else:
        print("3. 1h Macro Breakout: No trades found")

if __name__ == '__main__':
    print("Loading 80-symbol 30-day dataset...")
    dfs = load_data()
    print("Running HTF Intraday Backtests...")
    test_15m_pullback_dip_bounce(dfs)
    test_15m_dual_supertrend_with_macro(dfs)
    test_1h_macro_breakout(dfs)
