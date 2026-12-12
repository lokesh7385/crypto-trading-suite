#!/usr/bin/env python3
"""
Diagnostic: What generates high accuracy on 15m/1h timeframes?
Let's test candidate sniper entry triggers:
1. Fresh 15m Supertrend Flip (when 1h is Bullish)
2. 15m RSI Oversold Pullback Reversal (15m RSI dipped < 40 and crosses back > 45 while 1h Bullish)
3. 15m Donchian 20-period Breakout with Volume Expansion (Break of resistance in 1h trend)
4. 15m EMA 9 / EMA 21 Cross with 1h Trend Alignment
5. 1h Macro Supertrend Flip (HTF primary impulse)
"""
import pickle
import numpy as np
import pandas as pd

def resample_ohlcv(df_1m, rule='15min'):
    df = df_1m.copy()
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    agg_dict = {
        'timestamp': 'first',
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }
    return df.set_index('datetime').resample(rule).agg(agg_dict).dropna().reset_index(drop=True)

def calc_supertrend(df, period=10, multiplier=3.0):
    hl2 = (df['high'] + df['low']) / 2.0
    tr = np.maximum(df['high'] - df['low'], 
            np.maximum(abs(df['high'] - df['close'].shift(1)), 
                       abs(df['low'] - df['close'].shift(1))))
    atr = tr.ewm(span=period, adjust=False).mean()
    
    basic_upper = hl2 + (multiplier * atr)
    basic_lower = hl2 - (multiplier * atr)
    
    n = len(df)
    c = df['close'].values
    st = np.zeros(n)
    st_dir = np.zeros(n, dtype=int)
    
    fu = basic_upper.values.copy()
    fl = basic_lower.values.copy()
    
    for i in range(1, n):
        if c[i-1] <= fu[i-1]: fu[i] = min(fu[i], fu[i-1])
        if c[i-1] >= fl[i-1]: fl[i] = max(fl[i], fl[i-1])
            
        if st_dir[i-1] == 1:
            if c[i] < fl[i]:
                st_dir[i] = -1
                st[i] = fu[i]
            else:
                st_dir[i] = 1
                st[i] = fl[i]
        else:
            if c[i] > fu[i]:
                st_dir[i] = 1
                st[i] = fl[i]
            else:
                st_dir[i] = -1
                st[i] = fu[i]
    return st, st_dir, atr.values

def calc_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

cache_path = 'data_cache/pit_universe_1m_2026-06-01_113d_30syms.pkl'
print("Loading data...")
with open(cache_path, 'rb') as f:
    pkg = pickle.load(f)
raw_data = pkg['data']

print("Resampling and computing indicators...")
sym_data = {}
for sym, df_1m in raw_data.items():
    if len(df_1m) < 2880: continue
    df_15m = resample_ohlcv(df_1m, '15min')
    df_1h = resample_ohlcv(df_1m, '1h')
    
    # 1h
    st_1h, dir_1h, _ = calc_supertrend(df_1h, 10, 3.0)
    ema50_1h = df_1h['close'].ewm(span=50, adjust=False).mean()
    df_1h['dir_1h'] = dir_1h
    df_1h['ema50_1h'] = ema50_1h
    df_1h_shifted = df_1h.shift(1)
    df_1h_shifted['timestamp'] = df_1h['timestamp']
    
    # 15m
    st_15m_fast, dir_15m_fast, atr_15m = calc_supertrend(df_15m, 10, 2.0)
    st_15m_slow, dir_15m_slow, _ = calc_supertrend(df_15m, 14, 3.0)
    ema9_15m = df_15m['close'].ewm(span=9, adjust=False).mean()
    ema21_15m = df_15m['close'].ewm(span=21, adjust=False).mean()
    rsi_15m = calc_rsi(df_15m['close'], 14)
    vol_ma = df_15m['volume'].rolling(20).mean()
    donchian_high = df_15m['high'].shift(1).rolling(20).max()
    
    df_15m['dir_fast'] = dir_15m_fast
    df_15m['st_fast'] = st_15m_fast
    df_15m['dir_slow'] = dir_15m_slow
    df_15m['st_slow'] = st_15m_slow
    df_15m['ema9'] = ema9_15m
    df_15m['ema21'] = ema21_15m
    df_15m['rsi'] = rsi_15m
    df_15m['vol_ma'] = vol_ma
    df_15m['donchian_high'] = donchian_high
    df_15m['atr'] = atr_15m
    
    df_15m['datetime'] = pd.to_datetime(df_15m['timestamp'], unit='ms', utc=True)
    df_1h_shifted['datetime'] = pd.to_datetime(df_1h_shifted['timestamp'], unit='ms', utc=True)
    
    merged = pd.merge_asof(
        df_15m.sort_values('datetime'),
        df_1h_shifted[['datetime', 'dir_1h', 'ema50_1h']].sort_values('datetime'),
        on='datetime',
        direction='backward'
    )
    sym_data[sym] = merged.dropna().reset_index(drop=True)

print(f"Resampled {len(sym_data)} symbols.")

# Let's test forward MFE (Maximum Favorable Excursion) and MAE (Maximum Adverse Excursion)
# over next 4 to 32 bars (1h to 8h) for each candidate setup:
setups = ['1. Fresh 15m ST Flip + 1h Bull', 
          '2. Fresh 15m RSI Pullback Reversal + 1h Bull', 
          '3. 15m 20-bar Breakout + Vol + 1h Bull',
          '4. 15m EMA 9/21 Golden Cross + 1h Bull']

stats = {s: [] for s in setups}

for sym, df in sym_data.items():
    c = df['close'].values
    h = df['high'].values
    l = df['low'].values
    o = df['open'].values
    dir_fast = df['dir_fast'].values
    dir_slow = df['dir_slow'].values
    dir_1h = df['dir_1h'].values
    ema50_1h = df['ema50_1h'].values
    rsi = df['rsi'].values
    vol = df['volume'].values
    vol_ma = df['vol_ma'].values
    dh = df['donchian_high'].values
    ema9 = df['ema9'].values
    ema21 = df['ema21'].values
    
    n = len(df)
    for i in range(25, n - 32):
        if dir_1h[i] != 1 or c[i] < ema50_1h[i]: continue
        
        # Candidate 1: Fresh 15m ST Flip
        if dir_fast[i] == 1 and dir_fast[i-1] == -1 and dir_slow[i] == 1:
            # Look forward 32 bars (8 hours)
            fwd_high = np.max(h[i+1:i+33])
            fwd_low = np.min(l[i+1:i+33])
            mfe = (fwd_high - c[i]) / c[i] * 100.0
            mae = (c[i] - fwd_low) / c[i] * 100.0
            stats['1. Fresh 15m ST Flip + 1h Bull'].append({'mfe': mfe, 'mae': mae})
            
        # Candidate 2: RSI Pullback Reversal (RSI was < 40 in past 3 bars, now crosses > 45)
        if any(rsi[i-3:i] < 40) and rsi[i] > 45 and rsi[i-1] <= 45 and dir_slow[i] == 1:
            fwd_high = np.max(h[i+1:i+33])
            fwd_low = np.min(l[i+1:i+33])
            mfe = (fwd_high - c[i]) / c[i] * 100.0
            mae = (c[i] - fwd_low) / c[i] * 100.0
            stats['2. Fresh 15m RSI Pullback Reversal + 1h Bull'].append({'mfe': mfe, 'mae': mae})
            
        # Candidate 3: Donchian 20-bar Breakout with Volume Expansion
        if c[i] > dh[i] and c[i-1] <= dh[i-1] and vol[i] > 1.5 * vol_ma[i]:
            fwd_high = np.max(h[i+1:i+33])
            fwd_low = np.min(l[i+1:i+33])
            mfe = (fwd_high - c[i]) / c[i] * 100.0
            mae = (c[i] - fwd_low) / c[i] * 100.0
            stats['3. 15m 20-bar Breakout + Vol + 1h Bull'].append({'mfe': mfe, 'mae': mae})

        # Candidate 4: EMA 9/21 Golden Cross
        if ema9[i] > ema21[i] and ema9[i-1] <= ema21[i-1] and dir_slow[i] == 1:
            fwd_high = np.max(h[i+1:i+33])
            fwd_low = np.min(l[i+1:i+33])
            mfe = (fwd_high - c[i]) / c[i] * 100.0
            mae = (c[i] - fwd_low) / c[i] * 100.0
            stats['4. 15m EMA 9/21 Golden Cross + 1h Bull'].append({'mfe': mfe, 'mae': mae})

print("\n--- FORWARD MFE / MAE ANALYSIS (NEXT 8 HOURS) ---")
for name, data in stats.items():
    if not data: continue
    df_s = pd.DataFrame(data)
    count = len(df_s)
    # Win rate if TP is +2.5% and SL is -1.5%
    wins_2_5 = len(df_s[(df_s['mfe'] >= 2.5) & (df_s['mae'] < 1.5)])
    wr_2_5 = wins_2_5 / count * 100.0
    # Win rate if TP is +3.5% and SL is -1.8%
    wins_3_5 = len(df_s[(df_s['mfe'] >= 3.5) & (df_s['mae'] < 1.8)])
    wr_3_5 = wins_3_5 / count * 100.0
    # Average MFE (peak profit)
    avg_mfe = df_s['mfe'].mean()
    # Moves >= 5%
    moves_5 = len(df_s[df_s['mfe'] >= 5.0])
    # Moves >= 10%
    moves_10 = len(df_s[df_s['mfe'] >= 10.0])
    print(f"\n{name} (Samples: {count})")
    print(f"  Avg Peak Move (MFE): +{avg_mfe:.2f}%")
    print(f"  Hits +2.5% before -1.5% SL: {wr_2_5:.1f}% ({wins_2_5}/{count})")
    print(f"  Hits +3.5% before -1.8% SL: {wr_3_5:.1f}% ({wins_3_5}/{count})")
    print(f"  Big Moves >= 5.0%: {moves_5} ({moves_5/count*100:.1f}%) | Moves >= 10.0%: {moves_10} ({moves_10/count*100:.1f}%)")
