#!/usr/bin/env python3
"""
indicators_bigbeluga.py
=======================
Python conversion of BigBeluga TradingView indicators:
1. Two-Pole Oscillator [BigBeluga]
2. Volumatic Variable Index Dynamic Average (VIDYA) [BigBeluga]

Faithfully ported from PineScript v6.
"""

import numpy as np
import pandas as pd


def two_pole_oscillator(df: pd.DataFrame, length: int = 15) -> pd.DataFrame:
    """
    Computes the Two-Pole Oscillator [BigBeluga].
    
    Inputs:
        df: DataFrame with 'high', 'low', 'close'
        length: Two-pole filter length (default: 15)
        
    Returns:
        DataFrame with columns:
        - two_p: Two-pole smoothed oscillator value
        - two_pp: two_p lagged by 4 bars (two_p[4])
        - area: 100-period SMA of (high - low)
        - buy_line: low - area at signal
        - sell_line: high + area at signal
        - buy_signal: crossover(two_p, two_pp) and two_p < 0
        - sell_signal: crossunder(two_p, two_pp) and two_p > 0
        - buy_signal_strict: crossover(two_p, two_pp) and two_p < -0.5
        - sell_signal_strict: crossunder(two_p, two_pp) and two_p > 0.5
    """
    c = df['close'].values.astype(float)
    h = df['high'].values.astype(float)
    l = df['low'].values.astype(float)
    n = len(df)
    
    # 1. sma1 = ta.sma(close, 25)
    sma1 = pd.Series(c).rolling(25, min_periods=25).mean().values
    
    # 2. sma_n1 = ((close - sma1) - ta.sma(close - sma1, 25)) / ta.stdev(close - sma1, 25)
    diff = c - sma1
    sma_diff = pd.Series(diff).rolling(25, min_periods=25).mean().values
    stdev_diff = pd.Series(diff).rolling(25, min_periods=25).std(ddof=0).values
    
    with np.errstate(divide='ignore', invalid='ignore'):
        sma_n1 = np.where(stdev_diff > 1e-12, (diff - sma_diff) / stdev_diff, 0.0)
    
    # 3. area = ta.sma(high - low, 100)
    area = pd.Series(h - l).rolling(100, min_periods=25).mean().values
    
    # 4. Two-pole smooth filter function
    # alpha = 2.0 / (length + 1)
    alpha = 2.0 / (length + 1)
    smooth1 = np.zeros(n, dtype=float)
    smooth2 = np.zeros(n, dtype=float)
    
    # Initialize at first non-nan
    valid_mask = ~np.isnan(sma_n1)
    if not np.any(valid_mask):
        return pd.DataFrame(index=df.index)
    first_idx = np.where(valid_mask)[0][0]
    
    s1 = sma_n1[first_idx]
    s2 = s1
    smooth1[:first_idx] = np.nan
    smooth2[:first_idx] = np.nan
    smooth1[first_idx] = s1
    smooth2[first_idx] = s2
    
    for i in range(first_idx + 1, n):
        val = sma_n1[i]
        if np.isnan(val):
            smooth1[i] = s1
            smooth2[i] = s2
        else:
            s1 = (1.0 - alpha) * s1 + alpha * val
            s2 = (1.0 - alpha) * s2 + alpha * s1
            smooth1[i] = s1
            smooth2[i] = s2
            
    two_p = smooth2
    # two_pp = two_p[4]
    two_pp = np.full(n, np.nan, dtype=float)
    two_pp[4:] = two_p[:-4]
    
    # Crossovers
    crossover = np.zeros(n, dtype=bool)
    crossunder = np.zeros(n, dtype=bool)
    
    for i in range(1, n):
        if not np.isnan(two_p[i]) and not np.isnan(two_pp[i]) and not np.isnan(two_p[i-1]) and not np.isnan(two_pp[i-1]):
            crossover[i] = (two_p[i] > two_pp[i]) and (two_p[i-1] <= two_pp[i-1])
            crossunder[i] = (two_p[i] < two_pp[i]) and (two_p[i-1] >= two_pp[i-1])
            
    buy_signal = crossover & (two_p < 0.0)
    sell_signal = crossunder & (two_p > 0.0)
    buy_signal_strict = crossover & (two_p < -0.5)
    sell_signal_strict = crossunder & (two_p > 0.5)
    
    buy_line = l - area
    sell_line = h + area
    
    res = pd.DataFrame({
        'two_p': two_p,
        'two_pp': two_pp,
        'area': area,
        'buy_line': buy_line,
        'sell_line': sell_line,
        'crossover': crossover,
        'crossunder': crossunder,
        'buy_signal': buy_signal,
        'sell_signal': sell_signal,
        'buy_signal_strict': buy_signal_strict,
        'sell_signal_strict': sell_signal_strict
    }, index=df.index)
    
    return res


def volumatic_vidya(
    df: pd.DataFrame,
    vidya_length: int = 34,
    vidya_momentum: int = 20,
    band_distance: float = 2.0,
    atr_length: int = 200,
    smooth_length: int = 15
) -> pd.DataFrame:
    """
    Computes Volumatic Variable Index Dynamic Average (VIDYA) [BigBeluga].
    
    Inputs:
        df: DataFrame with 'open', 'high', 'low', 'close', 'volume'
        vidya_length: Length for VIDYA calculation (default: 34)
        vidya_momentum: Momentum length for CMO (default: 20)
        band_distance: Multiplier for ATR bands (default: 2.0)
        atr_length: ATR period (default: 200)
        smooth_length: Final SMA smoothing period of VIDYA (default: 15)
        
    Returns:
        DataFrame with columns:
        - vidya: Smoothed VIDYA line
        - upper_band: vidya + atr * band_distance
        - lower_band: vidya - atr * band_distance
        - is_trend_up: Trend state (True = Green/Up, False = Red/Down)
        - smoothed_value: Trend line (lower_band if uptrend, upper_band if downtrend)
        - up_trend_volume: Cumulative buyer volume in current trend
        - down_trend_volume: Cumulative seller volume in current trend
        - delta_volume_pct: Volume delta percentage ((up - down) / avg * 100)
    """
    c = df['close'].values.astype(float)
    h = df['high'].values.astype(float)
    l = df['low'].values.astype(float)
    o = df['open'].values.astype(float)
    v = df['volume'].values.astype(float)
    n = len(df)
    
    # 1. ATR 200 (Wilder's RMA / exponential smoothing)
    tr = np.zeros(n, dtype=float)
    tr[0] = h[0] - l[0]
    for i in range(1, n):
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i-1]), abs(l[i] - c[i-1]))
        
    atr = pd.Series(tr).ewm(alpha=1.0/atr_length, adjust=False).mean().values
    
    # 2. VIDYA calculation
    # momentum = ta.change(src)
    mom = np.zeros(n, dtype=float)
    mom[1:] = c[1:] - c[:-1]
    
    pos_mom = np.where(mom >= 0.0, mom, 0.0)
    neg_mom = np.where(mom < 0.0, -mom, 0.0)
    
    sum_pos = pd.Series(pos_mom).rolling(vidya_momentum, min_periods=1).sum().values
    sum_neg = pd.Series(neg_mom).rolling(vidya_momentum, min_periods=1).sum().values
    
    tot_mom = sum_pos + sum_neg
    with np.errstate(divide='ignore', invalid='ignore'):
        abs_cmo = np.where(tot_mom > 1e-12, np.abs(100.0 * (sum_pos - sum_neg) / tot_mom), 0.0)
        
    alpha = 2.0 / (vidya_length + 1)
    vidya_raw = np.zeros(n, dtype=float)
    vidya_val = c[0]
    vidya_raw[0] = vidya_val
    
    for i in range(1, n):
        k = alpha * abs_cmo[i] / 100.0
        vidya_val = k * c[i] + (1.0 - k) * vidya_val
        vidya_raw[i] = vidya_val
        
    # ta.sma(vidya_value, 15)
    vidya_final = pd.Series(vidya_raw).rolling(smooth_length, min_periods=1).mean().values
    
    upper_band = vidya_final + atr * band_distance
    lower_band = vidya_final - atr * band_distance
    
    # 3. Trend Direction & Volume Delta
    is_trend_up = np.zeros(n, dtype=bool)
    smoothed_value = np.zeros(n, dtype=float)
    up_trend_vol = np.zeros(n, dtype=float)
    down_trend_vol = np.zeros(n, dtype=float)
    delta_vol_pct = np.zeros(n, dtype=float)
    
    current_trend = False
    cur_up_vol = 0.0
    cur_dn_vol = 0.0
    
    for i in range(1, n):
        prev_trend = current_trend
        # crossover source, upper_band
        if c[i] > upper_band[i] and c[i-1] <= upper_band[i-1]:
            current_trend = True
        # crossunder source, lower_band
        elif c[i] < lower_band[i] and c[i-1] >= lower_band[i-1]:
            current_trend = False
            
        is_trend_up[i] = current_trend
        smoothed_value[i] = lower_band[i] if current_trend else upper_band[i]
        
        # Reset volume counters when trend flips
        if current_trend != prev_trend:
            cur_up_vol = 0.0
            cur_dn_vol = 0.0
        else:
            if c[i] > o[i]:
                cur_up_vol += v[i]
            elif c[i] < o[i]:
                cur_dn_vol += v[i]
                
        up_trend_vol[i] = cur_up_vol
        down_trend_vol[i] = cur_dn_vol
        
        avg_vol = (cur_up_vol + cur_dn_vol) / 2.0
        if avg_vol > 0:
            delta_vol_pct[i] = (cur_up_vol - cur_dn_vol) / avg_vol * 100.0
        else:
            delta_vol_pct[i] = 0.0
            
    res = pd.DataFrame({
        'vidya': vidya_final,
        'upper_band': upper_band,
        'lower_band': lower_band,
        'is_trend_up': is_trend_up,
        'smoothed_value': smoothed_value,
        'up_trend_volume': up_trend_vol,
        'down_trend_volume': down_trend_vol,
        'delta_volume_pct': delta_vol_pct
    }, index=df.index)
    
    return res
