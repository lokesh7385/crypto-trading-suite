#!/usr/bin/env python3
"""
scratch/test_early_ignition_scanner.py
======================================
Backtest a pure 'Early Gainer Ignition Scanner' across 80 liquid Bybit USDT perpetuals.

Hypothesis:
Instead of waiting for a coin to be on the 24h Top Gainers board (which buys the top),
we scan the ENTIRE universe in real time for 'Ignition Footprints':
1. Volatility Squeeze / Compression: Price was consolidated (low BB Width or tight range).
2. Volume Anomaly (Ignition): 5m bar volume >= 3.0x 20-period SMA (RVOL >= 3.0).
3. Bullish Impulse: 5m bar gain >= +1.5% and close in the top 25% of the candle.
4. Trend Flip: 5m Close > EMA 50, Supertrend flips Green, or EMA 4 crosses EMA 13.
5. Dollar Turnover Filter: 1h Turnover >= $250k (filters dead illiquid wicks).

We test realistic execution:
- Entry on next bar open (with taker fees & slippage).
- Exit: Dynamic Trailing Stop or Multi-Target TP (e.g. TP1 +3%, TP2 +6%, Trailing on remainder) or Stop Loss at Swing Low / Ignition Candle Low.
"""

import pickle
import pandas as pd
import numpy as np

def load_data(pkl_path):
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    return data['data']

def run_early_ignition_study():
    dfs = load_data('data_cache/pit_universe_5m_2026-08-01_14d_80syms.pkl')
    
    taker_fee = 0.00055
    slippage = 0.0003
    
    trades = []
    
    for sym, df in dfs.items():
        if len(df) < 200:
            continue
            
        c = df['close'].values.astype(float)
        h = df['high'].values.astype(float)
        l = df['low'].values.astype(float)
        o = df['open'].values.astype(float)
        v = df['volume'].values.astype(float)
        ts = df['timestamp'].values
        n = len(df)
        
        turnover = c * v
        
        # 1. EMAs
        ema4 = pd.Series(c).ewm(span=4, adjust=False).mean().values
        ema13 = pd.Series(c).ewm(span=13, adjust=False).mean().values
        ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().values
        
        # 2. ATR 14
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        tr[0] = h[0] - l[0]
        atr14 = pd.Series(tr).rolling(14, min_periods=5).mean().values
        
        # 3. Volume SMA 20 & RVOL
        vol_sma20 = pd.Series(v).rolling(20, min_periods=5).mean().values
        rvol = v / np.where(vol_sma20 > 0, vol_sma20, 1.0)
        
        # 4. Bollinger Bands (20, 2) Width percentile
        sma20 = pd.Series(c).rolling(20, min_periods=5).mean().values
        std20 = pd.Series(c).rolling(20, min_periods=5).std().values
        bb_width = (4.0 * std20) / np.where(sma20 > 0, sma20, 1.0)
        bbw_pctile = pd.Series(bb_width).rolling(60, min_periods=20).rank(pct=True).values
        
        # 5. Rolling 1h Turnover
        to_1h = pd.Series(turnover).rolling(12, min_periods=12).sum().values
        
        # 6. Past 24h change (288 bars)
        chg_24h = pd.Series(c).pct_change(periods=288).values * 100.0
        
        in_trade = False
        entry_idx = 0
        entry_price = 0.0
        sl_price = 0.0
        
        for i in range(60, n - 20):
            if in_trade:
                # Trade management
                bars_held = i - entry_idx
                cur_high = h[i]
                cur_low = l[i]
                cur_close = c[i]
                
                # Dynamic Exit Strategies:
                # Target: +3.0% TP, SL at ignition candle low (capped at max 2.5%)
                hit_sl = cur_low <= sl_price
                hit_tp = cur_high >= entry_price * 1.03
                
                # Timeout exit after 24 bars (2 hours) if trade stalls
                time_exit = bars_held >= 24
                
                if hit_tp or hit_sl or time_exit:
                    if hit_tp:
                        exit_price = entry_price * 1.03
                        reason = 'TP (+3.0%)'
                    elif hit_sl:
                        exit_price = sl_price
                        reason = 'SL'
                    else:
                        exit_price = cur_close
                        reason = 'Timeout (2h)'
                        
                    raw_ret = (exit_price - entry_price) / entry_price
                    net_ret = raw_ret - (2 * taker_fee) - (2 * slippage)
                    
                    # Track max expansion achieved during the trade
                    max_expansion = (np.max(h[entry_idx : i+1]) - entry_price) / entry_price * 100.0
                    
                    trades.append({
                        'symbol': sym,
                        'entry_time': ts[entry_idx],
                        'exit_time': ts[i],
                        'entry_price': entry_price,
                        'exit_price': exit_price,
                        'reason': reason,
                        'net_ret_pct': net_ret * 100.0,
                        'bars_held': bars_held,
                        'max_expansion': max_expansion,
                        'past_24h_chg_at_entry': chg_24h[entry_idx],
                        'rvol_at_entry': rvol[entry_idx]
                    })
                    in_trade = False
                    continue
            else:
                # Early Ignition Signal Checklist:
                # 1. RVOL surge: volume >= 3.0x normal
                # 2. Bullish impulse candle: bar gain >= 1.2% and close near high (top 30%)
                bar_gain = (c[i] - o[i]) / o[i] * 100.0
                bar_rng = h[i] - l[i]
                close_location = (c[i] - l[i]) / bar_rng if bar_rng > 0 else 0.5
                
                # 3. Volatility expansion: bar range >= 2.0x ATR
                atr_ratio = bar_rng / atr14[i] if atr14[i] > 0 else 1.0
                
                # 4. Past 24h change is NOT yet overheated (< +10%) -> catches BEFORE top gainer board
                not_overheated = np.isnan(chg_24h[i]) or (chg_24h[i] < 10.0)
                
                # 5. Turnover filter (ensure liquid enough)
                liquid_enough = to_1h[i] >= 200_000.0
                
                # 6. Squeeze condition in recent window (BB width was tight within last 12 bars)
                was_squeezed = np.min(bbw_pctile[max(0, i-12) : i]) <= 0.35
                
                is_ignition = (
                    (rvol[i] >= 3.0) and
                    (bar_gain >= 1.2) and
                    (close_location >= 0.70) and
                    (atr_ratio >= 1.8) and
                    (c[i] > ema50[i]) and
                    not_overheated and
                    liquid_enough and
                    was_squeezed
                )
                
                if is_ignition:
                    in_trade = True
                    entry_idx = i + 1
                    entry_price = o[i + 1] # enter next candle open
                    # SL placed below the ignition bar low, with 0.1% buffer, max 2.5% risk
                    ignition_sl = l[i] * 0.999
                    max_allowed_sl = entry_price * 0.975
                    sl_price = max(ignition_sl, max_allowed_sl)
                    
    df_trades = pd.DataFrame(trades)
    print(f'=== EARLY GAINER IGNITION SCANNER RESULTS ===')
    print(f'Total Trades Found: {len(df_trades)}')
    if len(df_trades) > 0:
        wins = df_trades[df_trades['net_ret_pct'] > 0]
        losses = df_trades[df_trades['net_ret_pct'] <= 0]
        wr = len(wins) / len(df_trades) * 100.0
        avg_ret = df_trades['net_ret_pct'].mean()
        profit_factor = wins['net_ret_pct'].sum() / abs(losses['net_ret_pct'].sum()) if len(losses) > 0 and losses['net_ret_pct'].sum() != 0 else np.nan
        
        print(f'Win Rate: {wr:.2f}% ({len(wins)} W / {len(losses)} L)')
        print(f'Profit Factor: {profit_factor:.2f}')
        print(f'Average Net Return Per Trade: {avg_ret:+.2f}%')
        print(f'Exit Breakdown:')
        print(df_trades['reason'].value_counts())
        print(f'\nRunner Potential:')
        print(f"Average Max Expansion: +{df_trades['max_expansion'].mean():.2f}%")
        print(f"Trades that expanded > +5%: {(df_trades['max_expansion'] >= 5.0).sum()} ({(df_trades['max_expansion'] >= 5.0).mean()*100:.1f}%)")
        print(f"Trades that expanded > +10%: {(df_trades['max_expansion'] >= 10.0).sum()} ({(df_trades['max_expansion'] >= 10.0).mean()*100:.1f}%)")
        print(f"Trades that expanded > +20%: {(df_trades['max_expansion'] >= 20.0).sum()} ({(df_trades['max_expansion'] >= 20.0).mean()*100:.1f}%)")
        
        print('\nSample Early Ignition Trades:')
        print(df_trades[['symbol', 'reason', 'net_ret_pct', 'max_expansion', 'past_24h_chg_at_entry', 'rvol_at_entry']].head(10).round(2))

if __name__ == '__main__':
    run_early_ignition_study()
