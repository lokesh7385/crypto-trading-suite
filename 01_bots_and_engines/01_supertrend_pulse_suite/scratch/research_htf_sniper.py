#!/usr/bin/env python3
"""
Research Script: Higher Timeframe High-Accuracy Sniper for Bigger Moves
========================================================================
Explores and evaluates HTF Sniper architectures on 15m/1h timeframes
derived from our 113-day continuous dataset (June 1 - September 24, 2026).

Goals:
- High accuracy (Win Rate >= 70% or Profit Factor >= 2.5)
- Catching bigger moves (+2.5% to +10%+ price moves)
- Point-in-time zero lookahead execution
- Modeled Bybit VIP0 fees and slippage
"""
import os
import sys
import gc
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timezone

def resample_ohlcv(df_1m, rule='15min'):
    """Resamples 1m dataframe into higher timeframe."""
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
    if 'turnover' in df.columns:
        agg_dict['turnover'] = 'sum'
    df_res = df.set_index('datetime').resample(rule).agg(agg_dict).dropna().reset_index(drop=True)
    return df_res

def calc_supertrend(df, period=10, multiplier=3.0):
    hl2 = (df['high'] + df['low']) / 2.0
    tr = np.maximum(df['high'] - df['low'], 
            np.maximum(abs(df['high'] - df['close'].shift(1)), 
                       abs(df['low'] - df['close'].shift(1))))
    atr = tr.ewm(span=period, adjust=False).mean()
    
    basic_upper = hl2 + (multiplier * atr)
    basic_lower = hl2 - (multiplier * atr)
    
    final_upper = basic_upper.copy()
    final_lower = basic_lower.copy()
    
    n = len(df)
    c = df['close'].values
    st = np.zeros(n)
    st_dir = np.zeros(n, dtype=int)
    
    fu = basic_upper.values.copy()
    fl = basic_lower.values.copy()
    
    for i in range(1, n):
        if c[i-1] <= fu[i-1]:
            fu[i] = min(fu[i], fu[i-1])
        if c[i-1] >= fl[i-1]:
            fl[i] = max(fl[i], fl[i-1])
            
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

def calc_kama_er(series, period=10):
    change = (series - series.shift(period)).abs()
    volatility = (series - series.shift(1)).abs().rolling(period).sum()
    er = change / volatility.replace(0, np.nan)
    return er.fillna(0.0).values

def evaluate_htf_sniper(dataset_path='data_cache/pit_universe_1m_2026-06-01_113d_30syms.pkl', days=90):
    print(f"Loading {dataset_path}...")
    with open(dataset_path, 'rb') as f:
        pkg = pickle.load(f)
    raw_data = pkg['data']
    
    print("Resampling 1m data to 15m and 1h across all symbols...")
    symbols_data = {}
    for sym, df_1m in raw_data.items():
        if len(df_1m) < 2880: continue
        df_15m = resample_ohlcv(df_1m, '15min')
        df_1h = resample_ohlcv(df_1m, '1h')
        
        # 1h Macro Indicators
        st_1h, st_dir_1h, _ = calc_supertrend(df_1h, period=10, multiplier=3.0)
        ema50_1h = df_1h['close'].ewm(span=50, adjust=False).mean()
        ema50_slope_1h = np.where(ema50_1h > ema50_1h.shift(2), 1, -1)
        df_1h['macro_st'] = st_1h
        df_1h['macro_dir'] = st_dir_1h
        df_1h['macro_ema50'] = ema50_1h
        df_1h['macro_slope'] = ema50_slope_1h
        
        # Shift 1h by 1 completed bar for zero-lookahead alignment
        df_1h_shifted = df_1h.shift(1)
        df_1h_shifted['timestamp'] = df_1h['timestamp']
        
        # 15m Sniper Indicators
        st_15m_fast, st_dir_15m_fast, atr_15m = calc_supertrend(df_15m, period=10, multiplier=1.5)
        st_15m_slow, st_dir_15m_slow, _ = calc_supertrend(df_15m, period=14, multiplier=3.0)
        ema21_15m = df_15m['close'].ewm(span=21, adjust=False).mean()
        ema50_15m = df_15m['close'].ewm(span=50, adjust=False).mean()
        er_15m = calc_kama_er(df_15m['close'], period=10)
        
        df_15m['st_fast'] = st_15m_fast
        df_15m['st_fast_dir'] = st_dir_15m_fast
        df_15m['st_slow'] = st_15m_slow
        df_15m['st_slow_dir'] = st_dir_15m_slow
        df_15m['ema21'] = ema21_15m
        df_15m['ema50'] = ema50_15m
        df_15m['er'] = er_15m
        df_15m['atr'] = atr_15m
        
        # Merge shifted 1h macro state into 15m
        df_15m['datetime'] = pd.to_datetime(df_15m['timestamp'], unit='ms', utc=True)
        df_1h_shifted['datetime'] = pd.to_datetime(df_1h_shifted['timestamp'], unit='ms', utc=True)
        
        merged = pd.merge_asof(
            df_15m.sort_values('datetime'),
            df_1h_shifted[['datetime', 'macro_dir', 'macro_slope', 'macro_ema50']].sort_values('datetime'),
            on='datetime',
            direction='backward'
        )
        symbols_data[sym] = merged.dropna().reset_index(drop=True)
        
    del raw_data, pkg
    gc.collect()
    print(f"Prepared HTF data for {len(symbols_data)} symbols.")
    
    # Test multiple HTF Sniper Exit architectures:
    # Target bigger moves:
    # 1. Sniper Target 3% (Fixed 3.0% TP, trailing SL on Slow ST)
    # 2. Sniper Target 5% (Fixed 5.0% TP, trailing SL on Slow ST)
    # 3. Dynamic R:R 1:2.0 (Risk = distance to Slow ST, Target = 2.0x Risk)
    # 4. Dynamic R:R 1:3.0 (Target = 3.0x Risk)
    # 5. Split TP Runner: 50% @ +2.5%, 50% Runner trailing 15m Fast ST
    # 6. Trend Ride: No fixed TP, ride until 15m Fast ST reversal (pure runner!)
    
    architectures = [
        {'name': '1. HTF Sniper: Fixed TP +3.0% (Risk-Managed)', 'type': 'fixed', 'tp': 0.030},
        {'name': '2. HTF Sniper: Fixed TP +5.0% (Big Wave Target)', 'type': 'fixed', 'tp': 0.050},
        {'name': '3. HTF Sniper: Fixed TP +7.0% (Major Runner Target)', 'type': 'fixed', 'tp': 0.070},
        {'name': '4. HTF Sniper: Dynamic R:R 1:2.0 (Adaptive Volatility)', 'type': 'rr', 'rr_mult': 2.0},
        {'name': '5. HTF Sniper: Dynamic R:R 1:3.0 (Asymmetric Wave)', 'type': 'rr', 'rr_mult': 3.0},
        {'name': '6. HTF Sniper: Split 50% @ +2.5% + 50% Trail Runner', 'type': 'split', 'tp1': 0.025},
        {'name': '7. HTF Sniper: Pure Trend Ride (Exit on 15m ST Flip)', 'type': 'pure_trend'}
    ]
    
    results = []
    
    maker_fee = 0.0002
    taker_fee = 0.00055
    slip = 0.0003
    leverage = 5.0  # 5x leverage standard for HTF swing moves (safe from liquidation)
    margin_pct = 0.25 # 25% margin per slot, 4 concurrent slots max
    max_slots = 4
    
    for arch in architectures:
        print(f"\nEvaluating: {arch['name']}...")
        
        # Flatten all 15m timestamps across symbols
        all_ts = sorted(list(set.union(*[set(df['timestamp'].values) for df in symbols_data.values()])))
        
        capital = 100.0
        active_pos = {}
        trade_log = []
        
        # Map df rows by timestamp for fast lookup
        symbol_lookups = {s: df.set_index('timestamp').to_dict('index') for s, df in symbols_data.items()}
        
        for ts in all_ts:
            # 1. Check exits
            for s in list(active_pos.keys()):
                pos = active_pos[s]
                if s not in symbol_lookups or ts not in symbol_lookups[s]:
                    continue
                r = symbol_lookups[s][ts]
                h = r['high']
                l = r['low']
                c = r['close']
                ep = pos['entry_price']
                st_slow = r['st_slow']
                st_fast = r['st_fast']
                st_fast_dir = r['st_fast_dir']
                
                exit_price = None
                exit_reason = None
                
                # Take profit check
                if arch['type'] == 'fixed':
                    tp_price = ep * (1.0 + arch['tp'])
                    if h >= tp_price:
                        exit_price = tp_price
                        exit_reason = f"TP +{arch['tp']*100:.1f}%"
                elif arch['type'] == 'rr':
                    tp_price = pos['tp_price']
                    if h >= tp_price:
                        exit_price = tp_price
                        exit_reason = f"RR 1:{arch['rr_mult']:.1f}"
                elif arch['type'] == 'split':
                    if not pos['tp1_hit']:
                        tp1_price = ep * (1.0 + arch['tp1'])
                        if h >= tp1_price:
                            pos['tp1_hit'] = True
                            # partial close 50%
                            pnl_50 = (tp1_price - ep) * (pos['qty'] * 0.5) - (tp1_price * pos['qty'] * 0.5 * (taker_fee + slip))
                            capital += pnl_50
                            pos['qty'] *= 0.5
                            pos['sl_price'] = ep # breakeven
                    # If runner exits
                    if pos['tp1_hit']:
                        if l <= st_fast or st_fast_dir != 1:
                            exit_price = min(c, st_fast)
                            exit_reason = "Runner Trail Exit"
                elif arch['type'] == 'pure_trend':
                    if l <= st_fast or st_fast_dir != 1:
                        exit_price = min(c, st_fast)
                        exit_reason = "15m ST Reversal"
                
                # Stop loss check (if not already exited via TP)
                if exit_price is None:
                    sl_ref = pos.get('sl_price', st_slow)
                    if l <= sl_ref:
                        exit_price = min(c, sl_ref)
                        exit_reason = "Trailing SL Hit"
                        
                if exit_price is not None:
                    # Calculate net PnL
                    qty = pos['qty']
                    gross_pnl = (exit_price - ep) * qty
                    fees = (ep * qty * maker_fee) + (exit_price * qty * (taker_fee + slip))
                    net_pnl = gross_pnl - fees
                    capital += net_pnl
                    pct_gain = (exit_price - ep) / ep * 100.0
                    trade_log.append({
                        'symbol': s,
                        'entry_price': ep,
                        'exit_price': exit_price,
                        'net_pnl': net_pnl,
                        'pct_gain': pct_gain,
                        'reason': exit_reason
                    })
                    del active_pos[s]
            
            # 2. Check entries (High Accuracy Sniper Conditions)
            if len(active_pos) >= max_slots:
                continue
                
            for s, df_dict in symbol_lookups.items():
                if len(active_pos) >= max_slots:
                    break
                if s in active_pos:
                    continue
                if ts not in df_dict:
                    continue
                    
                r = df_dict[ts]
                
                # --- SNIPER CRITERIA ---
                # 1. 1h Macro Trend Bullish: 1h Supertrend == 1 AND 1h EMA 50 Slope == 1
                if r['macro_dir'] != 1 or r['macro_slope'] != 1:
                    continue
                # 2. 15m Trend Bullish: 15m Fast ST == 1 AND 15m Slow ST == 1
                if r['st_fast_dir'] != 1 or r['st_slow_dir'] != 1:
                    continue
                # 3. 15m Kaufman Efficiency Ratio >= 0.20 (Ensures active momentum impulse, not chop)
                if r['er'] < 0.20:
                    continue
                # 4. Sniper Pullback Entry Trigger:
                # Candle Low dips within 0.40% of 15m EMA 21 or Fast Supertrend (Pullback into value)
                c = r['close']
                l = r['low']
                val_support = max(r['ema21'], r['st_fast'])
                dist_pct = (c - val_support) / c * 100.0
                
                # Must be a tight pullback to support, not extended at top
                if not (0.0 <= dist_pct <= 0.60):
                    continue
                    
                # Valid sniper setup found!
                entry_p = c
                sl_p = r['st_slow']
                risk_dist = entry_p - sl_p
                if risk_dist <= 0 or (risk_dist / entry_p) > 0.035: # cap max initial risk at 3.5%
                    continue
                    
                order_margin = capital * margin_pct
                order_notional = order_margin * leverage
                qty = order_notional / entry_p
                
                tp_p = None
                if arch['type'] == 'rr':
                    tp_p = entry_p + (risk_dist * arch['rr_mult'])
                    
                active_pos[s] = {
                    'symbol': s,
                    'entry_price': entry_p,
                    'qty': qty,
                    'sl_price': sl_p,
                    'tp_price': tp_p,
                    'tp1_hit': False
                }
                
        if not trade_log:
            print("No trades triggered.")
            continue
            
        wins = [t for t in trade_log if t['net_pnl'] > 0]
        losses = [t for t in trade_log if t['net_pnl'] <= 0]
        wr = len(wins) / len(trade_log) * 100.0
        gw = sum(t['net_pnl'] for t in wins)
        gl = abs(sum(t['net_pnl'] for t in losses))
        pf = gw / gl if gl > 0 else 999.0
        
        avg_win_pct = np.mean([t['pct_gain'] for t in wins]) if wins else 0.0
        avg_loss_pct = np.mean([t['pct_gain'] for t in losses]) if losses else 0.0
        max_win_pct = max([t['pct_gain'] for t in wins]) if wins else 0.0
        
        big_moves_5pct = len([t for t in trade_log if t['pct_gain'] >= 5.0])
        big_moves_3pct = len([t for t in trade_log if t['pct_gain'] >= 3.0])
        
        total_roi = (capital - 100.0) / 100.0 * 100.0
        
        # Drawdown
        curve = [100.0]
        curr = 100.0
        for t in trade_log:
            curr += t['net_pnl']
            curve.append(curr)
        pk = curve[0]
        max_dd = 0.0
        for b in curve:
            if b > pk: pk = b
            dd = (pk - b) / pk * 100.0
            if dd > max_dd: max_dd = dd
            
        print(f"Trades: {len(trade_log)} | Win Rate: {wr:.1f}% | Profit Factor: {pf:.2f} | Total ROI: {total_roi:+.1f}% | Max DD: {max_dd:.1f}%")
        print(f"Avg Win: +{avg_win_pct:.2f}% price move | Avg Loss: {avg_loss_pct:.2f}% | Max Move Caught: +{max_win_pct:.2f}%")
        print(f"Moves >= 3%: {big_moves_3pct} | Moves >= 5%: {big_moves_5pct}")
        
        results.append({
            'Architecture': arch['name'],
            'Trades': len(trade_log),
            'Win Rate (%)': round(wr, 1),
            'Profit Factor': round(pf, 2),
            'Total ROI (%)': round(total_roi, 1),
            'Max DD (%)': round(max_dd, 1),
            'Avg Win Move (%)': round(avg_win_pct, 2),
            'Avg Loss Move (%)': round(avg_loss_pct, 2),
            'Max Move Caught (%)': round(max_win_pct, 2),
            'Moves >= 3%': big_moves_3pct,
            'Moves >= 5%': big_moves_5pct,
        })
        
    df_res = pd.DataFrame(results)
    print("\n" + "="*110)
    print("HTF SNIPER ARCHITECTURE LEADERBOARD (113-DAY BENCHMARK)")
    print("="*110)
    print(df_res.to_string(index=False))
    df_res.to_csv('backtest_results/htf_sniper_architectures_113d.csv', index=False)
    print("Saved to backtest_results/htf_sniper_architectures_113d.csv")

if __name__ == '__main__':
    evaluate_htf_sniper()
