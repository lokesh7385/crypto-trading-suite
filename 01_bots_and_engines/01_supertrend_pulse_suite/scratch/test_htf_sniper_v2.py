#!/usr/bin/env python3
"""
Test HTF Sniper Architecture v2:
- 1h Macro Supertrend + 1h EMA 50 Slope
- 15m Institutional Value Pullback Entry (Rejection off EMA 21 / Supertrend)
- Volume & KAMA ER filter
- 2-Stage Asymmetric Profit Scaling:
  * Stage 1: Lock 50% at +2.0% (or +2.5%) and ratchet Stop Loss to Breakeven
  * Stage 2: Trail remaining 50% with 15m Slow Supertrend for +5% to +15%+ big moves
"""
import os
import sys
import gc
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timezone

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

def run_test():
    cache_path = 'data_cache/pit_universe_1m_2026-06-01_113d_30syms.pkl'
    print(f"Loading {cache_path}...")
    with open(cache_path, 'rb') as f:
        pkg = pickle.load(f)
    raw_data = pkg['data']

    print("Building 15m and 1h data...")
    symbols_data = {}
    for sym, df_1m in raw_data.items():
        if len(df_1m) < 2880: continue
        df_15m = resample_ohlcv(df_1m, '15min')
        df_1h = resample_ohlcv(df_1m, '1h')

        # 1h Macro
        st_1h, st_dir_1h, _ = calc_supertrend(df_1h, period=10, multiplier=3.0)
        ema50_1h = df_1h['close'].ewm(span=50, adjust=False).mean()
        ema50_slope_1h = np.where(ema50_1h > ema50_1h.shift(2), 1, -1)
        df_1h['macro_dir'] = st_dir_1h
        df_1h['macro_slope'] = ema50_slope_1h
        df_1h['macro_ema50'] = ema50_1h
        df_1h_shifted = df_1h.shift(1)
        df_1h_shifted['timestamp'] = df_1h['timestamp']

        # 15m Indicators
        st_15m_fast, st_dir_15m_fast, atr_15m = calc_supertrend(df_15m, period=10, multiplier=1.5)
        st_15m_slow, st_dir_15m_slow, _ = calc_supertrend(df_15m, period=14, multiplier=3.0)
        ema21_15m = df_15m['close'].ewm(span=21, adjust=False).mean()
        ema50_15m = df_15m['close'].ewm(span=50, adjust=False).mean()
        er_15m = calc_kama_er(df_15m['close'], period=10)
        vol_ma = df_15m['volume'].rolling(20).mean().fillna(0)

        df_15m['st_fast'] = st_15m_fast
        df_15m['st_fast_dir'] = st_dir_15m_fast
        df_15m['st_slow'] = st_15m_slow
        df_15m['st_slow_dir'] = st_dir_15m_slow
        df_15m['ema21'] = ema21_15m
        df_15m['ema50'] = ema50_15m
        df_15m['er'] = er_15m
        df_15m['atr'] = atr_15m
        df_15m['vol_ma'] = vol_ma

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

    all_ts = sorted(list(set.union(*[set(df['timestamp'].values) for df in symbols_data.values()])))
    symbol_lookups = {s: df.set_index('timestamp').to_dict('index') for s, df in symbols_data.items()}

    # We evaluate different Stage 1 targets and runner trailing rules:
    variants = [
        {'name': 'Variant A: Stage 1 TP +2.0% (50%) + BE + Trail 15m Slow ST', 'tp1': 0.020, 'trail': 'slow_st', 'tp2': None},
        {'name': 'Variant B: Stage 1 TP +2.5% (50%) + BE + Trail 15m Slow ST', 'tp1': 0.025, 'trail': 'slow_st', 'tp2': None},
        {'name': 'Variant C: Stage 1 TP +3.0% (50%) + BE + Trail 15m Slow ST', 'tp1': 0.030, 'trail': 'slow_st', 'tp2': None},
        {'name': 'Variant D: Stage 1 TP +2.0% (50%) + Stage 2 TP +5.0% (50%)', 'tp1': 0.020, 'trail': 'fixed', 'tp2': 0.050},
        {'name': 'Variant E: Stage 1 TP +2.5% (50%) + Stage 2 TP +6.0% (50%)', 'tp1': 0.025, 'trail': 'fixed', 'tp2': 0.060},
        {'name': 'Variant F: Stage 1 TP +3.0% (50%) + Stage 2 TP +8.0% (50%)', 'tp1': 0.030, 'trail': 'fixed', 'tp2': 0.080},
    ]

    maker_fee = 0.0002
    taker_fee = 0.00055
    slip = 0.0003
    leverage = 5.0
    margin_pct = 0.30
    max_slots = 3

    out_records = []
    for var in variants:
        capital = 100.0
        active_pos = {}
        trades = []

        for ts in all_ts:
            # 1. Check Exits
            for s in list(active_pos.keys()):
                pos = active_pos[s]
                if s not in symbol_lookups or ts not in symbol_lookups[s]: continue
                r = symbol_lookups[s][ts]
                h = r['high']
                l = r['low']
                c = r['close']
                ep = pos['entry_price']
                st_slow = r['st_slow']
                st_slow_dir = r['st_slow_dir']

                # Check Stage 1 TP (+2.0% to +3.0%)
                if not pos['tp1_hit']:
                    tp1_target = ep * (1.0 + var['tp1'])
                    if h >= tp1_target:
                        pos['tp1_hit'] = True
                        pnl_leg1 = (tp1_target - ep) * (pos['orig_qty'] * 0.5) - (tp1_target * pos['orig_qty'] * 0.5 * (taker_fee + slip))
                        capital += pnl_leg1
                        pos['qty'] = pos['orig_qty'] * 0.5
                        pos['sl_price'] = ep * (1.0 + 0.001) # lock in small green breakeven
                        pos['pnl_accum'] += pnl_leg1

                # Check Stage 2 Exit
                exit_price = None
                exit_reason = None

                if pos['tp1_hit']:
                    if var['trail'] == 'fixed' and var['tp2']:
                        tp2_target = ep * (1.0 + var['tp2'])
                        if h >= tp2_target:
                            exit_price = tp2_target
                            exit_reason = f"Stage 2 Target (+{var['tp2']*100:.1f}%)"
                    
                    # Runner trail exit
                    if exit_price is None:
                        # Trail at slow ST or Breakeven
                        sl_level = max(pos['sl_price'], st_slow)
                        if l <= sl_level or st_slow_dir != 1:
                            exit_price = min(c, sl_level)
                            exit_reason = "Stage 2 Runner Trailing Exit"
                else:
                    # Leg 1 not hit, check initial SL at 15m Slow ST
                    if l <= st_slow or st_slow_dir != 1:
                        exit_price = min(c, st_slow)
                        exit_reason = "Initial 15m ST Stop Loss"

                if exit_price is not None:
                    # Close remaining qty
                    gross_pnl = (exit_price - ep) * pos['qty']
                    fees = (exit_price * pos['qty'] * (taker_fee + slip))
                    if not pos['tp1_hit']:
                        fees += (ep * pos['orig_qty'] * maker_fee)
                    net_pnl_remaining = gross_pnl - fees
                    total_net_pnl = pos['pnl_accum'] + net_pnl_remaining
                    capital += net_pnl_remaining

                    pct_gain = (exit_price - ep) / ep * 100.0 if not pos['tp1_hit'] else var['tp1']*50 + ((exit_price - ep)/ep * 50)
                    trades.append({
                        'symbol': s,
                        'entry_price': ep,
                        'exit_price': exit_price,
                        'net_pnl': total_net_pnl,
                        'pct_gain': pct_gain,
                        'tp1_hit': pos['tp1_hit'],
                        'reason': exit_reason
                    })
                    del active_pos[s]

            # 2. Check Entries (High Accuracy Sniper Conditions)
            if len(active_pos) >= max_slots: continue

            for s, df_dict in symbol_lookups.items():
                if len(active_pos) >= max_slots: break
                if s in active_pos: continue
                if ts not in df_dict: continue

                r = df_dict[ts]

                # 1. 1h Macro Trend must be firmly Bullish
                if r['macro_dir'] != 1 or r['macro_slope'] != 1 or r['close'] < r['macro_ema50']:
                    continue

                # 2. 15m Trend must be Bullish
                if r['st_slow_dir'] != 1 or r['st_fast_dir'] != 1:
                    continue

                # 3. High Kaufman Efficiency Ratio (Strong momentum impulse, not chop)
                if r['er'] < 0.25:
                    continue

                # 4. Volume expansion (proving institutional activity)
                if r['vol_ma'] > 0 and r['volume'] < 1.0 * r['vol_ma']:
                    continue

                # 5. SNIPER PULLBACK & REJECTION:
                # Candle Low must have tested into the value zone (EMA 21 or Fast Supertrend)
                # AND candle must CLOSE GREEN above the value zone (Buyers defending!)
                c = r['close']
                o = r['open']
                l = r['low']
                h = r['high']
                val_support = min(r['ema21'], r['st_fast'])

                # Did price pull back near or below value support and close strong?
                pullback_occurred = (l <= val_support * 1.004) and (c > val_support) and (c > o)
                if not pullback_occurred:
                    continue

                # Risk distance to 15m Slow Supertrend
                sl_p = r['st_slow']
                risk_pct = (c - sl_p) / c
                if not (0.005 <= risk_pct <= 0.025): # reasonable risk between 0.5% and 2.5%
                    continue

                order_margin = capital * margin_pct
                order_notional = order_margin * leverage
                qty = order_notional / c

                active_pos[s] = {
                    'symbol': s,
                    'entry_price': c,
                    'orig_qty': qty,
                    'qty': qty,
                    'sl_price': sl_p,
                    'tp1_hit': False,
                    'pnl_accum': 0.0
                }

        if not trades: continue
        wins = [t for t in trades if t['net_pnl'] > 0]
        losses = [t for t in trades if t['net_pnl'] <= 0]
        wr = len(wins) / len(trades) * 100.0
        gw = sum(t['net_pnl'] for t in wins)
        gl = abs(sum(t['net_pnl'] for t in losses))
        pf = gw / gl if gl > 0 else 999.0

        big_moves_5pct = len([t for t in trades if t['pct_gain'] >= 4.0])
        big_moves_3pct = len([t for t in trades if t['pct_gain'] >= 2.5])
        max_move = max([t['pct_gain'] for t in trades])

        # Drawdown
        curve = [100.0]
        curr = 100.0
        for t in trades:
            curr += t['net_pnl']
            curve.append(curr)
        pk = curve[0]
        max_dd = 0.0
        for b in curve:
            if b > pk: pk = b
            dd = (pk - b) / pk * 100.0
            if dd > max_dd: max_dd = dd

        total_roi = (capital - 100.0) / 100.0 * 100.0
        print(f"\n{var['name']}")
        print(f"Trades: {len(trades)} | Win Rate: {wr:.1f}% | Profit Factor: {pf:.2f} | Total ROI: {total_roi:+.1f}% | Max DD: {max_dd:.1f}%")
        print(f"Big Moves >= 2.5%: {big_moves_3pct} | Moves >= 4.0%: {big_moves_5pct} | Max Win: +{max_move:.1f}%")

        out_records.append({
            'Variant': var['name'],
            'Trades': len(trades),
            'Win Rate (%)': round(wr, 1),
            'Profit Factor': round(pf, 2),
            'Total ROI (%)': round(total_roi, 1),
            'Max DD (%)': round(max_dd, 1),
            'Moves >= 2.5%': big_moves_3pct,
            'Moves >= 4.0%': big_moves_5pct,
            'Max Move (%)': round(max_move, 1)
        })

    df_res = pd.DataFrame(out_records)
    print("\n" + "="*110)
    print("HTF SNIPER V2 LEADERBOARD (113-DAY BENCHMARK)")
    print("="*110)
    print(df_res.to_string(index=False))
    df_res.to_csv('backtest_results/htf_sniper_v2_113d.csv', index=False)

if __name__ == '__main__':
    run_test()
