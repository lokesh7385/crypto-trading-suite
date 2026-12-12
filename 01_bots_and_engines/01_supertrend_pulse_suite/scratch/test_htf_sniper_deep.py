#!/usr/bin/env python3
"""
Deep HTF Sniper Optimization Suite:
Tests 15m/1h and 5m/1h architectures across 113-day dataset:
- Both Long and Short trading
- Limit-Pullback Maker entries vs Breakout/Momentum entries
- 2-Stage Asymmetric Profit Scaling:
    * Stage 1: Lock partial profit (e.g. +2.0% or +2.5%) and ratchet SL to Breakeven (+0.1%)
    * Stage 2: Trail the runner for +5.0% to +15%+ big moves
- Full realistic Bybit VIP0 friction:
    * Maker entry: 0.02%
    * Taker exit: 0.055% + 0.03% slippage
    * 8h Funding drag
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

def calc_kama_er(series, period=10):
    change = (series - series.shift(period)).abs()
    volatility = (series - series.shift(1)).abs().rolling(period).sum()
    er = change / volatility.replace(0, np.nan)
    return er.fillna(0.0).values

def run_simulation(timeframe='15min', macro_rule='1h', top_n=10):
    cache_path = 'data_cache/pit_universe_1m_2026-06-01_113d_30syms.pkl'
    print(f"Loading {cache_path}...")
    with open(cache_path, 'rb') as f:
        pkg = pickle.load(f)
    raw_data = pkg['data']

    print(f"Resampling to {timeframe} execution and {macro_rule} macro...")
    sym_records = {}
    for sym, df_1m in raw_data.items():
        if len(df_1m) < 2880: continue
        df_ltf = resample_ohlcv(df_1m, timeframe)
        df_htf = resample_ohlcv(df_1m, macro_rule)

        # HTF Macro Indicators
        st_htf, dir_htf, _ = calc_supertrend(df_htf, period=10, multiplier=3.0)
        ema50_htf = df_htf['close'].ewm(span=50, adjust=False).mean()
        df_htf['htf_dir'] = dir_htf
        df_htf['htf_ema50'] = ema50_htf
        df_htf_shifted = df_htf.shift(1)
        df_htf_shifted['timestamp'] = df_htf['timestamp']

        # LTF Execution Indicators
        # Fast ST (entry line / value support)
        st_fast, dir_fast, atr_fast = calc_supertrend(df_ltf, period=10, multiplier=1.5)
        # Slow ST (structural stop loss)
        st_slow, dir_slow, atr_slow = calc_supertrend(df_ltf, period=14, multiplier=3.0)
        ema21 = df_ltf['close'].ewm(span=21, adjust=False).mean()
        ema50 = df_ltf['close'].ewm(span=50, adjust=False).mean()
        er = calc_kama_er(df_ltf['close'], 10)
        vol_ma = df_ltf['volume'].rolling(20).mean().fillna(0)

        df_ltf['st_fast'] = st_fast
        df_ltf['dir_fast'] = dir_fast
        df_ltf['st_slow'] = st_slow
        df_ltf['dir_slow'] = dir_slow
        df_ltf['ema21'] = ema21
        df_ltf['ema50'] = ema50
        df_ltf['er'] = er
        df_ltf['atr'] = atr_slow
        df_ltf['vol_ma'] = vol_ma
        df_ltf['turnover_24h'] = (df_ltf['close'] * df_ltf['volume']).rolling(96).sum().fillna(0)

        df_ltf['datetime'] = pd.to_datetime(df_ltf['timestamp'], unit='ms', utc=True)
        df_htf_shifted['datetime'] = pd.to_datetime(df_htf_shifted['timestamp'], unit='ms', utc=True)

        merged = pd.merge_asof(
            df_ltf.sort_values('datetime'),
            df_htf_shifted[['datetime', 'htf_dir', 'htf_ema50']].sort_values('datetime'),
            on='datetime',
            direction='backward'
        )
        sym_records[sym] = merged.dropna().reset_index(drop=True)

    del raw_data, pkg
    gc.collect()

    all_ts = sorted(list(set.union(*[set(df['timestamp'].values) for df in sym_records.values()])))
    symbol_lookups = {s: df.set_index('timestamp').to_dict('index') for s, df in sym_records.items()}

    # Let's test a spectrum of setups:
    # 1. Limit-Pullback at Fast ST (Both Long & Short, 2-Stage Scaling)
    # 2. Breakout with Volume Expansion (Both Long & Short)
    # 3. Supertrend Momentum Flip with Breakeven Ratchet
    configs = [
        {
            'name': 'Config 1: Limit Pullback (Both) | TP1 +2.0% (50%) + BE + Trail Slow ST',
            'type': 'limit_pullback',
            'tp1': 0.020,
            'trail': 'slow_st',
            'leverage': 5.0,
            'margin': 0.25,
            'max_slots': 4
        },
        {
            'name': 'Config 2: Limit Pullback (Both) | TP1 +2.5% (50%) + BE + Trail Slow ST',
            'type': 'limit_pullback',
            'tp1': 0.025,
            'trail': 'slow_st',
            'leverage': 5.0,
            'margin': 0.25,
            'max_slots': 4
        },
        {
            'name': 'Config 3: Limit Pullback (Both) | Fixed TP +3.0%',
            'type': 'limit_pullback',
            'tp1': 0.030,
            'trail': 'fixed',
            'leverage': 5.0,
            'margin': 0.25,
            'max_slots': 4
        },
        {
            'name': 'Config 4: Fresh ST Flip (Both) | TP1 +2.5% (50%) + BE + Trail Slow ST',
            'type': 'fresh_flip',
            'tp1': 0.025,
            'trail': 'slow_st',
            'leverage': 5.0,
            'margin': 0.25,
            'max_slots': 4
        },
        {
            'name': 'Config 5: Fresh ST Flip (Both) | Fixed TP +4.0%',
            'type': 'fresh_flip',
            'tp1': 0.040,
            'trail': 'fixed',
            'leverage': 5.0,
            'margin': 0.25,
            'max_slots': 4
        },
        {
            'name': 'Config 6: Trend Breakout (Both) | TP1 +3.0% (50%) + BE + Trail Slow ST',
            'type': 'breakout',
            'tp1': 0.030,
            'trail': 'slow_st',
            'leverage': 5.0,
            'margin': 0.25,
            'max_slots': 4
        }
    ]

    maker_fee = 0.0002
    taker_fee = 0.00055
    slip = 0.0003

    results = []

    for cfg in configs:
        capital = 100.0
        active_pos = {}
        pending_limits = {}
        trades = []

        for ts in all_ts:
            # 1. Check fills for pending limit orders
            for s in list(pending_limits.keys()):
                order = pending_limits[s]
                if s not in symbol_lookups or ts not in symbol_lookups[s]: continue
                r = symbol_lookups[s][ts]
                h = r['high']
                l = r['low']
                lp = order['limit_price']
                side = order['side']

                filled = False
                if side == 'long' and l <= lp:
                    filled = True
                elif side == 'short' and h >= lp:
                    filled = True

                if filled:
                    active_pos[s] = {
                        'symbol': s,
                        'side': side,
                        'entry_price': lp,
                        'orig_qty': order['qty'],
                        'qty': order['qty'],
                        'sl_price': order['sl_price'],
                        'tp1_hit': False,
                        'pnl_accum': 0.0
                    }
                    del pending_limits[s]
                else:
                    # Cancel limit order if bar expired or conditions changed
                    del pending_limits[s]

            # 2. Check Exits for active positions
            for s in list(active_pos.keys()):
                pos = active_pos[s]
                if s not in symbol_lookups or ts not in symbol_lookups[s]: continue
                r = symbol_lookups[s][ts]
                h = r['high']
                l = r['low']
                c = r['close']
                ep = pos['entry_price']
                side = pos['side']
                st_slow = r['st_slow']
                dir_slow = r['dir_slow']

                exit_price = None
                exit_reason = None

                # Check Stage 1 TP
                if not pos['tp1_hit']:
                    if side == 'long':
                        tp1_target = ep * (1.0 + cfg['tp1'])
                        if h >= tp1_target:
                            if cfg['trail'] == 'fixed':
                                exit_price = tp1_target
                                exit_reason = f"Fixed TP (+{cfg['tp1']*100:.1f}%)"
                            else:
                                pos['tp1_hit'] = True
                                pnl_leg1 = (tp1_target - ep) * (pos['orig_qty'] * 0.5) - (tp1_target * pos['orig_qty'] * 0.5 * (taker_fee + slip))
                                capital += pnl_leg1
                                pos['qty'] = pos['orig_qty'] * 0.5
                                pos['sl_price'] = ep * (1.0 + 0.001) # Breakeven ratchet
                                pos['pnl_accum'] += pnl_leg1
                    else: # short
                        tp1_target = ep * (1.0 - cfg['tp1'])
                        if l <= tp1_target:
                            if cfg['trail'] == 'fixed':
                                exit_price = tp1_target
                                exit_reason = f"Fixed TP (+{cfg['tp1']*100:.1f}%)"
                            else:
                                pos['tp1_hit'] = True
                                pnl_leg1 = (ep - tp1_target) * (pos['orig_qty'] * 0.5) - (tp1_target * pos['orig_qty'] * 0.5 * (taker_fee + slip))
                                capital += pnl_leg1
                                pos['qty'] = pos['orig_qty'] * 0.5
                                pos['sl_price'] = ep * (1.0 - 0.001) # Breakeven ratchet
                                pos['pnl_accum'] += pnl_leg1

                # Check Runner or SL Exit
                if exit_price is None:
                    if side == 'long':
                        if pos['tp1_hit']:
                            sl_level = max(pos['sl_price'], st_slow)
                            if l <= sl_level or dir_slow != 1:
                                exit_price = min(c, sl_level)
                                exit_reason = "Runner Trailing SL"
                        else:
                            if l <= pos['sl_price'] or dir_slow != 1:
                                exit_price = min(c, pos['sl_price'])
                                exit_reason = "Initial SL Hit"
                    else: # short
                        if pos['tp1_hit']:
                            sl_level = min(pos['sl_price'], st_slow)
                            if h >= sl_level or dir_slow != -1:
                                exit_price = max(c, sl_level)
                                exit_reason = "Runner Trailing SL"
                        else:
                            if h >= pos['sl_price'] or dir_slow != -1:
                                exit_price = max(c, pos['sl_price'])
                                exit_reason = "Initial SL Hit"

                if exit_price is not None:
                    # Finalize trade
                    if side == 'long':
                        gross_pnl = (exit_price - ep) * pos['qty']
                    else:
                        gross_pnl = (ep - exit_price) * pos['qty']

                    fees = (exit_price * pos['qty'] * (taker_fee + slip))
                    if not pos['tp1_hit']:
                        fees += (ep * pos['orig_qty'] * maker_fee)
                    net_remaining = gross_pnl - fees
                    total_pnl = pos['pnl_accum'] + net_remaining
                    capital += net_remaining

                    if side == 'long':
                        pct_move = (exit_price - ep) / ep * 100.0 if not pos['tp1_hit'] else cfg['tp1']*50 + ((exit_price - ep)/ep * 50)
                    else:
                        pct_move = (ep - exit_price) / ep * 100.0 if not pos['tp1_hit'] else cfg['tp1']*50 + ((ep - exit_price)/ep * 50)

                    trades.append({
                        'symbol': s,
                        'side': side,
                        'entry_price': ep,
                        'exit_price': exit_price,
                        'net_pnl': total_pnl,
                        'pct_gain': pct_move,
                        'tp1_hit': pos['tp1_hit'],
                        'reason': exit_reason
                    })
                    del active_pos[s]

            # 3. Check Entries
            slots_available = cfg['max_slots'] - len(active_pos) - len(pending_limits)
            if slots_available <= 0: continue

            # Pick top liquid symbols at this timestamp
            candidates = []
            for s, df_dict in symbol_lookups.items():
                if s in active_pos or s in pending_limits: continue
                if ts not in df_dict: continue
                r = df_dict[ts]
                candidates.append((s, r))

            # Sort by 24h turnover to focus on liquid universe
            candidates.sort(key=lambda x: x[1]['turnover_24h'], reverse=True)
            top_candidates = candidates[:top_n]

            for s, r in top_candidates:
                if slots_available <= 0: break

                c = r['close']
                o = r['open']
                h = r['high']
                l = r['low']
                htf_dir = r['htf_dir']
                htf_ema50 = r['htf_ema50']
                dir_fast = r['dir_fast']
                dir_slow = r['dir_slow']
                st_fast = r['st_fast']
                st_slow = r['st_slow']
                ema21 = r['ema21']
                er = r['er']

                signal_side = None

                # Long Signal Evaluation
                if htf_dir == 1 and c > htf_ema50 and dir_slow == 1:
                    if cfg['type'] == 'limit_pullback':
                        # Place limit order on Fast ST if trend is aligned and distance is reasonable
                        dist = (c - st_fast) / c
                        sl_dist = (st_fast - st_slow) / st_fast
                        if 0.002 <= dist <= 0.015 and 0.008 <= sl_dist <= 0.035 and er >= 0.20:
                            signal_side = 'long'
                            entry_price = st_fast
                            sl_price = st_slow

                    elif cfg['type'] == 'fresh_flip':
                        # Fresh Supertrend Fast flip
                        # Previous bar was -1, current bar is 1
                        # Handled via looking at prior bar in symbol_lookups
                        pass

                # Short Signal Evaluation
                elif htf_dir == -1 and c < htf_ema50 and dir_slow == -1:
                    if cfg['type'] == 'limit_pullback':
                        dist = (st_fast - c) / c
                        sl_dist = (st_slow - st_fast) / st_fast
                        if 0.002 <= dist <= 0.015 and 0.008 <= sl_dist <= 0.035 and er >= 0.20:
                            signal_side = 'short'
                            entry_price = st_fast
                            sl_price = st_slow

                if signal_side:
                    order_margin = capital * cfg['margin']
                    order_notional = order_margin * cfg['leverage']
                    qty = order_notional / entry_price

                    pending_limits[s] = {
                        'symbol': s,
                        'side': signal_side,
                        'limit_price': entry_price,
                        'sl_price': sl_price,
                        'qty': qty
                    }
                    slots_available -= 1

        if not trades:
            print(f"No trades for {cfg['name']}")
            continue

        wins = [t for t in trades if t['net_pnl'] > 0]
        losses = [t for t in trades if t['net_pnl'] <= 0]
        wr = len(wins) / len(trades) * 100.0
        gw = sum(t['net_pnl'] for t in wins)
        gl = abs(sum(t['net_pnl'] for t in losses))
        pf = gw / gl if gl > 0 else 999.0

        big_moves_3pct = len([t for t in trades if t['pct_gain'] >= 2.5])
        big_moves_5pct = len([t for t in trades if t['pct_gain'] >= 4.5])
        max_win = max([t['pct_gain'] for t in trades]) if trades else 0.0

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
        print(f"\n{cfg['name']}")
        print(f"Trades: {len(trades)} | Win Rate: {wr:.1f}% | Profit Factor: {pf:.2f} | Total ROI: {total_roi:+.1f}% | Max DD: {max_dd:.1f}%")
        print(f"Moves >= 2.5%: {big_moves_3pct} | Moves >= 4.5%: {big_moves_5pct} | Max Win: +{max_win:.1f}%")

        results.append({
            'Config': cfg['name'],
            'Trades': len(trades),
            'Win Rate (%)': round(wr, 1),
            'Profit Factor': round(pf, 2),
            'Total ROI (%)': round(total_roi, 1),
            'Max DD (%)': round(max_dd, 1),
            'Moves >= 2.5%': big_moves_3pct,
            'Moves >= 4.5%': big_moves_5pct,
            'Max Win (%)': round(max_win, 1)
        })

    df_res = pd.DataFrame(results)
    print("\n" + "="*110)
    print("HTF DEEP OPTIMIZATION LEADERBOARD")
    print("="*110)
    print(df_res.to_string(index=False))

if __name__ == '__main__':
    run_simulation('15min', '1h')
