#!/usr/bin/env python3
"""
Test HTF Sniper with MTF Indicator Engine across Timeframe Pairs:
Pairs to test:
1. LTF 5m / HTF 15m
2. LTF 5m / HTF 30m
3. LTF 15m / HTF 60m

Targets:
- Big Move Target 1: 50% @ +1.5% + 50% @ +3.5%
- Big Move Target 2: 50% @ +2.0% + 50% @ +5.0%
- Big Move Target 3: 50% @ +2.0% + 50% Runner (Trail Slow ST)
- Fixed Big Wave: 100% @ +3.0%
- Fixed Big Wave: 100% @ +5.0%
"""
import sys
import os
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timezone

sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')
import importlib
one_min = importlib.import_module('1min')
compute_all_indicators_mtf = one_min.compute_all_indicators_mtf
calculate_scalping_metrics = one_min.calculate_scalping_metrics

def run_htf_pair_sim(symbol_records, start_ms, end_ms, ltf_mins=5, tp_type='split_2_5', direction='both', leverage=5.0, margin_pct=0.20, max_trades=3):
    all_timestamps = sorted(list(set.union(*[set(recs.keys()) for recs in symbol_records.values()])))

    maker_fee_rate = 0.0002
    taker_fee_rate = 0.00055
    normal_slippage = 0.0002
    sl_slippage = 0.0005
    funding_rate_8h = 0.0001
    bars_per_8h = int(480 / ltf_mins)
    min_margin = 5.0 / leverage
    max_notional = 1000.0

    current_balance = 100.0
    active_positions = {}
    pending_orders = {}
    executed_trades = []

    current_candidates = []
    last_poll_ts = None

    for ts in all_timestamps:
        if ts < start_ms: continue
        if ts > end_ms and len(active_positions) == 0: break

        # 1. PIT Discovery every 15 mins (Top Gainers by 24h change)
        minute_of_day = (ts // (60 * 1000)) % (24 * 60)
        if (minute_of_day % 15 == 0) or last_poll_ts is None:
            last_poll_ts = ts
            candidates = []
            for sym, recs in symbol_records.items():
                if ts not in recs: continue
                r = recs[ts]
                to24 = float(r.get('to_24h', 0.0))
                chg24 = float(r.get('chg_24h', 0.0))
                if to24 >= 1_000_000.0:
                    candidates.append((sym, chg24, to24))

            candidates.sort(key=lambda x: x[1], reverse=True)
            current_candidates = [x[0] for x in candidates[:10]]

        # 2. Check Exits on Active Positions
        for sym in list(active_positions.keys()):
            pos = active_positions[sym]
            sym_dict = symbol_records.get(sym)
            if sym_dict is None or ts not in sym_dict: continue
            row = sym_dict[ts]

            o_price = float(row['open'])
            c_price = float(row['close'])
            h_price = float(row['high'])
            l_price = float(row['low'])
            htf_st = int(row['htf_state'])
            ltf_slow_val = float(row['ltf_st_slow'])

            pos['bars_held'] += 1
            ep = pos['entry_price']
            side = pos['direction']
            cat_sl = pos['catastrophic_sl']

            exit_price = None
            exit_reason = None
            exit_slip = normal_slippage

            # Strategy Exits
            if tp_type == 'fixed_3pct':
                tp_target = ep * 1.03 if side == 'LONG' else ep * 0.97
                if (side == 'LONG' and h_price >= tp_target) or (side == 'SHORT' and l_price <= tp_target):
                    exit_price = tp_target
                    exit_reason = 'Fixed TP (+3.0%)'

            elif tp_type == 'fixed_5pct':
                tp_target = ep * 1.05 if side == 'LONG' else ep * 0.95
                if (side == 'LONG' and h_price >= tp_target) or (side == 'SHORT' and l_price <= tp_target):
                    exit_price = tp_target
                    exit_reason = 'Fixed TP (+5.0%)'

            elif tp_type.startswith('split'):
                # tp_type can be 'split_1_5_3_5', 'split_2_5', 'split_2_runner'
                tp1_pct = 0.015 if '1_5' in tp_type else 0.020
                tp2_pct = 0.035 if '3_5' in tp_type else (0.050 if '2_5' in tp_type else None)

                if not pos['tp1_hit']:
                    tp1_target = ep * (1.0 + tp1_pct) if side == 'LONG' else ep * (1.0 - tp1_pct)
                    if (side == 'LONG' and h_price >= tp1_target) or (side == 'SHORT' and l_price <= tp1_target):
                        pos['tp1_hit'] = True
                        pnl_leg1 = (tp1_target - ep) * (pos['orig_qty'] * 0.5) if side == 'LONG' else (ep - tp1_target) * (pos['orig_qty'] * 0.5)
                        fees_leg1 = (tp1_target * pos['orig_qty'] * 0.5 * taker_fee_rate) + (ep * pos['orig_qty'] * 0.5 * maker_fee_rate)
                        net_leg1 = pnl_leg1 - fees_leg1
                        current_balance += net_leg1
                        pos['pnl_accum'] += net_leg1
                        pos['qty'] = pos['orig_qty'] * 0.5
                        pos['sl_price'] = ep * (1.0 + 0.001) if side == 'LONG' else ep * (1.0 - 0.001)

                if pos['tp1_hit']:
                    if tp2_pct is not None:
                        tp2_target = ep * (1.0 + tp2_pct) if side == 'LONG' else ep * (1.0 - tp2_pct)
                        if (side == 'LONG' and h_price >= tp2_target) or (side == 'SHORT' and l_price <= tp2_target):
                            exit_price = tp2_target
                            exit_reason = f'Stage 2 TP (+{tp2_pct*100:.1f}%)'

                    if exit_price is None:
                        # Runner trailing slow ST on close
                        if side == 'LONG':
                            sl_ref = max(pos['sl_price'], ltf_slow_val)
                            if c_price < sl_ref or l_price <= pos['sl_price']:
                                exit_price = min(c_price, sl_ref) * (1.0 - normal_slippage)
                                exit_reason = 'Runner Trailing SL'
                        else:
                            sl_ref = min(pos['sl_price'], ltf_slow_val)
                            if c_price > sl_ref or h_price >= pos['sl_price']:
                                exit_price = max(c_price, sl_ref) * (1.0 + normal_slippage)
                                exit_reason = 'Runner Trailing SL'

            # Stop Loss Check
            if exit_price is None:
                if side == 'LONG':
                    if l_price <= cat_sl:
                        exit_slip = sl_slippage
                        exit_price = min(o_price, cat_sl) * (1.0 - sl_slippage)
                        exit_reason = 'Catastrophic Stop (-3.0%)'
                    elif not pos.get('tp1_hit', False) and c_price < ltf_slow_val:
                        exit_price = c_price * (1.0 - normal_slippage)
                        exit_reason = 'LTF Slow ST Close Exit'
                else:
                    if h_price >= cat_sl:
                        exit_slip = sl_slippage
                        exit_price = max(o_price, cat_sl) * (1.0 + sl_slippage)
                        exit_reason = 'Catastrophic Stop (-3.0%)'
                    elif not pos.get('tp1_hit', False) and c_price > ltf_slow_val:
                        exit_price = c_price * (1.0 + normal_slippage)
                        exit_reason = 'LTF Slow ST Close Exit'

            if exit_price is not None:
                qty_rem = pos['qty']
                gross = (exit_price - ep) * qty_rem if side == 'LONG' else (ep - exit_price) * qty_rem
                fees = exit_price * qty_rem * taker_fee_rate
                if not pos.get('tp1_hit', False):
                    fees += ep * pos['orig_qty'] * maker_fee_rate
                slip_cost = exit_price * qty_rem * exit_slip
                funding = (ep * qty_rem) * (int(pos['bars_held'] / bars_per_8h) * funding_rate_8h)
                net_rem = gross - fees - slip_cost - funding
                total_pnl = pos['pnl_accum'] + net_rem
                current_balance += net_rem

                if side == 'LONG':
                    raw_move = (exit_price - ep) / ep * 100.0 if not pos.get('tp1_hit', False) else ((exit_price - ep)/ep * 50) + 1.0
                else:
                    raw_move = (ep - exit_price) / ep * 100.0 if not pos.get('tp1_hit', False) else ((ep - exit_price)/ep * 50) + 1.0

                executed_trades.append({
                    'symbol': sym,
                    'direction': side,
                    'entry_price': ep,
                    'exit_price': exit_price,
                    'net_pnl': total_pnl,
                    'pct_gain': raw_move,
                    'bars_held': pos['bars_held'],
                    'reason': exit_reason
                })
                del active_positions[sym]

        # 3. Check Pending Orders Fills
        for sym in list(pending_orders.keys()):
            order = pending_orders[sym]
            sym_dict = symbol_records.get(sym)
            if sym_dict is None or ts not in sym_dict:
                del pending_orders[sym]
                continue
            row = sym_dict[ts]
            h_price = float(row['high'])
            l_price = float(row['low'])
            limit_p = order['limit_price']
            side = order['direction']

            filled = False
            fill_p = None
            if side == 'LONG' and l_price <= limit_p:
                fill_p = limit_p
                filled = True
            elif side == 'SHORT' and h_price >= limit_p:
                fill_p = limit_p
                filled = True

            if filled:
                qty = order['order_notional'] / fill_p
                cat_sl = fill_p * 0.97 if side == 'LONG' else fill_p * 1.03
                active_positions[sym] = {
                    'symbol': sym,
                    'direction': side,
                    'entry_price': fill_p,
                    'orig_qty': qty,
                    'qty': qty,
                    'order_notional': order['order_notional'],
                    'catastrophic_sl': cat_sl,
                    'sl_price': float(row['ltf_st_slow']),
                    'tp1_hit': False,
                    'pnl_accum': 0.0,
                    'bars_held': 0
                }
                del pending_orders[sym]

        # 4. Order Placement
        total_committed = len(active_positions) + len(pending_orders)
        for target_sym in current_candidates:
            if total_committed >= max_trades: break
            if target_sym in active_positions: continue

            sym_dict = symbol_records.get(target_sym)
            if sym_dict is None or ts not in sym_dict: continue
            row = sym_dict[ts]

            long_ready = bool(row['long_ready'])
            short_ready = bool(row['short_ready'])
            st_fast_val = float(row['ltf_st_fast'])

            desired_side = None
            if direction in ['both', 'long'] and long_ready:
                desired_side = 'LONG'
            elif direction in ['both', 'short'] and short_ready:
                desired_side = 'SHORT'

            if desired_side is None:
                if target_sym in pending_orders:
                    del pending_orders[target_sym]
                continue

            margin_locked = min(max(min_margin, current_balance * margin_pct), current_balance * 0.90)
            order_notional = min(margin_locked * leverage, max_notional)
            if order_notional < 5.0: continue

            pending_orders[target_sym] = {
                'symbol': target_sym,
                'direction': desired_side,
                'limit_price': st_fast_val,
                'order_notional': order_notional
            }
            total_committed += 1

    if not executed_trades:
        return {'trades': 0, 'wr': 0.0, 'pf': 0.0, 'roi': 0.0, 'dd': 0.0, 'moves_2_5': 0, 'moves_5': 0, 'max_win': 0.0}

    wins = [t for t in executed_trades if t['net_pnl'] > 0]
    losses = [t for t in executed_trades if t['net_pnl'] <= 0]
    wr = len(wins) / len(executed_trades) * 100.0
    gw = sum(t['net_pnl'] for t in wins)
    gl = abs(sum(t['net_pnl'] for t in losses))
    pf = gw / gl if gl > 0 else 999.0

    moves_2_5 = len([t for t in executed_trades if t['pct_gain'] >= 2.0])
    moves_5 = len([t for t in executed_trades if t['pct_gain'] >= 4.0])
    max_win = max([t['pct_gain'] for t in executed_trades])

    curve = [100.0]
    curr = 100.0
    for t in executed_trades:
        curr += t['net_pnl']
        curve.append(curr)
    pk = curve[0]
    max_dd = 0.0
    for b in curve:
        if b > pk: pk = b
        dd = (pk - b) / pk * 100.0
        if dd > max_dd: max_dd = dd

    roi = (current_balance - 100.0) / 100.0 * 100.0
    return {
        'trades': len(executed_trades),
        'wr': wr,
        'pf': pf,
        'roi': roi,
        'dd': max_dd,
        'moves_2_5': moves_2_5,
        'moves_5': moves_5,
        'max_win': max_win
    }

def main():
    print("Loading September 2026 dataset (Aug 30 to Oct 01, 2026)...")
    cache_path = 'data_cache/pit_universe_1m_2026-09-01_30d_option_a_top3.pkl'
    with open(cache_path, 'rb') as f:
        pkg = pickle.load(f)
    raw_data = pkg['data']

    timeframe_pairs = [
        ("Pair A: LTF 5m / HTF 15m", 5, 15),
        ("Pair B: LTF 5m / HTF 30m", 5, 30),
        ("Pair C: LTF 15m / HTF 60m", 15, 60),
    ]

    tp_variations = [
        ("Split 50% @ +1.5% + 50% @ +3.5% (BE Ratchet)", 'split_1_5_3_5'),
        ("Split 50% @ +2.0% + 50% @ +5.0% (BE Ratchet)", 'split_2_5'),
        ("Split 50% @ +2.0% + 50% Runner (Trail Slow ST)", 'split_2_runner'),
        ("Fixed Wave: 100% @ +3.0%", 'fixed_3pct'),
    ]

    all_results = []

    for pair_name, ltf, htf in timeframe_pairs:
        print(f"\nComputing indicators for {pair_name}...")
        dfs = {}
        for sym, df in raw_data.items():
            if len(df) >= 2880:
                p = compute_all_indicators_mtf(df.copy(), ltf, htf)
                if p is not None: dfs[sym] = p

        recs = {s: {int(r['timestamp']): r for r in df.to_dict('records')} for s, df in dfs.items()}
        start_ms = int(datetime(2026, 9, 1, tzinfo=timezone.utc).timestamp() * 1000)
        end_ms = int(datetime(2026, 9, 28, tzinfo=timezone.utc).timestamp() * 1000)

        for tp_label, tp_code in tp_variations:
            res = run_htf_pair_sim(recs, start_ms, end_ms, ltf_mins=ltf, tp_type=tp_code, direction='both', leverage=5.0, margin_pct=0.20, max_trades=3)
            print(f"[{pair_name}] {tp_label} -> Trades: {res['trades']}, WR: {res['wr']:.1f}%, PF: {res['pf']:.2f}, ROI: {res['roi']:+.1f}%, DD: {res['dd']:.1f}%, Moves>=2%: {res['moves_2_5']}, Max: +{res['max_win']:.1f}%")
            all_results.append({
                'Timeframe Pair': pair_name,
                'Target Model': tp_label,
                'Trades': res['trades'],
                'Win Rate (%)': round(res['wr'], 1),
                'Profit Factor': round(res['pf'], 2),
                'Compounded ROI (%)': round(res['roi'], 1),
                'Max DD (%)': round(res['dd'], 1),
                'Moves >= 2.0%': res['moves_2_5'],
                'Moves >= 4.0%': res['moves_5'],
                'Max Move (%)': round(res['max_win'], 1)
            })

    df_out = pd.DataFrame(all_results)
    print("\n" + "="*120)
    print("HTF SNIPER TIMEFRAME PAIR & TARGET MODEL COMPARISON (SEPTEMBER 28-DAY)")
    print("="*120)
    print(df_out.to_string(index=False))
    df_out.to_csv('backtest_results/htf_sniper_mtf_pairs_sep28d.csv', index=False)

if __name__ == '__main__':
    main()
