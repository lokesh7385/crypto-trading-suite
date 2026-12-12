#!/usr/bin/env python3
"""
Backtest Study: Scanner Filter Analysis
Comparing:
1. Top 10 Gainers (Current Live Strategy)
2. Top 20 Gainers
3. All Positive Gainers (chg_24h > 0%, No Top N cutoff)
4. All Liquid Movers (Unfiltered)

Across:
- September 2026 (23 days)
- Summer 2026 (90 days)
Under:
- 1 Slot Sniper @ 90% Margin (10x Leverage)
- 100% Full TP @ +0.60% + ST_Slow Trailing SL + Macro 5m Invalidation
- 10:00 AM to 8:00 PM IST Session Filter (EOD Auto-Flatten)
"""

import os
import sys
import gc
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta

sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')

from importlib import import_module
mod = import_module("1min")
load_or_fetch_1m_universe = getattr(mod, "load_or_fetch_1m_universe")
compute_all_indicators_mtf = getattr(mod, "compute_all_indicators_mtf")


def run_custom_scanner_simulation(
    symbol_records,
    start_ms,
    end_ms,
    scanner_mode='top_10',
    min_sl_dist_pct=0.70,
    tp_pct=0.006,
    initial_equity=10.0,
    margin_pct=0.90,
    leverage=10.0,
    max_concurrent_trades=1,
    cooldown_bars=15,
    session_start_ist='10:00',
    session_end_ist='20:00',
    min_turnover=3_000_000.0,
    poll_interval_mins=15
):
    maker_fee_rate = 0.0002
    taker_fee_rate = 0.00055
    normal_slippage = 0.0002

    all_timestamps = sorted(list(set.union(*[set(recs.keys()) for recs in symbol_records.values()])))

    s_parts = session_start_ist.strip().split(':')
    e_parts = session_end_ist.strip().split(':')
    session_start_min = int(s_parts[0]) * 60 + int(s_parts[1])
    session_end_min = int(e_parts[0]) * 60 + int(e_parts[1])

    current_balance = initial_equity
    active_positions = {}
    pending_orders = {}
    last_exit_ts = {}
    executed_trades = []

    current_candidates = []
    last_poll_ts = None
    bar_ms = 60 * 1000

    def process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate):
        nonlocal current_balance
        entry_price = pos['entry_price']
        exit_qty = pos['qty']
        order_notional = pos['order_notional']
        bars_held = pos['bars_held']
        side = pos['direction']

        entry_fee = order_notional * maker_fee_rate
        exit_notional = exit_price * exit_qty
        exit_fee = exit_notional * taker_fee_rate
        total_fees = entry_fee + exit_fee

        total_slippage = exit_notional * exit_slip_rate
        total_friction = total_fees + total_slippage

        gross_pnl = (exit_price - entry_price) * exit_qty if side == 'LONG' else (entry_price - exit_price) * exit_qty
        net_pnl = gross_pnl - total_friction

        current_balance += net_pnl
        return_pct = (net_pnl / order_notional) * 100.0 if order_notional > 0 else 0.0

        executed_trades.append({
            'symbol': pos['symbol'],
            'direction': side,
            'entry_time': pos['entry_time'],
            'exit_time': ts,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'qty': exit_qty,
            'notional': order_notional,
            'net_pnl': net_pnl,
            'return_pct': return_pct,
            'ending_balance': current_balance,
            'exit_reason': exit_reason,
            'bars_held': bars_held
        })
        last_exit_ts[pos['symbol']] = ts

    for ts in all_timestamps:
        if ts < start_ms:
            continue
        if ts > end_ms and len(active_positions) == 0:
            break

        dt_utc = datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc)
        ist_min = ((dt_utc.hour + 5) * 60 + dt_utc.minute + 30) % 1440
        in_session = (session_start_min <= ist_min < session_end_min)

        if not in_session and len(active_positions) > 0:
            for active_sym in list(active_positions.keys()):
                sym_dict = symbol_records.get(active_sym)
                if sym_dict is not None and ts in sym_dict:
                    row = sym_dict[ts]
                    c_price = float(row['close'])
                    active_positions[active_sym]['bars_held'] += 1
                    exit_price = c_price * (1.0 - normal_slippage) if active_positions[active_sym]['direction'] == 'LONG' else c_price * (1.0 + normal_slippage)
                    process_exit(active_positions[active_sym], row, ts, exit_price, 'Session Close (EOD Flat)', normal_slippage)
                    del active_positions[active_sym]

        if not in_session and len(pending_orders) > 0:
            pending_orders.clear()

        # 1. EVALUATE EXITS ON ACTIVE POSITIONS
        for active_sym in list(active_positions.keys()):
            sym_dict = symbol_records.get(active_sym)
            if sym_dict is None or ts not in sym_dict:
                continue
            row = sym_dict[ts]
            pos = active_positions[active_sym]
            pos['bars_held'] += 1

            o_price = float(row['open'])
            h_price = float(row['high'])
            l_price = float(row['low'])
            c_price = float(row['close'])
            side = pos['direction']
            tp_target = pos['tp_price']

            # Take Profit (+0.60%)
            if side == 'LONG' and h_price >= tp_target:
                ex_p = tp_target * (1.0 - normal_slippage)
                process_exit(pos, row, ts, ex_p, f'Full TP (+{tp_pct*100:.1f}%)', normal_slippage)
                del active_positions[active_sym]
                continue
            elif side == 'SHORT' and l_price <= tp_target:
                ex_p = tp_target * (1.0 + normal_slippage)
                process_exit(pos, row, ts, ex_p, f'Full TP (+{tp_pct*100:.1f}%)', normal_slippage)
                del active_positions[active_sym]
                continue

            # Trailing Stop: 1m ST_Slow
            ltf_slow = float(row['ltf_st_slow'])
            trail_exit = False
            ex_price = None
            ex_reason = None
            if side == 'LONG':
                if l_price <= ltf_slow:
                    trail_exit = True
                    ex_price = min(o_price, ltf_slow) * (1.0 - normal_slippage)
                    ex_reason = 'LTF ST_Slow Trailing Stop'
                elif int(row['htf_state']) != 1:
                    trail_exit = True
                    ex_price = c_price * (1.0 - normal_slippage)
                    ex_reason = 'HTF Macro Trend Invalidation'
            else:
                if h_price >= ltf_slow:
                    trail_exit = True
                    ex_price = max(o_price, ltf_slow) * (1.0 + normal_slippage)
                    ex_reason = 'LTF ST_Slow Trailing Stop'
                elif int(row['htf_state']) != -1:
                    trail_exit = True
                    ex_price = c_price * (1.0 + normal_slippage)
                    ex_reason = 'HTF Macro Trend Invalidation'

            if trail_exit:
                process_exit(pos, row, ts, ex_price, ex_reason, normal_slippage)
                del active_positions[active_sym]
                continue

        # 2. DISCOVERY & CANDIDATE REFRESH (Every 15 min)
        minute_of_day = (ts // (60 * 1000)) % (24 * 60)
        is_poll_bar = (minute_of_day % poll_interval_mins == 0)

        if is_poll_bar or last_poll_ts is None:
            last_poll_ts = ts
            candidates = []
            for sym, recs in symbol_records.items():
                if ts not in recs:
                    continue
                r = recs[ts]
                to24 = float(r.get('to_24h', 0.0))
                chg24 = float(r.get('chg_24h', 0.0))
                if to24 >= min_turnover:
                    candidates.append((sym, chg24, to24))

            candidates.sort(key=lambda x: x[1], reverse=True)

            if scanner_mode == 'top_10':
                current_candidates = [x[0] for x in candidates[:10]]
            elif scanner_mode == 'top_20':
                current_candidates = [x[0] for x in candidates[:20]]
            elif scanner_mode == 'all_positive':
                current_candidates = [x[0] for x in candidates if x[1] > 0.0]
            elif scanner_mode == 'all_liquid':
                current_candidates = [x[0] for x in candidates]

        # 3. PENDING LIMIT ORDERS: FILL CHECK & CANCELLATION
        for sym in list(pending_orders.keys()):
            if not in_session:
                del pending_orders[sym]
                continue

            order = pending_orders[sym]
            sym_dict = symbol_records.get(sym)
            if sym_dict is None or ts not in sym_dict:
                del pending_orders[sym]
                continue

            row = sym_dict[ts]
            h_price = float(row['high'])
            l_price = float(row['low'])
            limit_price = order['limit_price']
            side = order['direction']

            htf_st = int(row['htf_state'])
            fast_dir = int(row['ltf_st_fast_dir'])
            slow_dir = int(row['ltf_st_slow_dir'])

            is_valid_trend = (side == 'LONG' and htf_st == 1 and fast_dir == 1 and slow_dir == 1) or \
                             (side == 'SHORT' and htf_st == -1 and fast_dir == -1 and slow_dir == -1)

            if not is_valid_trend or sym not in current_candidates:
                del pending_orders[sym]
                continue

            filled = False
            fill_price = None
            if side == 'LONG' and l_price <= limit_price:
                filled = True
                fill_price = limit_price
            elif side == 'SHORT' and h_price >= limit_price:
                filled = True
                fill_price = limit_price

            if filled:
                order_notional = order['order_notional']
                qty = order_notional / fill_price if fill_price > 0 else 0.0
                tp_target = fill_price * (1.0 + tp_pct) if side == 'LONG' else fill_price * (1.0 - tp_pct)
                sl_target = float(row['ltf_st_slow'])

                active_positions[sym] = {
                    'symbol': sym,
                    'direction': side,
                    'entry_time': ts,
                    'entry_price': fill_price,
                    'qty': qty,
                    'order_notional': order_notional,
                    'margin_used': order['margin_used'],
                    'tp_price': tp_target,
                    'sl_price': sl_target,
                    'bars_held': 0
                }
                del pending_orders[sym]

        # 4. ENTRY GENERATION & LIMIT ORDER PLACEMENT
        if in_session and len(active_positions) < max_concurrent_trades:
            total_active_or_pending = len(active_positions) + len(pending_orders)
            slots_available = max_concurrent_trades - total_active_or_pending

            if slots_available > 0:
                for sym in current_candidates:
                    if sym in active_positions or sym in pending_orders:
                        continue

                    if cooldown_bars > 0 and sym in last_exit_ts:
                        if (ts - last_exit_ts[sym]) < (cooldown_bars * bar_ms):
                            continue

                    sym_dict = symbol_records.get(sym)
                    if sym_dict is None or ts not in sym_dict:
                        continue

                    row = sym_dict[ts]
                    htf_st = int(row['htf_state'])
                    fast_dir = int(row['ltf_st_fast_dir'])
                    slow_dir = int(row['ltf_st_slow_dir'])
                    c_price = float(row['close'])
                    fast_val = float(row['ltf_st_fast'])
                    slow_val = float(row['ltf_st_slow'])

                    dist_pct = abs(fast_val - slow_val) / fast_val * 100.0
                    if dist_pct < min_sl_dist_pct:
                        continue

                    desired_side = None
                    if htf_st == 1 and fast_dir == 1 and slow_dir == 1 and c_price > fast_val:
                        desired_side = 'LONG'
                    elif htf_st == -1 and fast_dir == -1 and slow_dir == -1 and c_price < fast_val:
                        desired_side = 'SHORT'

                    if desired_side is not None:
                        margin = current_balance * margin_pct
                        order_notional = margin * leverage

                        pending_orders[sym] = {
                            'symbol': sym,
                            'direction': desired_side,
                            'limit_price': fast_val,
                            'order_notional': order_notional,
                            'margin_used': margin,
                            'created_ts': ts
                        }
                        slots_available -= 1
                        if slots_available <= 0:
                            break

        for sym, order in list(pending_orders.items()):
            sym_dict = symbol_records.get(sym)
            if sym_dict is not None and ts in sym_dict:
                row = sym_dict[ts]
                order['limit_price'] = float(row['ltf_st_fast'])

    return executed_trades, current_balance


def analyze_trades(trades, initial_balance=10.0):
    n_trades = len(trades)
    if n_trades == 0:
        return {
            'trades': 0, 'win_rate': 0.0, 'pf': 0.0,
            'ending_balance': initial_balance, 'roi': 0.0, 'max_dd': 0.0,
            'avg_trade_pnl': 0.0
        }

    wins = [t for t in trades if t['net_pnl'] > 0]
    losses = [t for t in trades if t['net_pnl'] < 0]
    wr = (len(wins) / n_trades) * 100.0
    gross_win = sum(t['net_pnl'] for t in wins)
    gross_loss = abs(sum(t['net_pnl'] for t in losses))
    pf = (gross_win / gross_loss) if gross_loss > 0 else 999.0

    ending_bal = trades[-1]['ending_balance']
    roi = ((ending_bal - initial_balance) / initial_balance) * 100.0

    balances = [initial_balance] + [t['ending_balance'] for t in trades]
    peak = balances[0]
    max_dd = 0.0
    for b in balances:
        if b > peak:
            peak = b
        dd = (peak - b) / peak * 100.0 if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

    return {
        'trades': n_trades,
        'win_rate': wr,
        'pf': pf,
        'ending_balance': ending_bal,
        'roi': roi,
        'max_dd': max_dd,
        'avg_trade_pnl': sum(t['net_pnl'] for t in trades) / n_trades
    }


def main():
    print("=" * 95, flush=True)
    print(" 🚀 SCANNER FILTER COMPARISON: TOP 10 vs TOP 20 vs ALL POSITIVE GAINERS 🚀 ".center(95), flush=True)
    print("=" * 95, flush=True)

    scenarios = [
        ("Top 10 Gainers (Current Baseline)", "top_10", 0.70),
        ("Top 20 Gainers", "top_20", 0.70),
        ("All Positive Gainers (chg24 > 0%)", "all_positive", 0.70),
        ("All Liquid Movers (Unfiltered)", "all_liquid", 0.70),
        ("Top 10 Gainers (Loose MinSL 0.35%)", "top_10", 0.35),
        ("All Positive Gainers (Loose MinSL 0.35%)", "all_positive", 0.35),
    ]

    # --- 1. SEPTEMBER 2026 TEST (23 DAYS) ---
    print("\n📂 Loading September 2026 dataset (23 days, 30 symbols)...", flush=True)
    univ_sep = load_or_fetch_1m_universe("2026-09-01", 23, 30)

    dfs_sep = {}
    for sym, raw_df in univ_sep.items():
        if len(raw_df) >= 1440:
            proc = compute_all_indicators_mtf(raw_df.copy(), 1, 5)
            if proc is not None:
                dfs_sep[sym] = proc

    recs_sep = {
        s: {int(r['timestamp']): r for r in d.to_dict('records')}
        for s, d in dfs_sep.items()
    }

    dt_sep_s = datetime.strptime("2026-09-01", '%Y-%m-%d').replace(tzinfo=timezone.utc)
    sep_s_ms = int(dt_sep_s.timestamp() * 1000)
    sep_e_ms = sep_s_ms + int(23 * 86400 * 1000)

    print("\n" + "=" * 95, flush=True)
    print("📊 1. SEPTEMBER 2026 TEST RESULTS (23 DAYS — LIVE DATA REGIME)", flush=True)
    print("=" * 95, flush=True)
    print(f"{'Scanner Filter':<42} | {'Trades':<6} | {'WinRate':<7} | {'PF':<5} | {'Ending Bal':<11} | {'ROI (%)':<9} | {'MaxDD':<7}", flush=True)
    print("-" * 95, flush=True)

    for label, mode, msl in scenarios:
        trades, end_b = run_custom_scanner_simulation(
            recs_sep, sep_s_ms, sep_e_ms,
            scanner_mode=mode, min_sl_dist_pct=msl, tp_pct=0.006, margin_pct=0.90
        )
        res = analyze_trades(trades, 10.0)
        print(f"{label:<42} | {res['trades']:<6} | {res['win_rate']:>6.1f}% | {res['pf']:>5.2f} | ${res['ending_balance']:>9.2f} | {res['roi']:>+8.1f}% | {res['max_dd']:>5.1f}%", flush=True)

    # Free memory
    del univ_sep, dfs_sep, recs_sep
    gc.collect()

    # --- 2. SUMMER 2026 TEST (90 DAYS) ---
    print("\n📂 Loading Summer 2026 dataset (90 days, 30 symbols)...", flush=True)
    univ_90d = load_or_fetch_1m_universe("2026-06-01", 90, 30)

    dfs_90d = {}
    for sym, raw_df in univ_90d.items():
        if len(raw_df) >= 1440:
            proc = compute_all_indicators_mtf(raw_df.copy(), 1, 5)
            if proc is not None:
                dfs_90d[sym] = proc

    recs_90d = {
        s: {int(r['timestamp']): r for r in d.to_dict('records')}
        for s, d in dfs_90d.items()
    }

    dt_90d_s = datetime.strptime("2026-06-01", '%Y-%m-%d').replace(tzinfo=timezone.utc)
    d90_s_ms = int(dt_90d_s.timestamp() * 1000)
    d90_e_ms = d90_s_ms + int(90 * 86400 * 1000)

    print("\n" + "=" * 95, flush=True)
    print("📊 2. 90-DAY SUMMER TEST RESULTS (JUNE 1 – SEPTEMBER 1, 2026)", flush=True)
    print("=" * 95, flush=True)
    print(f"{'Scanner Filter':<42} | {'Trades':<6} | {'WinRate':<7} | {'PF':<5} | {'Ending Bal':<11} | {'ROI (%)':<9} | {'MaxDD':<7}", flush=True)
    print("-" * 95, flush=True)

    for label, mode, msl in scenarios:
        trades, end_b = run_custom_scanner_simulation(
            recs_90d, d90_s_ms, d90_e_ms,
            scanner_mode=mode, min_sl_dist_pct=msl, tp_pct=0.006, margin_pct=0.90
        )
        res = analyze_trades(trades, 10.0)
        print(f"{label:<42} | {res['trades']:<6} | {res['win_rate']:>6.1f}% | {res['pf']:>5.2f} | ${res['ending_balance']:>9.2f} | {res['roi']:>+8.1f}% | {res['max_dd']:>5.1f}%", flush=True)

    del univ_90d, dfs_90d, recs_90d
    gc.collect()

    print("\n" + "=" * 95, flush=True)
    print("✅ Study Complete! Results ready for report.", flush=True)
    print("=" * 95, flush=True)


if __name__ == '__main__':
    main()
