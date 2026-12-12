#!/usr/bin/env python3
"""
Benchmark Partial Take-Profit Strategies:
1. 100% @ 1.0% TP (Baseline)
2. 100% @ 3.0% TP (Baseline)
3. 100% Pure Dynamic Trailing SL (Baseline)
4. Split 50/50: 50% @ 1.0% TP + 50% @ 3.0% TP (with Breakeven stop after TP1)
5. Split 50/50: 50% @ 1.0% TP + 50% @ 3.0% TP (with Trailing Slow ST after TP1)
6. Split 50/50: 50% @ 1.0% TP + 50% Pure Trailing Runner (BE ratchet after TP1) -> Squeeze max profit
7. Split 50/50: 50% @ 1.0% TP + 50% Pure Trailing Runner (Trailing Slow ST after TP1)
"""

import sys
import os
import time
import math
from datetime import datetime, timedelta, timezone
import pandas as pd
import numpy as np

sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')

import importlib
one_min = importlib.import_module('1min')
load_or_fetch_1m_universe = one_min.load_or_fetch_1m_universe
compute_all_indicators_mtf = one_min.compute_all_indicators_mtf
calculate_scalping_metrics = one_min.calculate_scalping_metrics


def run_partial_tp_simulation(
    symbol_records,
    start_ms,
    end_ms,
    strategy_type='split_1_3_be', 
    # 'fixed_1pct', 'fixed_3pct', 'pure_trailing',
    # 'split_1_3_be', 'split_1_3_trail',
    # 'split_1_runner_be', 'split_1_runner_trail'
    direction='both',
    catastrophic_sl_pct=0.03,
    min_sl_dist_pct=0.30,
    cooldown_bars=15,
    initial_equity=10.0,
    margin_pct=0.10,
    leverage=10.0,
    min_notional=5.0,
    max_notional=500.0,
    max_concurrent_trades=5,
    circuit_breaker=2.0,
    session_filter=True,
    session_start_ist='10:00',
    session_end_ist='20:00',
    session_close_eod=True,
    top_n=10,
    min_turnover=3_000_000.0,
    poll_interval_mins=15
):
    all_timestamps = sorted(list(set.union(*[set(recs.keys()) for recs in symbol_records.values()])))

    session_start_min = 10 * 60
    session_end_min = 20 * 60
    ist_offset_ms = (5 * 3600 + 30 * 60) * 1000

    maker_fee_rate = 0.0002
    taker_fee_rate = 0.00055
    normal_slippage = 0.0002
    sl_slippage = 0.0005
    funding_rate_8h = 0.0001
    bars_per_8h = 480
    bar_ms = 60 * 1000
    min_margin = min_notional / leverage

    current_balance = initial_equity
    active_positions = {}
    pending_orders = {}
    last_exit_ts = {}
    executed_trades = []
    circuit_breaker_tripped = False

    current_candidates = []
    last_poll_ts = None

    def process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate, exit_fraction=1.0):
        nonlocal current_balance
        entry_price = pos['entry_price']
        exit_qty = pos['qty'] * exit_fraction
        order_notional = pos['order_notional'] * exit_fraction
        bars_held = pos['bars_held']
        side = pos['direction']

        entry_fee = order_notional * maker_fee_rate
        exit_notional = exit_price * exit_qty
        exit_fee = exit_notional * taker_fee_rate
        total_fees = entry_fee + exit_fee

        exit_slip = exit_notional * exit_slip_rate
        total_slippage = exit_slip

        funding_events = int(bars_held / bars_per_8h)
        funding_drag = order_notional * (funding_events * funding_rate_8h)
        total_friction = total_fees + total_slippage + funding_drag

        gross_pnl = (exit_price - entry_price) * exit_qty if side == 'LONG' else (entry_price - exit_price) * exit_qty
        net_pnl = gross_pnl - total_friction
        return_pct = (net_pnl / order_notional) * 100.0 if order_notional > 0 else 0.0

        current_balance += net_pnl
        cum_roi_pct = ((current_balance - initial_equity) / initial_equity) * 100.0

        executed_trades.append({
            'symbol': pos['symbol'],
            'direction': side,
            'entry_time': pos['entry_time'],
            'exit_time': ts,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'order_notional': order_notional,
            'qty': exit_qty,
            'gross_pnl': gross_pnl,
            'exchange_fees': total_fees,
            'slippage_cost': total_slippage,
            'funding_drag': funding_drag,
            'total_friction': total_friction,
            'net_pnl': net_pnl,
            'return_pct': return_pct,
            'ending_balance': current_balance,
            'cumulative_roi_pct': cum_roi_pct,
            'exit_reason': exit_reason,
            'bars_held': bars_held,
            'fraction': exit_fraction
        })

        if exit_fraction >= 1.0 or pos['qty'] <= exit_qty * 1.01:
            last_exit_ts[pos['symbol']] = ts
            return True
        else:
            pos['qty'] -= exit_qty
            pos['order_notional'] -= order_notional
            pos['margin_locked'] -= (pos['margin_locked'] * exit_fraction)
            return False

    def check_and_exit_position(sym, row, ts):
        pos = active_positions[sym]
        o_price = float(row['open'])
        c_price = float(row['close'])
        h_price = float(row['high'])
        l_price = float(row['low'])
        htf_st = int(row['htf_state'])
        ltf_slow_val = float(row['ltf_st_slow'])

        pos['bars_held'] += 1
        side = pos['direction']
        entry_price = pos['entry_price']
        cat_sl = pos['catastrophic_sl']

        # 1. Catastrophic Stop check
        cat_hit = False
        if side == 'LONG' and l_price <= cat_sl:
            cat_hit = True
            exit_price = min(o_price, cat_sl) * (1.0 - sl_slippage)
        elif side == 'SHORT' and h_price >= cat_sl:
            cat_hit = True
            exit_price = max(o_price, cat_sl) * (1.0 + sl_slippage)

        if cat_hit:
            process_exit(pos, row, ts, exit_price, 'Catastrophic Stop (-3.0%)', sl_slippage, exit_fraction=1.0)
            del active_positions[sym]
            return

        # -------------------------------------------------------------
        # Single-target baselines
        # -------------------------------------------------------------
        if strategy_type == 'fixed_1pct':
            tp1_target = entry_price * 1.01 if side == 'LONG' else entry_price * 0.99
            if (side == 'LONG' and h_price >= tp1_target) or (side == 'SHORT' and l_price <= tp1_target):
                ex_p = tp1_target * (1.0 - normal_slippage) if side == 'LONG' else tp1_target * (1.0 + normal_slippage)
                process_exit(pos, row, ts, ex_p, 'Take Profit Hit (+1.0%)', normal_slippage, exit_fraction=1.0)
                del active_positions[sym]
                return

        elif strategy_type == 'fixed_3pct':
            tp2_target = entry_price * 1.03 if side == 'LONG' else entry_price * 0.97
            if (side == 'LONG' and h_price >= tp2_target) or (side == 'SHORT' and l_price <= tp2_target):
                ex_p = tp2_target * (1.0 - normal_slippage) if side == 'LONG' else tp2_target * (1.0 + normal_slippage)
                process_exit(pos, row, ts, ex_p, 'Take Profit Hit (+3.0%)', normal_slippage, exit_fraction=1.0)
                del active_positions[sym]
                return

        # -------------------------------------------------------------
        # Split 50/50 Strategies:
        # -------------------------------------------------------------
        elif strategy_type in ['split_1_3_be', 'split_1_3_trail', 'split_1_runner_be', 'split_1_runner_trail']:
            tp1_target = entry_price * 1.01 if side == 'LONG' else entry_price * 0.99
            tp2_target = entry_price * 1.03 if side == 'LONG' else entry_price * 0.97

            # Check Leg 1 (50% Take Profit at 1.0%)
            if not pos.get('tp1_hit', False):
                if (side == 'LONG' and h_price >= tp1_target) or (side == 'SHORT' and l_price <= tp1_target):
                    pos['tp1_hit'] = True
                    ex_p = tp1_target * (1.0 - normal_slippage) if side == 'LONG' else tp1_target * (1.0 + normal_slippage)
                    process_exit(pos, row, ts, ex_p, 'TP1 Partial Hit (+1.0% / 50% Size)', normal_slippage, exit_fraction=0.50)
                    
                    # If BE ratchet is enabled for this strategy, move SL to breakeven + buffer
                    if 'be' in strategy_type:
                        pos['be_sl'] = entry_price * 1.0005 if side == 'LONG' else entry_price * 0.9995

            # If TP1 has hit, check Breakeven stop if applicable
            if pos.get('tp1_hit', False) and 'be_sl' in pos:
                be_sl = pos['be_sl']
                if (side == 'LONG' and l_price <= be_sl) or (side == 'SHORT' and h_price >= be_sl):
                    ex_p = min(o_price, be_sl) * (1.0 - normal_slippage) if side == 'LONG' else max(o_price, be_sl) * (1.0 + normal_slippage)
                    process_exit(pos, row, ts, ex_p, 'Breakeven Ratchet Stop (Leg 2)', normal_slippage, exit_fraction=1.0)
                    del active_positions[sym]
                    return

            # Check Leg 2 for 3.0% TP targets (if applicable)
            if pos.get('tp1_hit', False) and strategy_type in ['split_1_3_be', 'split_1_3_trail']:
                if (side == 'LONG' and h_price >= tp2_target) or (side == 'SHORT' and l_price <= tp2_target):
                    ex_p = tp2_target * (1.0 - normal_slippage) if side == 'LONG' else tp2_target * (1.0 + normal_slippage)
                    process_exit(pos, row, ts, ex_p, 'TP2 Final Hit (+3.0% / 50% Size)', normal_slippage, exit_fraction=1.0)
                    del active_positions[sym]
                    return

        # -------------------------------------------------------------
        # Trailing Supertrend Exits (Active for pure_trailing or remaining runner)
        # -------------------------------------------------------------
        trail_exit = False
        ex_price = None
        ex_reason = None

        if side == 'LONG':
            if l_price <= ltf_slow_val:
                trail_exit = True
                ex_price = min(o_price, ltf_slow_val) * (1.0 - normal_slippage)
                ex_reason = 'LTF ST_Slow Trailing Stop'
            elif htf_st != 1:
                trail_exit = True
                ex_price = c_price * (1.0 - normal_slippage)
                ex_reason = 'HTF Macro Invalidation'
            elif c_price < ltf_slow_val:
                trail_exit = True
                ex_price = c_price * (1.0 - normal_slippage)
                ex_reason = 'LTF Slow Supertrend Trailing Exit'
        else:
            if h_price >= ltf_slow_val:
                trail_exit = True
                ex_price = max(o_price, ltf_slow_val) * (1.0 + normal_slippage)
                ex_reason = 'LTF ST_Slow Trailing Stop'
            elif htf_st != -1:
                trail_exit = True
                ex_price = c_price * (1.0 + normal_slippage)
                ex_reason = 'HTF Macro Invalidation'
            elif c_price > ltf_slow_val:
                trail_exit = True
                ex_price = c_price * (1.0 + normal_slippage)
                ex_reason = 'LTF Slow Supertrend Trailing Exit'

        if trail_exit:
            suffix = " (Runner Leg 2)" if pos.get('tp1_hit', False) else ""
            process_exit(pos, row, ts, ex_price, f"{ex_reason}{suffix}", normal_slippage, exit_fraction=1.0)
            del active_positions[sym]

    for ts in all_timestamps:
        if ts < start_ms:
            continue
        if ts > end_ms and len(active_positions) == 0:
            break

        in_session = True
        if session_filter:
            ts_ist_ms = ts + ist_offset_ms
            min_of_day_ist = (ts_ist_ms // 60000) % 1440
            in_session = (session_start_min <= min_of_day_ist <= session_end_min)

        # EOD Close
        if session_close_eod and not in_session and len(active_positions) > 0:
            for active_sym in list(active_positions.keys()):
                sym_dict = symbol_records.get(active_sym)
                if sym_dict is not None and ts in sym_dict:
                    row = sym_dict[ts]
                    c_price = float(row['close'])
                    pos = active_positions[active_sym]
                    pos['bars_held'] += 1
                    exit_price = c_price * (1.0 - normal_slippage) if pos['direction'] == 'LONG' else c_price * (1.0 + normal_slippage)
                    process_exit(pos, row, ts, exit_price, 'Session Close (EOD Flat)', normal_slippage, exit_fraction=1.0)
                    del active_positions[active_sym]

        if not in_session and len(pending_orders) > 0:
            pending_orders.clear()

        # Exits
        for active_sym in list(active_positions.keys()):
            sym_dict = symbol_records.get(active_sym)
            if sym_dict is not None and ts in sym_dict:
                row = sym_dict[ts]
                check_and_exit_position(active_sym, row, ts)
                if current_balance < circuit_breaker:
                    circuit_breaker_tripped = True
                    break

        if circuit_breaker_tripped:
            break

        # Candidate refresh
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
            current_candidates = [x[0] for x in candidates[:top_n]]

        # Pending limit orders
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
                fill_price = limit_price
                filled = True
            elif side == 'SHORT' and h_price >= limit_price:
                fill_price = limit_price
                filled = True

            if filled:
                order_notional = order['order_notional']
                qty = order_notional / fill_price if fill_price > 0 else 0.0
                cat_sl = fill_price * (1.0 - catastrophic_sl_pct) if side == 'LONG' else fill_price * (1.0 + catastrophic_sl_pct)

                active_positions[sym] = {
                    'symbol': sym,
                    'direction': side,
                    'entry_price': fill_price,
                    'entry_time': ts,
                    'margin_locked': order['margin_locked'],
                    'order_notional': order_notional,
                    'qty': qty,
                    'catastrophic_sl': cat_sl,
                    'bars_held': 0,
                    'tp1_hit': False
                }
                del pending_orders[sym]

        # Scan new entries
        if (start_ms <= ts <= end_ms) and in_session:
            total_committed = len(active_positions) + len(pending_orders)
            for target_sym in current_candidates:
                if total_committed >= max_concurrent_trades:
                    break
                if target_sym in active_positions:
                    continue

                if cooldown_bars > 0 and target_sym in last_exit_ts:
                    bars_since = (ts - last_exit_ts[target_sym]) // bar_ms
                    if bars_since < cooldown_bars:
                        continue

                sym_dict = symbol_records.get(target_sym)
                if sym_dict is None or ts not in sym_dict:
                    continue

                row = sym_dict[ts]
                long_ready = bool(row['long_ready'])
                short_ready = bool(row['short_ready'])
                st_fast_val = float(row['ltf_st_fast'])
                st_slow_val = float(row['ltf_st_slow'])

                desired_side = None
                if direction in ['both', 'long'] and long_ready:
                    desired_side = 'LONG'
                elif direction in ['both', 'short'] and short_ready:
                    desired_side = 'SHORT'

                if desired_side is None:
                    if target_sym in pending_orders:
                        del pending_orders[target_sym]
                    continue

                dist_pct = (abs(st_fast_val - st_slow_val) / st_fast_val) * 100.0
                if dist_pct < min_sl_dist_pct:
                    if target_sym in pending_orders:
                        del pending_orders[target_sym]
                    continue

                base_capital = current_balance
                ideal_margin = base_capital * margin_pct
                margin_locked = min(max(min_margin, ideal_margin), current_balance * 0.90)
                order_notional = min(margin_locked * leverage, max_notional)
                if order_notional < min_notional:
                    continue

                if target_sym in pending_orders:
                    pending_orders[target_sym]['limit_price'] = st_fast_val
                    pending_orders[target_sym]['margin_locked'] = margin_locked
                    pending_orders[target_sym]['order_notional'] = order_notional
                else:
                    pending_orders[target_sym] = {
                        'symbol': target_sym,
                        'direction': desired_side,
                        'limit_price': st_fast_val,
                        'margin_locked': margin_locked,
                        'order_notional': order_notional
                    }
                    total_committed += 1

    return executed_trades, current_balance


def benchmark_period(period_name, start_date, duration_str, symbol_records):
    dt_start = datetime.strptime(start_date, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    duration_days = int(duration_str.rstrip('d'))
    dt_end = dt_start + timedelta(days=duration_days)
    start_ms = int(dt_start.timestamp() * 1000)
    end_ms = int(dt_end.timestamp() * 1000)

    strategies = [
        ('fixed_1pct', '1. Baseline: 100% at 1.0% Fixed TP'),
        ('fixed_3pct', '2. Baseline: 100% at 3.0% Fixed TP'),
        ('pure_trailing', '3. Baseline: 100% Pure Trailing SL (Slow ST)'),
        ('split_1_3_be', '4. Split 50/50: 50% @ 1% TP + 50% @ 3% TP (BE Ratchet)'),
        ('split_1_3_trail', '5. Split 50/50: 50% @ 1% TP + 50% @ 3% TP (Trailing Slow ST)'),
        ('split_1_runner_be', '6. Split 50/50: 50% @ 1% TP + 50% Runner (BE Ratchet + Trail) ⭐'),
        ('split_1_runner_trail', '7. Split 50/50: 50% @ 1% TP + 50% Runner (Pure Trail Slow ST)'),
    ]

    print(f"\n================================================================================")
    print(f" BENCHMARK: {period_name.upper()} ({start_date} for {duration_str})")
    print(f"================================================================================")

    rows = []
    for s_code, s_label in strategies:
        trades, ending_balance = run_partial_tp_simulation(
            symbol_records,
            start_ms,
            end_ms,
            strategy_type=s_code,
            direction='both',
            initial_equity=10.0
        )
        m = calculate_scalping_metrics(trades, 10.0, ending_balance)
        rows.append({
            'Strategy': s_label,
            'Total Exits': m['total_trades'],
            'Win Rate %': f"{m['win_rate']:.1f}%",
            'Profit Factor': f"{m['profit_factor']:.2f}",
            'Net Profit ($)': f"${m['net_profit']:+.2f}",
            'Compounded ROI %': f"{m['roi_pct']:+.1f}%",
            'Max DD %': f"{m['max_dd_pct']:.1f}%",
            'Ending Balance ($)': f"${m['ending_balance']:.2f}"
        })

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    return df


def main():
    out_dir = '/media/loki/New Volume6/repos/supertrend/backtest_results'

    # 1. September 19-Day Test
    print("Loading September dataset...")
    raw_sep = load_or_fetch_1m_universe('2026-09-01', 19, 30)
    dfs_sep = {}
    for sym, df in raw_sep.items():
        if len(df) >= 1440:
            p = compute_all_indicators_mtf(df.copy(), 1, 5)
            if p is not None: dfs_sep[sym] = p
    recs_sep = {s: {int(r['timestamp']): r for r in df.to_dict('records')} for s, df in dfs_sep.items()}
    df_sep = benchmark_period("September 19-Day Benchmark", "2026-09-01", "19d", recs_sep)
    df_sep.to_csv(f"{out_dir}/partial_tp_comparison_september_19d.csv", index=False)

    # 2. August 14-Day Test
    print("\nLoading August dataset...")
    raw_aug = load_or_fetch_1m_universe('2026-08-01', 14, 30)
    dfs_aug = {}
    for sym, df in raw_aug.items():
        if len(df) >= 1440:
            p = compute_all_indicators_mtf(df.copy(), 1, 5)
            if p is not None: dfs_aug[sym] = p
    recs_aug = {s: {int(r['timestamp']): r for r in df.to_dict('records')} for s, df in dfs_aug.items()}
    df_aug = benchmark_period("August 14-Day Validation", "2026-08-01", "14d", recs_aug)
    df_aug.to_csv(f"{out_dir}/partial_tp_comparison_august_14d.csv", index=False)


if __name__ == '__main__':
    main()
