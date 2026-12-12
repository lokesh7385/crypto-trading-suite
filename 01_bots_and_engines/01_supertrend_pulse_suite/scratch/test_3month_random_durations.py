#!/usr/bin/env python3
"""
3-Month Multi-Duration Deep Dive: 1.0% TP vs 3.0% TP
Dataset: 90 Days (June 1, 2026 to August 30, 2026) across 30 symbols.
Evaluates:
1. Random Single Days (Sampled across June, July, August)
2. Continuous Durations: 2-day, 5-day, 7-day, 10-day, 15-day (All rolling windows + random sample spotlights)
3. Projected Account Growth over time from $100 starting capital.
"""

import sys
import os
import time
import math
import random
from datetime import datetime, timedelta, timezone
import pandas as pd
import numpy as np

sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')
sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend/scratch')

import importlib
one_min = importlib.import_module('1min')
compute_all_indicators_mtf = one_min.compute_all_indicators_mtf
calculate_scalping_metrics = one_min.calculate_scalping_metrics


def run_full_90d_simulation(
    symbol_records,
    start_ms,
    end_ms,
    tp_pct=0.010,
    direction='both',
    initial_equity=100.0,
    margin_pct=0.10,
    leverage=10.0,
    min_notional=5.0,
    max_notional=2500.0,
    max_concurrent_trades=5,
    cooldown_bars=15,
    catastrophic_sl_pct=0.03,
    min_sl_dist_pct=0.30,
    session_start_ist='10:00',
    session_end_ist='20:00',
    poll_interval_mins=15,
    top_n=10,
    min_turnover=3_000_000.0
):
    """
    Runs full 90-day simulation with compounding, recording:
    - Every executed trade with exact timestamps
    - Daily balance and daily drawdown metrics
    - Equity curve at 1-minute resolution during active trading
    """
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
    
    current_day_str = None
    day_start_balance = current_balance
    day_trades = []
    day_equity_curve = []

    daily_logs = []
    all_executed_trades = []

    def process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate):
        nonlocal current_balance
        entry_price = pos['entry_price']
        order_notional = pos['order_notional']
        qty = pos['qty']
        bars_held = pos['bars_held']
        side = pos['direction']

        entry_fee = order_notional * maker_fee_rate
        exit_notional = exit_price * qty
        exit_fee = exit_notional * taker_fee_rate
        total_fees = entry_fee + exit_fee

        exit_slip = exit_notional * exit_slip_rate
        total_slippage = exit_slip

        funding_events = int(bars_held / bars_per_8h)
        funding_drag = order_notional * (funding_events * funding_rate_8h)
        total_friction = total_fees + total_slippage + funding_drag

        gross_pnl = (exit_price - entry_price) * qty if side == 'LONG' else (entry_price - exit_price) * qty
        net_pnl = gross_pnl - total_friction
        return_pct = (net_pnl / order_notional) * 100.0 if order_notional > 0 else 0.0

        current_balance += net_pnl
        last_exit_ts[pos['symbol']] = ts

        trade_rec = {
            'symbol': pos['symbol'],
            'direction': side,
            'entry_time': pos['entry_time'],
            'exit_time': ts,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'order_notional': order_notional,
            'qty': qty,
            'net_pnl': net_pnl,
            'return_pct': return_pct,
            'balance_after': current_balance,
            'exit_reason': exit_reason,
            'bars_held': bars_held
        }
        day_trades.append(trade_rec)
        all_executed_trades.append(trade_rec)
        day_equity_curve.append(current_balance)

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
        cat_sl = pos['catastrophic_sl']
        tp_target = pos.get('tp_price')

        exit_price = None
        exit_reason = None
        exit_slip_rate = normal_slippage

        # 1. Catastrophic Stop
        if side == 'LONG':
            if l_price <= cat_sl:
                exit_slip_rate = sl_slippage
                exit_price = min(o_price, cat_sl) * (1.0 - sl_slippage)
                exit_reason = 'Catastrophic Stop (-3.0%)'
        else:
            if h_price >= cat_sl:
                exit_slip_rate = sl_slippage
                exit_price = max(o_price, cat_sl) * (1.0 + sl_slippage)
                exit_reason = 'Catastrophic Stop (-3.0%)'

        # 2. Fixed Take Profit Target
        if exit_price is None and tp_target is not None:
            if side == 'LONG' and h_price >= tp_target:
                exit_price = tp_target * (1.0 - normal_slippage)
                exit_reason = f'Take Profit Hit (+{tp_pct*100:.1f}%)'
            elif side == 'SHORT' and l_price <= tp_target:
                exit_price = tp_target * (1.0 + normal_slippage)
                exit_reason = f'Take Profit Hit (+{tp_pct*100:.1f}%)'

        # 3. Dynamic Intrabar Trailing Stop at Slow ST
        if exit_price is None:
            if side == 'LONG':
                if l_price <= ltf_slow_val:
                    exit_price = min(o_price, ltf_slow_val) * (1.0 - normal_slippage)
                    exit_reason = 'LTF ST_Slow Trailing Stop'
                elif htf_st != 1:
                    exit_price = c_price * (1.0 - normal_slippage)
                    exit_reason = 'HTF Macro Invalidation'
                elif c_price < ltf_slow_val:
                    exit_price = c_price * (1.0 - normal_slippage)
                    exit_reason = 'LTF Slow Supertrend Trailing Exit'
            else:
                if h_price >= ltf_slow_val:
                    exit_price = max(o_price, ltf_slow_val) * (1.0 + normal_slippage)
                    exit_reason = 'LTF ST_Slow Trailing Stop'
                elif htf_st != -1:
                    exit_price = c_price * (1.0 + normal_slippage)
                    exit_reason = 'HTF Macro Invalidation'
                elif c_price > ltf_slow_val:
                    exit_price = c_price * (1.0 + normal_slippage)
                    exit_reason = 'LTF Slow Supertrend Trailing Exit'

        if exit_price is not None:
            process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate)
            del active_positions[sym]

    current_candidates = []
    last_poll_ts = None

    for ts in all_timestamps:
        if ts < start_ms or ts > end_ms:
            continue

        ts_ist_dt = datetime.fromtimestamp((ts + ist_offset_ms) / 1000, tz=timezone.utc)
        date_str = ts_ist_dt.strftime('%Y-%m-%d')
        min_of_day_ist = ts_ist_dt.hour * 60 + ts_ist_dt.minute
        in_session = (session_start_min <= min_of_day_ist <= session_end_min)

        # Day transition
        if current_day_str is None:
            current_day_str = date_str
            day_start_balance = current_balance
            day_equity_curve = [day_start_balance]
            day_trades = []
        elif date_str != current_day_str:
            # Finalize day
            wins = [t for t in day_trades if t['net_pnl'] > 0]
            day_pnl = current_balance - day_start_balance
            day_roi = (day_pnl / day_start_balance) * 100.0 if day_start_balance > 0 else 0.0
            day_wr = (len(wins) / len(day_trades) * 100.0) if len(day_trades) > 0 else 0.0

            curve = day_equity_curve if day_equity_curve else [day_start_balance]
            peak = curve[0]
            max_dd = 0.0
            for eq in curve:
                if eq > peak:
                    peak = eq
                dd = (peak - eq) / peak * 100.0 if peak > 0 else 0.0
                if dd > max_dd:
                    max_dd = dd

            daily_logs.append({
                'date': current_day_str,
                'trades': len(day_trades),
                'wins': len(wins),
                'win_rate': day_wr,
                'start_balance': day_start_balance,
                'end_balance': current_balance,
                'day_pnl': day_pnl,
                'day_roi_pct': day_roi,
                'day_max_dd_pct': max_dd
            })

            current_day_str = date_str
            day_start_balance = current_balance
            day_equity_curve = [day_start_balance]
            day_trades = []
            active_positions.clear()
            pending_orders.clear()

        # EOD Flat close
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

        # Exits
        for active_sym in list(active_positions.keys()):
            sym_dict = symbol_records.get(active_sym)
            if sym_dict is not None and ts in sym_dict:
                row = sym_dict[ts]
                check_and_exit_position(active_sym, row, ts)

        # Candidate discovery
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
                tp_price = fill_price * (1.0 + tp_pct) if side == 'LONG' else fill_price * (1.0 - tp_pct)

                active_positions[sym] = {
                    'symbol': sym,
                    'direction': side,
                    'entry_price': fill_price,
                    'entry_time': ts,
                    'margin_locked': order['margin_locked'],
                    'order_notional': order_notional,
                    'qty': qty,
                    'catastrophic_sl': cat_sl,
                    'tp_price': tp_price,
                    'bars_held': 0
                }
                del pending_orders[sym]

        # Scan new entries
        if in_session:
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

    # Record final day
    if day_trades or current_day_str:
        wins = [t for t in day_trades if t['net_pnl'] > 0]
        day_pnl = current_balance - day_start_balance
        day_roi = (day_pnl / day_start_balance) * 100.0 if day_start_balance > 0 else 0.0
        day_wr = (len(wins) / len(day_trades) * 100.0) if len(day_trades) > 0 else 0.0

        curve = day_equity_curve if day_equity_curve else [day_start_balance]
        peak = curve[0]
        max_dd = 0.0
        for eq in curve:
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak * 100.0 if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd

        daily_logs.append({
            'date': current_day_str,
            'trades': len(day_trades),
            'wins': len(wins),
            'win_rate': day_wr,
            'start_balance': day_start_balance,
            'end_balance': current_balance,
            'day_pnl': day_pnl,
            'day_roi_pct': day_roi,
            'day_max_dd_pct': max_dd
        })

    return daily_logs, all_executed_trades


def analyze_continuous_windows(df_days, duration_days):
    """
    Computes all rolling continuous windows of length `duration_days`.
    Returns aggregate stats + list of all window results.
    """
    window_results = []
    n = len(df_days)
    if n < duration_days:
        return window_results, {}

    for i in range(n - duration_days + 1):
        sub = df_days.iloc[i : i + duration_days]
        start_date = sub.iloc[0]['date']
        end_date = sub.iloc[-1]['date']
        
        # Calculate compounded growth over the window
        # (1 + r1) * (1 + r2) * ... - 1
        growth_factor = 1.0
        equity_series = [100.0]
        curr_eq = 100.0
        for _, r in sub.iterrows():
            daily_r = r['day_roi_pct'] / 100.0
            curr_eq *= (1.0 + daily_r)
            equity_series.append(curr_eq)

        compounded_roi_pct = ((curr_eq - 100.0) / 100.0) * 100.0
        
        # Max drawdown across this window
        peak = equity_series[0]
        max_dd = 0.0
        for eq in equity_series:
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak * 100.0 if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd

        total_trades = sub['trades'].sum()
        total_wins = sub['wins'].sum()
        avg_trade_wr = (total_wins / total_trades * 100.0) if total_trades > 0 else 0.0

        window_results.append({
            'start_date': start_date,
            'end_date': end_date,
            'duration_days': duration_days,
            'compounded_roi_pct': compounded_roi_pct,
            'end_balance_from_100': curr_eq,
            'window_max_dd_pct': max_dd,
            'total_trades': total_trades,
            'trade_win_rate': avg_trade_wr
        })

    df_w = pd.DataFrame(window_results)
    profitable_windows = len(df_w[df_w['compounded_roi_pct'] > 0])
    win_pct = (profitable_windows / len(df_w) * 100.0) if len(df_w) > 0 else 0.0

    summary = {
        'duration_days': duration_days,
        'total_windows': len(df_w),
        'profitable_windows': f"{profitable_windows}/{len(df_w)} ({win_pct:.1f}%)",
        'mean_roi_pct': df_w['compounded_roi_pct'].mean(),
        'median_roi_pct': df_w['compounded_roi_pct'].median(),
        'best_window_roi_pct': df_w['compounded_roi_pct'].max(),
        'worst_window_roi_pct': df_w['compounded_roi_pct'].min(),
        'avg_max_dd_pct': df_w['window_max_dd_pct'].mean(),
        'worst_max_dd_pct': df_w['window_max_dd_pct'].max(),
        'projected_100_mean': df_w['end_balance_from_100'].mean(),
        'projected_100_median': df_w['end_balance_from_100'].median(),
        'projected_100_best': df_w['end_balance_from_100'].max(),
        'projected_100_worst': df_w['end_balance_from_100'].min(),
    }
    return window_results, summary


def main():
    start_date = '2026-06-01'
    duration_days = 90
    dt_start = datetime.strptime(start_date, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    dt_end = dt_start + timedelta(days=duration_days)
    start_ms = int(dt_start.timestamp() * 1000)
    end_ms = int(dt_end.timestamp() * 1000)

    print(f"Loading 90-day 3-month dataset from cache...")
    import pickle
    with open('./data_cache/pit_universe_1m_2026-06-01_90d_30syms.pkl', 'rb') as f:
        pkg = pickle.load(f)
    raw_data = pkg['data']

    dfs_by_symbol = {}
    for sym, raw_df in raw_data.items():
        if len(raw_df) >= 1440:
            df_proc = compute_all_indicators_mtf(raw_df.copy(), ltf_mins=1, htf_mins=5)
            if df_proc is not None:
                dfs_by_symbol[sym] = df_proc

    symbol_records = {
        sym: {int(r['timestamp']): r for r in df.to_dict('records')}
        for sym, df in dfs_by_symbol.items()
    }
    print(f"Ready: 30 symbols loaded over 90 days.\n")

    print("Simulating 90-Day Full Compounding Run for 1.0% Take Profit...")
    daily_1pct, trades_1pct = run_full_90d_simulation(symbol_records, start_ms, end_ms, tp_pct=0.010)

    print("Simulating 90-Day Full Compounding Run for 3.0% Take Profit...")
    daily_3pct, trades_3pct = run_full_90d_simulation(symbol_records, start_ms, end_ms, tp_pct=0.030)

    df_d1 = pd.DataFrame(daily_1pct)
    df_d3 = pd.DataFrame(daily_3pct)
    
    # Filter active days
    df_d1_act = df_d1[df_d1['trades'] > 0].copy().reset_index(drop=True)
    df_d3_act = df_d3[df_d3['trades'] > 0].copy().reset_index(drop=True)

    out_dir = '/media/loki/New Volume6/repos/supertrend/backtest_results'
    df_d1_act.to_csv(f'{out_dir}/three_month_daily_1pct_tp.csv', index=False)
    df_d3_act.to_csv(f'{out_dir}/three_month_daily_3pct_tp.csv', index=False)

    print("\n" + "="*80)
    print(" 1. OVERALL 3-MONTH (90-DAY) MACRO SUMMARY")
    print("="*80)
    
    for label, df_sub in [("1.0% Fixed TP (+10% @ 10x)", df_d1_act), ("3.0% Fixed TP (+30% @ 10x)", df_d3_act)]:
        total_days = len(df_sub)
        green_days = len(df_sub[df_sub['day_roi_pct'] > 0])
        win_day_pct = (green_days / total_days) * 100.0
        avg_daily_roi = df_sub['day_roi_pct'].mean()
        median_daily_roi = df_sub['day_roi_pct'].median()
        avg_daily_dd = df_sub['day_max_dd_pct'].mean()
        worst_daily_dd = df_sub['day_max_dd_pct'].max()
        efficiency = avg_daily_roi / avg_daily_dd if avg_daily_dd > 0 else 0
        
        print(f"\nStrategy: {label}")
        print(f"  • Total Active Trading Days: {total_days}")
        print(f"  • Winning Days (Green): {green_days}/{total_days} ({win_day_pct:.1f}%)")
        print(f"  • Avg Daily ROI %: +{avg_daily_roi:.2f}% | Median Daily ROI %: +{median_daily_roi:.2f}%")
        print(f"  • Avg Daily Max DD %: {avg_daily_dd:.2f}% | Worst Single Day DD: {worst_daily_dd:.2f}%")
        print(f"  • Daily Growth-to-Risk Efficiency: {efficiency:.2f}")

    print("\n" + "="*80)
    print(" 2. RANDOM SINGLE DAYS SAMPLE COMPARISON (Spread across 3 Months)")
    print("="*80)
    
    # Pick 7 fixed random days with fixed seed for exact reproducibility across June, July, August
    random.seed(42)
    sample_indices = sorted(random.sample(range(len(df_d1_act)), 7))
    single_day_rows = []
    
    for idx in sample_indices:
        r1 = df_d1_act.iloc[idx]
        r3 = df_d3_act.iloc[idx]
        d_str = r1['date']
        single_day_rows.append({
            'Date': d_str,
            '1% Trades': r1['trades'],
            '1% WinRate %': f"{r1['win_rate']:.1f}%",
            '1% Daily ROI %': f"{r1['day_roi_pct']:+.2f}%",
            '1% Day MaxDD %': f"{r1['day_max_dd_pct']:.2f}%",
            '3% Trades': r3['trades'],
            '3% WinRate %': f"{r3['win_rate']:.1f}%",
            '3% Daily ROI %': f"{r3['day_roi_pct']:+.2f}%",
            '3% Day MaxDD %': f"{r3['day_max_dd_pct']:.2f}%",
        })
    df_single = pd.DataFrame(single_day_rows)
    print(df_single.to_string(index=False))

    print("\n" + "="*80)
    print(" 3. CONTINUOUS DURATION ANALYSIS (2, 5, 7, 10, 15 Days)")
    print("="*80)

    durations = [2, 5, 7, 10, 15]
    all_summary_1 = []
    all_summary_3 = []
    all_windows_1 = {}
    all_windows_3 = {}

    for k in durations:
        w1, s1 = analyze_continuous_windows(df_d1_act, k)
        w3, s3 = analyze_continuous_windows(df_d3_act, k)
        all_windows_1[k] = w1
        all_windows_3[k] = w3
        all_summary_1.append(s1)
        all_summary_3.append(s3)

    df_sum1 = pd.DataFrame(all_summary_1)
    df_sum3 = pd.DataFrame(all_summary_3)

    print("\n--- [1.0% TAKE PROFIT] Continuous Durations Summary ---")
    print(df_sum1[['duration_days', 'profitable_windows', 'mean_roi_pct', 'median_roi_pct', 'worst_window_roi_pct', 'avg_max_dd_pct', 'worst_max_dd_pct', 'projected_100_mean', 'projected_100_median']].to_string(index=False))

    print("\n--- [3.0% TAKE PROFIT] Continuous Durations Summary ---")
    print(df_sum3[['duration_days', 'profitable_windows', 'mean_roi_pct', 'median_roi_pct', 'worst_window_roi_pct', 'avg_max_dd_pct', 'worst_max_dd_pct', 'projected_100_mean', 'projected_100_median']].to_string(index=False))

    print("\n" + "="*80)
    print(" 4. SPOTLIGHT: RANDOM CONTINUOUS WINDOW SAMPLES ($100 Account Growth)")
    print("="*80)

    for k in durations:
        # Pick 2 random sample windows for each duration
        random.seed(100 + k)
        max_idx = len(all_windows_1[k]) - 1
        sample_w_indices = sorted(random.sample(range(max_idx + 1), min(2, max_idx + 1)))
        
        print(f"\n>>> DURATION: {k} CONTINUOUS DAYS <<<")
        for w_idx in sample_w_indices:
            win1 = all_windows_1[k][w_idx]
            win3 = all_windows_3[k][w_idx]
            s_d = win1['start_date']
            e_d = win1['end_date']
            print(f"  Window [{s_d} to {e_d}]:")
            print(f"    • 1% TP: $100.00 ➔ ${win1['end_balance_from_100']:.2f} ({win1['compounded_roi_pct']:+.1f}% ROI) | Max DD: {win1['window_max_dd_pct']:.2f}% | Trades: {win1['total_trades']} (WR: {win1['trade_win_rate']:.1f}%)")
            print(f"    • 3% TP: $100.00 ➔ ${win3['end_balance_from_100']:.2f} ({win3['compounded_roi_pct']:+.1f}% ROI) | Max DD: {win3['window_max_dd_pct']:.2f}% | Trades: {win3['total_trades']} (WR: {win3['trade_win_rate']:.1f}%)")


if __name__ == '__main__':
    main()
