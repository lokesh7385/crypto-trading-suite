#!/usr/bin/env python3
"""
Research Script: Discover Strategies Targeting >= 50% Daily ROI with TP 0.60% & <= 10x Leverage
==============================================================================================
Evaluates daily ROI distribution day-by-day across:
1. 23-Day Live September 2026 dataset
2. 90-Day June-August 2026 multi-regime dataset

Parameters Explored:
- Margin per slot: 10%, 25%, 45%, 50%, 80%, 90%
- Slots: 1, 2, 3, 5
- Cooldown: 15m, 5m, 0m (win cd 0, loss cd 15)
- Direction: LONG only vs BOTH (Long + Short)
- Session: 10:00-20:00 IST vs 24-Hour Intraday
- Daily compounding: Day-to-day compounding AND per-day standalone ROI
"""

import os
import sys
import gc
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timezone

sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')

import importlib
one_min = importlib.import_module('1min')
from strategy_hybrid_supertrend_ema_kama import build_hybrid_indicators, apply_mode_filter


def simulate_daily_roi(recs, start_ms, end_ms,
                       margin_pct=0.10, max_slots=5,
                       cooldown_bars=15, loss_cooldown_bars=30,
                       direction='long',
                       session_filter=True,
                       session_start_ist='10:00', session_end_ist='20:00',
                       tp_pct=0.006, leverage=10.0,
                       initial_daily_equity=10.0,
                       daily_compounding=True):

    start_h, start_m = map(int, session_start_ist.split(':'))
    end_h, end_m = map(int, session_end_ist.split(':'))
    session_start_mins = start_h * 60 + start_m
    session_end_mins = end_h * 60 + end_m

    all_timestamps = sorted(list(set.union(*[set(r.keys()) for r in recs.values()])))
    ist_offset_ms = (5 * 3600 + 30 * 60) * 1000

    maker_fee_rate = 0.0002
    taker_fee_rate = 0.00055
    normal_slippage = 0.0002
    sl_slippage = 0.0005
    funding_rate_8h = 0.0001
    bars_per_8h = 480
    bar_ms = 60 * 1000
    min_notional = 5.0
    min_margin = min_notional / leverage
    max_notional = 500.0

    current_balance = initial_daily_equity
    active_positions = {}
    pending_orders = {}
    last_exit_ts = {}
    last_exit_is_loss = {}

    current_day_str = None
    day_start_balance = current_balance
    day_trades = []
    day_equity_curve = []
    daily_records = []
    all_trades = []

    def process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate):
        nonlocal current_balance
        entry_price = pos['entry_price']
        qty = pos['qty']
        order_notional = pos['order_notional']
        margin_locked = pos['margin_locked']
        bars_held = pos['bars_held']
        side = pos['direction']

        entry_fee = order_notional * maker_fee_rate
        exit_notional = exit_price * qty
        exit_fee = exit_notional * taker_fee_rate
        slip_cost = exit_notional * exit_slip_rate
        funding_events = int(bars_held / bars_per_8h)
        funding_drag = order_notional * (funding_events * funding_rate_8h)
        total_friction = entry_fee + exit_fee + slip_cost + funding_drag

        gross_pnl = (exit_price - entry_price) * qty if side == 'LONG' else (entry_price - exit_price) * qty
        net_pnl = gross_pnl - total_friction

        current_balance += net_pnl
        trade_dict = {
            'symbol': pos['symbol'],
            'direction': side,
            'net_pnl': net_pnl,
            'exit_reason': exit_reason,
            'ending_balance': current_balance
        }
        day_trades.append(trade_dict)
        all_trades.append(trade_dict)
        day_equity_curve.append(current_balance)

        last_exit_ts[pos['symbol']] = ts
        last_exit_is_loss[pos['symbol']] = (net_pnl < 0)

    def check_and_exit(sym, row, ts):
        pos = active_positions[sym]
        pos['bars_held'] += 1
        h_price = float(row['high'])
        l_price = float(row['low'])
        c_price = float(row['close'])
        o_price = float(row['open'])
        st_slow_val = float(row['ltf_st_slow'])
        htf_st = int(row['htf_state'])
        side = pos['direction']

        pos['peak_price'] = max(pos.get('peak_price', pos['entry_price']), h_price) if side == 'LONG' else min(pos.get('peak_price', pos['entry_price']), l_price)

        # TP hit
        tp_target = pos['tp_price']
        if (side == 'LONG' and h_price >= tp_target) or (side == 'SHORT' and l_price <= tp_target):
            ex_p = tp_target * (1.0 - normal_slippage) if side == 'LONG' else tp_target * (1.0 + normal_slippage)
            process_exit(pos, row, ts, ex_p, f'Take Profit (+{tp_pct*100:.1f}%)', normal_slippage)
            del active_positions[sym]
            return

        # Trailing SL (Slow ST)
        if side == 'LONG':
            if l_price <= st_slow_val:
                ex_p = min(o_price, st_slow_val) * (1.0 - normal_slippage)
                process_exit(pos, row, ts, ex_p, 'LTF ST_Slow Trailing Stop', normal_slippage)
                del active_positions[sym]
                return
            elif htf_st != 1:
                ex_p = c_price * (1.0 - normal_slippage)
                process_exit(pos, row, ts, ex_p, 'HTF Invalidation', normal_slippage)
                del active_positions[sym]
                return
        else:
            if h_price >= st_slow_val:
                ex_p = max(o_price, st_slow_val) * (1.0 + normal_slippage)
                process_exit(pos, row, ts, ex_p, 'LTF ST_Slow Trailing Stop', normal_slippage)
                del active_positions[sym]
                return
            elif htf_st != -1:
                ex_p = c_price * (1.0 + normal_slippage)
                process_exit(pos, row, ts, ex_p, 'HTF Invalidation', normal_slippage)
                del active_positions[sym]
                return

    current_candidates = []
    last_poll_ts = None
    poll_interval_mins = 15

    for ts in all_timestamps:
        if ts < start_ms or ts > end_ms:
            continue

        ts_ist_dt = datetime.fromtimestamp((ts + ist_offset_ms) / 1000, tz=timezone.utc)
        date_str = ts_ist_dt.strftime('%Y-%m-%d')
        min_of_day_ist = ts_ist_dt.hour * 60 + ts_ist_dt.minute
        in_session = (session_start_mins <= min_of_day_ist < session_end_mins) if session_filter else True

        # Day transition
        if current_day_str is None:
            current_day_str = date_str
            day_start_balance = current_balance
            day_equity_curve = [day_start_balance]
            day_trades = []
        elif date_str != current_day_str:
            # Wrap up day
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

            daily_records.append({
                'date': current_day_str,
                'trades': len(day_trades),
                'wins': len(wins),
                'win_rate': day_wr,
                'day_roi_pct': day_roi,
                'day_max_dd_pct': max_dd,
                'day_end_balance': current_balance
            })

            # Next day
            current_day_str = date_str
            if not daily_compounding:
                current_balance = initial_daily_equity
            day_start_balance = current_balance
            day_equity_curve = [day_start_balance]
            day_trades = []
            active_positions.clear()
            pending_orders.clear()

        # EOD Close if session filter active
        if session_filter and not in_session and len(active_positions) > 0:
            for s in list(active_positions.keys()):
                if s in recs and ts in recs[s]:
                    c_p = float(recs[s][ts]['close'])
                    ex_p = c_p * (1.0 - normal_slippage) if active_positions[s]['direction'] == 'LONG' else c_p * (1.0 + normal_slippage)
                    process_exit(active_positions[s], recs[s][ts], ts, ex_p, 'EOD Session Close', normal_slippage)
                    del active_positions[s]
            pending_orders.clear()

        if session_filter and not in_session:
            continue

        # Check exits
        for s in list(active_positions.keys()):
            if s in recs and ts in recs[s]:
                check_and_exit(s, recs[s][ts], ts)

        # Candidate discovery
        minute_of_day = (ts // (60 * 1000)) % (24 * 60)
        is_poll_bar = (minute_of_day % poll_interval_mins == 0)
        if is_poll_bar or last_poll_ts is None:
            last_poll_ts = ts
            candidates = []
            for s, r_dict in recs.items():
                if ts not in r_dict:
                    continue
                r = r_dict[ts]
                to24 = float(r.get('to_24h', 0.0))
                chg24 = float(r.get('chg_24h', 0.0))
                if to24 >= 3_000_000.0:
                    candidates.append((s, chg24))
            candidates.sort(key=lambda x: x[1], reverse=True)
            current_candidates = [x[0] for x in candidates[:10]]

        # Fill pending orders
        for s in list(pending_orders.keys()):
            if s not in recs or ts not in recs[s]:
                continue
            r = recs[s][ts]
            order = pending_orders[s]
            side = order['direction']
            limit_price = order['limit_price']
            h_p = float(r['high'])
            l_p = float(r['low'])

            filled = False
            if side == 'LONG' and l_p <= limit_price:
                filled = True
                fill_price = limit_price
            elif side == 'SHORT' and h_p >= limit_price:
                filled = True
                fill_price = limit_price

            if filled:
                margin_locked = order['margin_locked']
                order_notional = order['order_notional']
                qty = order_notional / fill_price if fill_price > 0 else 0.0
                tp_target = fill_price * (1.0 + tp_pct) if side == 'LONG' else fill_price * (1.0 - tp_pct)
                active_positions[s] = {
                    'symbol': s,
                    'direction': side,
                    'entry_price': fill_price,
                    'margin_locked': margin_locked,
                    'order_notional': order_notional,
                    'qty': qty,
                    'tp_price': tp_target,
                    'peak_price': fill_price,
                    'bars_held': 0
                }
                del pending_orders[s]

        # Place new orders
        total_committed = len(active_positions) + len(pending_orders)
        for target_sym in current_candidates:
            if total_committed >= max_slots:
                break
            if target_sym in active_positions:
                continue

            # Cooldown
            if target_sym in last_exit_ts:
                is_loss = last_exit_is_loss.get(target_sym, False)
                eff_cd = loss_cooldown_bars if is_loss else cooldown_bars
                if eff_cd > 0:
                    bars_since = (ts - last_exit_ts[target_sym]) // bar_ms
                    if bars_since < eff_cd:
                        continue

            if target_sym not in recs or ts not in recs[target_sym]:
                continue
            r = recs[target_sym][ts]
            long_ready = bool(r.get('long_ready', False))
            short_ready = bool(r.get('short_ready', False))
            st_fast_val = float(r['ltf_st_fast'])
            st_slow_val = float(r['ltf_st_slow'])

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
            if dist_pct < 0.30:
                if target_sym in pending_orders:
                    del pending_orders[target_sym]
                continue

            base_cap = current_balance
            ideal_margin = base_cap * margin_pct
            margin_locked = min(max(min_margin, ideal_margin), current_balance * 0.95)
            order_notional = min(margin_locked * leverage, max_notional)
            margin_locked = order_notional / leverage
            if order_notional < min_notional:
                continue

            pending_orders[target_sym] = {
                'symbol': target_sym,
                'direction': desired_side,
                'limit_price': st_fast_val,
                'margin_locked': margin_locked,
                'order_notional': order_notional
            }
            total_committed += 1

    if not daily_records:
        return None

    df_d = pd.DataFrame(daily_records)
    avg_daily_roi = df_d['day_roi_pct'].mean()
    med_daily_roi = df_d['day_roi_pct'].median()
    max_daily_roi = df_d['day_roi_pct'].max()
    min_daily_roi = df_d['day_roi_pct'].min()
    pct_50_plus = (len(df_d[df_d['day_roi_pct'] >= 50.0]) / len(df_d)) * 100.0
    pct_30_plus = (len(df_d[df_d['day_roi_pct'] >= 30.0]) / len(df_d)) * 100.0
    pct_20_plus = (len(df_d[df_d['day_roi_pct'] >= 20.0]) / len(df_d)) * 100.0
    green_days_pct = (len(df_d[df_d['day_roi_pct'] > 0]) / len(df_d)) * 100.0
    avg_daily_dd = df_d['day_max_dd_pct'].mean()
    worst_daily_dd = df_d['day_max_dd_pct'].max()

    # Peak to trough overall DD
    bals = [initial_daily_equity] + [t['ending_balance'] for t in all_trades]
    overall_peak = bals[0]
    overall_max_dd = 0.0
    for b in bals:
        if b > overall_peak:
            overall_peak = b
        dd = (overall_peak - b) / overall_peak * 100.0 if overall_peak > 0 else 0.0
        if dd > overall_max_dd:
            overall_max_dd = dd

    total_roi = ((current_balance - initial_daily_equity) / initial_daily_equity) * 100.0
    wins_all = [t for t in all_trades if t['net_pnl'] > 0]
    wr_all = len(wins_all) / len(all_trades) * 100.0 if all_trades else 0.0

    return {
        'Total Trades': len(all_trades),
        'Win Rate (%)': round(wr_all, 1),
        'Avg Daily ROI (%)': round(avg_daily_roi, 1),
        'Median Daily ROI (%)': round(med_daily_roi, 1),
        'Best Day ROI (%)': round(max_daily_roi, 1),
        'Worst Day ROI (%)': round(min_daily_roi, 1),
        'Days >= 50% ROI (%)': round(pct_50_plus, 1),
        'Days >= 30% ROI (%)': round(pct_30_plus, 1),
        'Days >= 20% ROI (%)': round(pct_20_plus, 1),
        'Green Days (%)': round(green_days_pct, 1),
        'Avg Daily DD (%)': round(avg_daily_dd, 1),
        'Worst Daily DD (%)': round(worst_daily_dd, 1),
        'Overall Max DD (%)': round(overall_max_dd, 1),
        'Ending Equity ($)': round(current_balance, 2),
        'Total ROI (%)': round(total_roi, 1)
    }


def main():
    experiments = [
        # Sizing / Concurrency variations with TP 0.60% (as requested)
        ("1. Standard Baseline: 5 Slots @ 10% Margin (15m CD)", 0.10, 5, 15, 30, 'long', True),
        ("2. Multi-Slot Moderate: 3 Slots @ 25% Margin (15m CD)", 0.25, 3, 15, 30, 'long', True),
        ("3. Multi-Slot Aggressive: 2 Slots @ 45% Margin (15m CD)", 0.45, 2, 15, 30, 'long', True),
        ("4. Sniper Sizing: 1 Slot @ 80% Margin (15m CD)", 0.80, 1, 15, 30, 'long', True),
        ("5. Turbo Sniper: 1 Slot @ 80% Margin (5m CD)", 0.80, 1, 5, 15, 'long', True),
        ("6. Ultra Turbo: 1 Slot @ 90% Margin (0m Win CD, 15m Loss CD)", 0.90, 1, 0, 15, 'long', True),
        ("7. Dual Sniper: 2 Slots @ 45% Margin (5m CD)", 0.45, 2, 5, 15, 'long', True),
        ("8. Dual Sniper BOTH (Long+Short): 2 Slots @ 45% (5m CD)", 0.45, 2, 5, 15, 'both', True),
        ("9. 24-Hour Intraday Sniper: 1 Slot @ 80% Margin (5m CD, 24h)", 0.80, 1, 5, 15, 'long', False),
        ("10. 24-Hour Dual Sniper: 2 Slots @ 45% Margin (5m CD, 24h)", 0.45, 2, 5, 15, 'long', False),
        ("11. 24-Hour Dual Sniper BOTH: 2 Slots @ 45% Margin (5m CD, 24h)", 0.45, 2, 5, 15, 'both', False),
    ]

    print("\n" + "="*115)
    print(" 🚀 DAILY ROI STUDY: 23-DAY SEPTEMBER 2026 (Live Regime) - TP 0.60% @ 10x LEVERAGE 🚀 ".center(115))
    print("="*115)

    with open('data_cache/pit_universe_1m_2026-09-01_23d_30syms.pkl', 'rb') as f:
        pkg_23 = pickle.load(f)
    raw_23 = pkg_23['data']

    base_recs_23 = {}
    while raw_23:
        sym, df = raw_23.popitem()
        res = build_hybrid_indicators(df)
        if res is not None:
            base_recs_23[sym] = {int(r['timestamp']): r for r in res.to_dict('records')}
    del raw_23, pkg_23
    gc.collect()

    apply_mode_filter(base_recs_23, mode='triple_stack')

    s_23 = int(datetime(2026, 9, 1, tzinfo=timezone.utc).timestamp() * 1000)
    e_23 = s_23 + int(23 * 86400 * 1000)

    out_23 = []
    for label, m_pct, slots, cd, loss_cd, dirn, s_filt in experiments:
        print(f"Testing 23d: {label}...")
        res = simulate_daily_roi(
            recs=base_recs_23,
            start_ms=s_23,
            end_ms=e_23,
            margin_pct=m_pct,
            max_slots=slots,
            cooldown_bars=cd,
            loss_cooldown_bars=loss_cd,
            direction=dirn,
            session_filter=s_filt,
            tp_pct=0.006,
            leverage=10.0,
            daily_compounding=True
        )
        if res:
            res['Config'] = label
            out_23.append(res)

    df_23 = pd.DataFrame(out_23)
    cols = ['Config', 'Avg Daily ROI (%)', 'Best Day ROI (%)', 'Days >= 50% ROI (%)', 'Days >= 20% ROI (%)', 'Green Days (%)', 'Overall Max DD (%)', 'Total ROI (%)']
    print("\n" + df_23[cols].sort_values(by='Avg Daily ROI (%)', ascending=False).to_string(index=False))
    df_23.to_csv('backtest_results/daily_roi_study_23d.csv', index=False)

    del base_recs_23
    gc.collect()

    print("\n" + "="*115)
    print(" 🚀 DAILY ROI STUDY: 90-DAY JUNE-AUGUST 2026 (Multi-Regime) - TP 0.60% @ 10x LEVERAGE 🚀 ".center(115))
    print("="*115)

    with open('data_cache/pit_universe_1m_2026-06-01_90d_30syms.pkl', 'rb') as f:
        pkg_90 = pickle.load(f)
    raw_90 = pkg_90['data']

    base_recs_90 = {}
    while raw_90:
        sym, df = raw_90.popitem()
        res = build_hybrid_indicators(df)
        if res is not None:
            base_recs_90[sym] = {int(r['timestamp']): r for r in res.to_dict('records')}
    del raw_90, pkg_90
    gc.collect()

    apply_mode_filter(base_recs_90, mode='triple_stack')

    s_90 = int(datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp() * 1000)
    e_90 = s_90 + int(90 * 86400 * 1000)

    out_90 = []
    for label, m_pct, slots, cd, loss_cd, dirn, s_filt in experiments:
        print(f"Testing 90d: {label}...")
        res = simulate_daily_roi(
            recs=base_recs_90,
            start_ms=s_90,
            end_ms=e_90,
            margin_pct=m_pct,
            max_slots=slots,
            cooldown_bars=cd,
            loss_cooldown_bars=loss_cd,
            direction=dirn,
            session_filter=s_filt,
            tp_pct=0.006,
            leverage=10.0,
            daily_compounding=True
        )
        if res:
            res['Config'] = label
            out_90.append(res)

    df_90 = pd.DataFrame(out_90)
    print("\n" + df_90[cols].sort_values(by='Avg Daily ROI (%)', ascending=False).to_string(index=False))
    df_90.to_csv('backtest_results/daily_roi_study_90d.csv', index=False)

    print("\n✅ Successfully saved backtest_results/daily_roi_study_23d.csv and 90d.csv.")


if __name__ == '__main__':
    main()
