#!/usr/bin/env python3
"""
Comprehensive Analysis of Trailing Stop Loss at Slow Supertrend (ST_Slow):
Comparing:
  1. Baseline (Candle Close Trailing at ST_Slow + HTF Invalidation + Catastrophic SL)
  2. Intrabar Trailing Stop at ST_Slow (Triggers as soon as Low/High touches ST_Slow, with HTF Invalidation)
  3. Pure Trailing SL at ST_Slow - Candle Close (No HTF Invalidation, rides 1m ST_Slow until close violates it)
  4. Pure Trailing SL at ST_Slow - Intrabar Touch (No HTF Invalidation, dynamic exchange SL at ST_Slow)

Tested for BOTH Directions ('both') and LONG ONLY ('long').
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


def run_trailing_simulation(
    symbol_records,
    start_ms,
    end_ms,
    ltf_mins=1,
    top_n=10,
    min_turnover=3_000_000.0,
    poll_interval_mins=15,
    direction='both',
    trailing_mode='close_with_htf', # 'close_with_htf', 'intrabar_with_htf', 'pure_close', 'pure_intrabar'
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
    compound=True,
    session_filter=True,
    session_start_ist='10:00',
    session_end_ist='20:00',
    session_close_eod=True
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
    bars_per_8h = int(480 / ltf_mins)
    bar_ms = ltf_mins * 60 * 1000
    min_margin = min_notional / leverage

    current_balance = initial_equity
    active_positions = {}
    pending_orders = {}
    last_exit_ts = {}
    executed_trades = []
    circuit_breaker_tripped = False

    current_candidates = []
    last_poll_ts = None
    discovery_timestamps = {}

    def process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate):
        nonlocal current_balance
        entry_price = pos['entry_price']
        order_notional = pos['order_notional']
        qty = pos['qty']
        bars_held = pos['bars_held']
        side = pos['direction']

        entry_fee = order_notional * maker_fee_rate
        entry_slip = 0.0

        exit_notional = exit_price * qty
        exit_fee = exit_notional * taker_fee_rate
        total_fees = entry_fee + exit_fee

        exit_slip = exit_notional * exit_slip_rate
        total_slippage = entry_slip + exit_slip

        funding_events = int(bars_held / bars_per_8h)
        funding_drag = order_notional * (funding_events * funding_rate_8h)

        total_friction = total_fees + total_slippage + funding_drag

        if side == 'LONG':
            gross_pnl = (exit_price - entry_price) * qty
        else:
            gross_pnl = (entry_price - exit_price) * qty

        net_pnl = gross_pnl - total_friction
        return_pct = (net_pnl / order_notional) * 100.0 if order_notional > 0 else 0.0

        current_balance += net_pnl
        cum_roi_pct = ((current_balance - initial_equity) / initial_equity) * 100.0
        last_exit_ts[pos['symbol']] = ts

        executed_trades.append({
            'symbol': pos['symbol'],
            'direction': side,
            'entry_time': pos['entry_time'],
            'exit_time': ts,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'order_notional': order_notional,
            'qty': qty,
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
            'bars_held': bars_held
        })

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

        exit_price = None
        exit_reason = None
        exit_slip_rate = normal_slippage

        # Catastrophic stop check first
        if side == 'LONG':
            if l_price <= cat_sl:
                exit_slip_rate = sl_slippage
                exit_price = min(o_price, cat_sl) * (1.0 - sl_slippage)
                exit_reason = 'Catastrophic Stop (-3.0%)'
        else: # SHORT
            if h_price >= cat_sl:
                exit_slip_rate = sl_slippage
                exit_price = max(o_price, cat_sl) * (1.0 + sl_slippage)
                exit_reason = 'Catastrophic Stop (-3.0%)'

        if exit_price is None:
            if trailing_mode == 'close_with_htf':
                # Baseline: HTF invalidation + LTF ST_Slow on candle close
                if side == 'LONG':
                    if htf_st != 1:
                        exit_price = c_price * (1.0 - normal_slippage)
                        exit_reason = 'HTF Macro Invalidation'
                    elif c_price < ltf_slow_val:
                        exit_price = c_price * (1.0 - normal_slippage)
                        exit_reason = 'LTF ST_Slow Trailing (Close)'
                else:
                    if htf_st != -1:
                        exit_price = c_price * (1.0 + normal_slippage)
                        exit_reason = 'HTF Macro Invalidation'
                    elif c_price > ltf_slow_val:
                        exit_price = c_price * (1.0 + normal_slippage)
                        exit_reason = 'LTF ST_Slow Trailing (Close)'

            elif trailing_mode == 'intrabar_with_htf':
                # Intrabar Stop at ST_Slow + HTF invalidation on candle close
                if side == 'LONG':
                    # Intrabar wick touch of ST_Slow
                    if l_price <= ltf_slow_val:
                        exit_price = min(o_price, ltf_slow_val) * (1.0 - normal_slippage)
                        exit_reason = 'LTF ST_Slow Trailing (Intrabar Touch)'
                    elif htf_st != 1:
                        exit_price = c_price * (1.0 - normal_slippage)
                        exit_reason = 'HTF Macro Invalidation'
                else:
                    if h_price >= ltf_slow_val:
                        exit_price = max(o_price, ltf_slow_val) * (1.0 + normal_slippage)
                        exit_reason = 'LTF ST_Slow Trailing (Intrabar Touch)'
                    elif htf_st != -1:
                        exit_price = c_price * (1.0 + normal_slippage)
                        exit_reason = 'HTF Macro Invalidation'

            elif trailing_mode == 'pure_close':
                # Pure ST_Slow trailing exit on candle close (NO HTF invalidation)
                if side == 'LONG':
                    if c_price < ltf_slow_val:
                        exit_price = c_price * (1.0 - normal_slippage)
                        exit_reason = 'Pure ST_Slow Trailing (Close)'
                else:
                    if c_price > ltf_slow_val:
                        exit_price = c_price * (1.0 + normal_slippage)
                        exit_reason = 'Pure ST_Slow Trailing (Close)'

            elif trailing_mode == 'pure_intrabar':
                # Pure dynamic intrabar trailing SL at ST_Slow (NO HTF invalidation)
                if side == 'LONG':
                    if l_price <= ltf_slow_val:
                        exit_price = min(o_price, ltf_slow_val) * (1.0 - normal_slippage)
                        exit_reason = 'Pure ST_Slow Trailing (Intrabar Touch)'
                else:
                    if h_price >= ltf_slow_val:
                        exit_price = max(o_price, ltf_slow_val) * (1.0 + normal_slippage)
                        exit_reason = 'Pure ST_Slow Trailing (Intrabar Touch)'

        if exit_price is not None:
            process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate)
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
                if current_balance < circuit_breaker:
                    circuit_breaker_tripped = True
                    break

        if circuit_breaker_tripped:
            break

        # Discovery every 15m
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
                    'bars_held': 0
                }
                del pending_orders[sym]

        # Scan new entries / place orders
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

                base_capital = current_balance if compound else initial_equity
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

    return executed_trades, current_balance, circuit_breaker_tripped


def run_benchmark(start_date='2026-09-01', duration='19d'):
    dt_start = datetime.strptime(start_date, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    duration_days = int(duration.rstrip('d')) if duration.endswith('d') else int(duration)
    dt_end = dt_start + timedelta(days=duration_days)
    start_ms = int(dt_start.timestamp() * 1000)
    end_ms = int(dt_end.timestamp() * 1000)

    print(f"Loading data from {start_date} for {duration_days} days...")
    universe_raw = load_or_fetch_1m_universe(
        start_date_str=start_date,
        duration_days=duration_days,
        universe_size=30,
        proxy_url=None
    )

    dfs_by_symbol = {}
    for sym, raw_df in universe_raw.items():
        if len(raw_df) >= 1440:
            df_proc = compute_all_indicators_mtf(raw_df.copy(), ltf_mins=1, htf_mins=5)
            if df_proc is not None:
                dfs_by_symbol[sym] = df_proc

    symbol_records = {
        sym: {int(r['timestamp']): r for r in df.to_dict('records')}
        for sym, df in dfs_by_symbol.items()
    }

    test_matrix = [
        # BOTH DIRECTIONS
        {
            'direction': 'both',
            'mode': 'close_with_htf',
            'label': 'Baseline (Close < Slow ST + HTF Invalidation)'
        },
        {
            'direction': 'both',
            'mode': 'intrabar_with_htf',
            'label': 'Intrabar Touch at Slow ST (+ HTF Invalidation)'
        },
        {
            'direction': 'both',
            'mode': 'pure_close',
            'label': 'Pure Slow ST Trailing (Close violation only)'
        },
        {
            'direction': 'both',
            'mode': 'pure_intrabar',
            'label': 'Pure Slow ST Trailing (Intrabar wick touch)'
        },
        # LONG ONLY
        {
            'direction': 'long',
            'mode': 'close_with_htf',
            'label': 'Baseline (Close < Slow ST + HTF Invalidation)'
        },
        {
            'direction': 'long',
            'mode': 'intrabar_with_htf',
            'label': 'Intrabar Touch at Slow ST (+ HTF Invalidation)'
        },
        {
            'direction': 'long',
            'mode': 'pure_close',
            'label': 'Pure Slow ST Trailing (Close violation only)'
        },
        {
            'direction': 'long',
            'mode': 'pure_intrabar',
            'label': 'Pure Slow ST Trailing (Intrabar wick touch)'
        },
    ]

    results = []

    for item in test_matrix:
        d = item['direction']
        m_mode = item['mode']
        lbl = item['label']
        print(f"⏳ Running [{d.upper()}] - {lbl}...")
        trades, ending_balance, cb = run_trailing_simulation(
            symbol_records=symbol_records,
            start_ms=start_ms,
            end_ms=end_ms,
            direction=d,
            trailing_mode=m_mode
        )
        m = calculate_scalping_metrics(trades, 10.0, ending_balance)

        tdf = pd.DataFrame(trades) if trades else pd.DataFrame()
        exit_counts = tdf['exit_reason'].value_counts().to_dict() if not tdf.empty else {}

        res_row = {
            'Direction': d.upper(),
            'Trailing SL Mode': lbl,
            'Total Trades': m['total_trades'],
            'Win Rate %': f"{m['win_rate']:.1f}%",
            'Profit Factor': f"{m['profit_factor']:.2f}",
            'Net Profit ($)': f"${m['net_profit']:+.2f}",
            'ROI %': f"{m['roi_pct']:+.1f}%",
            'Ending Balance ($)': f"${ending_balance:.2f}",
            'Max DD %': f"{m['max_dd_pct']:.1f}%",
            'Avg Bars Held': f"{m['avg_bars_held']:.1f}",
            'Total Fees ($)': f"${m['total_fees']:.2f}",
            'Exits Breakdown': str(exit_counts)
        }
        if d == 'both':
            res_row['Long WR %'] = f"{m.get('long_win_rate', 0):.1f}%"
            res_row['Short WR %'] = f"{m.get('short_win_rate', 0):.1f}%"
        else:
            res_row['Long WR %'] = f"{m['win_rate']:.1f}%"
            res_row['Short WR %'] = "N/A"

        results.append(res_row)
        print(f"   Done: Trades={m['total_trades']}, WR={m['win_rate']:.1f}%, ROI={m['roi_pct']:+.1f}%, DD={m['max_dd_pct']:.1f}%")

    df_res = pd.DataFrame(results)
    print("\n" + "=" * 115)
    print(f" 📊 TRAILING STOP LOSS AT SLOW SUPERTREND COMPARISON ({start_date} | {duration_days} Days) 📊 ".center(115))
    print("=" * 115)
    print(df_res[['Direction', 'Trailing SL Mode', 'Total Trades', 'Win Rate %', 'Profit Factor', 'Net Profit ($)', 'ROI %', 'Max DD %', 'Ending Balance ($)']].to_string(index=False))
    print("=" * 115)

    out_csv = f"/media/loki/New Volume6/repos/supertrend/backtest_results/trailing_slow_st_comparison_{start_date}_{duration_days}d.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"💾 Saved full results to: {out_csv}")


if __name__ == '__main__':
    run_benchmark(start_date='2026-09-01', duration='19d')
