#!/usr/bin/env python3
"""
Comprehensive Comparison: Market Order vs Limit Order
Tests Both Directions ('both') and Long Only ('long')
Order Execution Modes:
  1. Limit Order (Pullback to ST_Fast, Maker fee 0.02%, 0% entry slippage)
  2. Market Order on Pullback (Triggered on ST_Fast touch, Taker fee 0.055%, 0.02% entry slippage)
  3. Immediate Market Order (Immediate entry on candle close signal, Taker fee 0.055%, 0.02% entry slippage)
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


def run_custom_simulation(
    symbol_records,
    start_ms,
    end_ms,
    ltf_mins=1,
    top_n=10,
    min_turnover=3_000_000.0,
    poll_interval_mins=15,
    direction='both',
    order_mode='limit', # 'limit', 'market_pullback', 'market_immediate'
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

    # Fee and slippage rates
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

        # Entry fee & slippage based on entry order type
        if pos['order_mode'] == 'limit':
            entry_fee = order_notional * maker_fee_rate
            entry_slip = 0.0
        else:
            entry_fee = order_notional * taker_fee_rate
            entry_slip = order_notional * normal_slippage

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
            'margin_locked': pos['margin_locked'],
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

        if side == 'LONG':
            if l_price <= cat_sl:
                exit_slip_rate = sl_slippage
                exit_price = min(o_price, cat_sl) * (1.0 - sl_slippage)
                exit_reason = 'Catastrophic Stop (-3.0%)'
            elif htf_st != 1:
                exit_price = c_price * (1.0 - normal_slippage)
                exit_reason = 'HTF Macro Invalidation (Chop/Reverse)'
            elif c_price < ltf_slow_val:
                exit_price = c_price * (1.0 - normal_slippage)
                exit_reason = 'LTF Slow Supertrend Trailing Exit'
        else: # SHORT
            if h_price >= cat_sl:
                exit_slip_rate = sl_slippage
                exit_price = max(o_price, cat_sl) * (1.0 + sl_slippage)
                exit_reason = 'Catastrophic Stop (-3.0%)'
            elif htf_st != -1:
                exit_price = c_price * (1.0 + normal_slippage)
                exit_reason = 'HTF Macro Invalidation (Chop/Reverse)'
            elif c_price > ltf_slow_val:
                exit_price = c_price * (1.0 + normal_slippage)
                exit_reason = 'LTF Slow Supertrend Trailing Exit'

        if exit_price is not None:
            process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate)
            del active_positions[sym]

    for ts in all_timestamps:
        if ts < start_ms:
            continue
        if ts > end_ms and len(active_positions) == 0:
            break

        # IST session check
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

        # Pending limit orders (only if mode is 'limit' or 'market_pullback')
        if order_mode in ['limit', 'market_pullback']:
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
                    if order_mode == 'limit':
                        fill_price = limit_price # Limit fill at exact price
                    else:
                        fill_price = limit_price * (1.0 + normal_slippage) # Market taker slippage
                    filled = True
                elif side == 'SHORT' and h_price >= limit_price:
                    if order_mode == 'limit':
                        fill_price = limit_price
                    else:
                        fill_price = limit_price * (1.0 - normal_slippage)
                    filled = True

                if filled:
                    order_notional = order['order_notional']
                    qty = order_notional / fill_price if fill_price > 0 else 0.0
                    cat_sl = fill_price * (1.0 - catastrophic_sl_pct) if side == 'LONG' else fill_price * (1.0 + catastrophic_sl_pct)

                    active_positions[sym] = {
                        'symbol': sym,
                        'direction': side,
                        'order_mode': order_mode,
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
                c_price = float(row['close'])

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

                if order_mode == 'market_immediate':
                    # Immediate market entry at close of candle with taker slippage
                    fill_price = c_price * (1.0 + normal_slippage) if desired_side == 'LONG' else c_price * (1.0 - normal_slippage)
                    qty = order_notional / fill_price if fill_price > 0 else 0.0
                    cat_sl = fill_price * (1.0 - catastrophic_sl_pct) if desired_side == 'LONG' else fill_price * (1.0 + catastrophic_sl_pct)

                    active_positions[target_sym] = {
                        'symbol': target_sym,
                        'direction': desired_side,
                        'order_mode': 'market_immediate',
                        'entry_price': fill_price,
                        'entry_time': ts,
                        'margin_locked': margin_locked,
                        'order_notional': order_notional,
                        'qty': qty,
                        'catastrophic_sl': cat_sl,
                        'bars_held': 0
                    }
                    total_committed += 1
                else:
                    # Resting limit or market-pullback trigger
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

    print(f"Pre-computing MTF matrices for {len(universe_raw)} symbols...")
    t0 = time.time()
    dfs_by_symbol = {}
    for sym, raw_df in universe_raw.items():
        if len(raw_df) >= 1440:
            df_proc = compute_all_indicators_mtf(raw_df.copy(), ltf_mins=1, htf_mins=5)
            if df_proc is not None:
                dfs_by_symbol[sym] = df_proc

    print(f"Pre-computed in {time.time() - t0:.2f}s ({len(dfs_by_symbol)} symbols ready).\n")

    symbol_records = {
        sym: {int(r['timestamp']): r for r in df.to_dict('records')}
        for sym, df in dfs_by_symbol.items()
    }

    # Define test matrix
    # Combinations of Direction x Order Type
    matrix = [
        # BOTH DIRECTIONS
        {
            'label': 'Limit Pullback (Maker 0.02%)',
            'direction': 'both',
            'order_mode': 'limit',
            'desc': 'Waits for ST_Fast touch. PostOnly maker fee (0.02%) + 0% entry slippage.'
        },
        {
            'label': 'Market on Pullback (Taker 0.055%)',
            'direction': 'both',
            'order_mode': 'market_pullback',
            'desc': 'Waits for ST_Fast touch, fills at market. Taker fee (0.055%) + 0.02% entry slip.'
        },
        {
            'label': 'Immediate Market (Momentum Taker)',
            'direction': 'both',
            'order_mode': 'market_immediate',
            'desc': 'Enters immediately at candle close. Taker fee (0.055%) + 0.02% entry slip.'
        },
        # LONG ONLY
        {
            'label': 'Limit Pullback (Maker 0.02%)',
            'direction': 'long',
            'order_mode': 'limit',
            'desc': 'Waits for ST_Fast touch. PostOnly maker fee (0.02%) + 0% entry slippage.'
        },
        {
            'label': 'Market on Pullback (Taker 0.055%)',
            'direction': 'long',
            'order_mode': 'market_pullback',
            'desc': 'Waits for ST_Fast touch, fills at market. Taker fee (0.055%) + 0.02% entry slip.'
        },
        {
            'label': 'Immediate Market (Momentum Taker)',
            'direction': 'long',
            'order_mode': 'market_immediate',
            'desc': 'Enters immediately at candle close. Taker fee (0.055%) + 0.02% entry slip.'
        },
    ]

    results = []

    for item in matrix:
        dir_name = item['direction'].upper()
        mode_name = item['label']
        print(f"⏳ Running [{dir_name}] - {mode_name}...")
        t_run = time.time()
        trades, ending_balance, cb = run_custom_simulation(
            symbol_records=symbol_records,
            start_ms=start_ms,
            end_ms=end_ms,
            ltf_mins=1,
            top_n=10,
            min_turnover=3_000_000.0,
            poll_interval_mins=15,
            direction=item['direction'],
            order_mode=item['order_mode'],
            catastrophic_sl_pct=0.03,
            min_sl_dist_pct=0.30,
            cooldown_bars=15,
            initial_equity=10.0,
            margin_pct=0.10,
            leverage=10.0,
            max_concurrent_trades=5,
            compound=True,
            session_filter=True,
            session_start_ist='10:00',
            session_end_ist='20:00',
            session_close_eod=True
        )
        elapsed = time.time() - t_run
        m = calculate_scalping_metrics(trades, 10.0, ending_balance)

        res_row = {
            'Direction': dir_name,
            'Execution Mode': mode_name,
            'Total Trades': m['total_trades'],
            'Win Rate %': f"{m['win_rate']:.1f}%",
            'Profit Factor': f"{m['profit_factor']:.2f}",
            'Net Profit ($)': f"${m['net_profit']:+.2f}",
            'ROI %': f"{m['roi_pct']:+.1f}%",
            'Ending Balance ($)': f"${ending_balance:.2f}",
            'Max DD %': f"{m['max_dd_pct']:.1f}%",
            'Fees Paid ($)': f"${m['total_fees']:.2f}",
            'Slippage ($)': f"${m['total_slip']:.2f}",
            'Total Friction ($)': f"${m['total_friction']:.2f}",
            'Wins/Losses': f"{m['wins']}W / {m['losses']}L",
            'Avg Bars Held': f"{m['avg_bars_held']:.1f}",
            'Time (s)': f"{elapsed:.1f}s"
        }
        if item['direction'] == 'both':
            res_row['Long WR %'] = f"{m.get('long_win_rate', 0):.1f}%"
            res_row['Short WR %'] = f"{m.get('short_win_rate', 0):.1f}%"
        else:
            res_row['Long WR %'] = f"{m['win_rate']:.1f}%"
            res_row['Short WR %'] = "N/A"

        results.append(res_row)
        print(f"   Done in {elapsed:.1f}s: Trades={m['total_trades']}, WR={m['win_rate']:.1f}%, ROI={m['roi_pct']:+.1f}%, DD={m['max_dd_pct']:.1f}%, Fees=${m['total_fees']:.2f}")

    df_res = pd.DataFrame(results)
    print("\n" + "=" * 110)
    print(f" 📊 FINAL COMPARISON: MARKET ORDER VS LIMIT ORDER ({start_date} | {duration_days} Days) 📊 ".center(110))
    print("=" * 110)
    print(df_res[['Direction', 'Execution Mode', 'Total Trades', 'Win Rate %', 'Profit Factor', 'Net Profit ($)', 'ROI %', 'Max DD %', 'Fees Paid ($)', 'Total Friction ($)', 'Ending Balance ($)']].to_string(index=False))
    print("=" * 110)

    # Export
    out_csv = f"/media/loki/New Volume6/repos/supertrend/backtest_results/market_vs_limit_comparison_{start_date}_{duration_days}d.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"💾 Saved full results to: {out_csv}")


if __name__ == '__main__':
    run_benchmark(start_date='2026-09-01', duration='19d')
