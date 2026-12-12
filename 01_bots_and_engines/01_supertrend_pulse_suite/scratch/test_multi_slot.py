#!/usr/bin/env python3
"""
Test Dynamic Multi-Slot Allocation on 28-day Option A dataset
==============================================================
Compares:
1. Baseline: 1 trade max, capped at $50 margin / $500 notional, remaining cash idle
2. Dynamic Multi-Slot (Max 3 slots): Up to 90% total balance, max $50 margin ($500 notional) per coin
3. Dynamic Multi-Slot (Max 5 slots): Up to 90% total balance, max $50 margin ($500 notional) per coin
4. Dynamic Multi-Slot (Max 8 slots): Up to 90% total balance, max $50 margin ($500 notional) per coin
"""

import os
import sys
import pickle
import time
import math
from datetime import datetime, timedelta, timezone
import pandas as pd
import numpy as np

# Add project root to sys.path
sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')

from market_data_engine import CACHE_DIR
import importlib
_1min_module = importlib.import_module("1min")
compute_all_indicators_mtf = _1min_module.compute_all_indicators_mtf
calculate_scalping_metrics = _1min_module.calculate_scalping_metrics

def run_simulation_with_model(symbol_records, start_ms, end_ms, max_slots=1, max_notional_per_trade=500.0,
                              initial_equity=10.0, margin_pct=0.90, leverage=10.0, ltf_mins=1,
                              top_n=20, min_turnover=3_000_000.0, poll_interval_mins=15,
                              min_sl_dist_pct=0.70, cooldown_bars=15, tp_pct=0.006,
                              maker_fee_rate=0.0002, taker_fee_rate=0.00055,
                              normal_slippage=0.0002, sl_slippage=0.0005,
                              session_start_ist='13:00', session_end_ist='21:00', session_close_eod=True):

    start_h, start_m = map(int, session_start_ist.split(':'))
    end_h, end_m = map(int, session_end_ist.split(':'))
    session_start_mins = start_h * 60 + start_m
    session_end_mins = end_h * 60 + end_m

    all_timestamps = sorted(list(set.union(*[set(recs.keys()) for recs in symbol_records.values()])))

    current_balance = initial_equity
    active_positions = {}
    pending_orders = {}
    executed_trades = []
    trade_id = 1
    last_exit_ts = {}
    bar_ms = ltf_mins * 60 * 1000
    min_notional = 5.0
    min_margin = min_notional / leverage
    max_margin_per_trade = max_notional_per_trade / leverage

    current_candidates = []
    last_poll_ts = None
    discovery_timestamps = {}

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

        raw_pnl = (exit_price - entry_price) * qty if side == 'LONG' else (entry_price - exit_price) * qty
        slip_cost = exit_notional * exit_slip_rate
        total_friction = entry_fee + exit_fee + slip_cost
        net_pnl = raw_pnl - total_friction

        current_balance += net_pnl
        ret_pct = (net_pnl / margin_locked) * 100.0 if margin_locked > 0 else 0.0

        executed_trades.append({
            'id': pos['id'],
            'symbol': pos['symbol'],
            'direction': side,
            'entry_time': pos['entry_time'],
            'exit_time': ts,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'margin_locked': margin_locked,
            'order_notional': order_notional,
            'qty': qty,
            'net_pnl': net_pnl,
            'return_pct': ret_pct,
            'ending_balance': current_balance,
            'exchange_fees': entry_fee + exit_fee,
            'slippage_cost': slip_cost,
            'funding_drag': 0.0,
            'total_friction': total_friction,
            'exit_reason': exit_reason,
            'bars_held': bars_held
        })
        last_exit_ts[pos['symbol']] = ts

    for ts in all_timestamps:
        dt_utc = datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc)
        ist_total_mins = (dt_utc.hour * 60 + dt_utc.minute + 330) % (24 * 60)
        in_session = (session_start_mins <= ist_total_mins < session_end_mins)

        # 1. End-of-Day auto close
        if session_close_eod and not in_session and len(active_positions) > 0:
            for active_sym in list(active_positions.keys()):
                sym_dict = symbol_records.get(active_sym)
                if sym_dict is not None and ts in sym_dict:
                    row = sym_dict[ts]
                    c_price = float(row['close'])
                    active_positions[active_sym]['bars_held'] += 1
                    exit_price = c_price * (1.0 - normal_slippage) if active_positions[active_sym]['direction'] == 'LONG' else c_price * (1.0 + normal_slippage)
                    process_exit(active_positions[active_sym], row, ts, exit_price, 'Session End (9:00 PM IST Auto-Close)', normal_slippage)
                    del active_positions[active_sym]

        # 2. Update active positions
        for active_sym in list(active_positions.keys()):
            pos = active_positions[active_sym]
            sym_dict = symbol_records.get(active_sym)
            if sym_dict is None or ts not in sym_dict:
                continue

            row = sym_dict[ts]
            h_price = float(row['high'])
            l_price = float(row['low'])
            c_price = float(row['close'])
            st_slow_val = float(row['ltf_st_slow'])
            pos['bars_held'] += 1

            # TP hit
            if pos['direction'] == 'LONG' and h_price >= pos['tp_price']:
                exit_price = pos['tp_price'] * (1.0 - normal_slippage)
                process_exit(pos, row, ts, exit_price, 'Take Profit Hit (+0.6%)', normal_slippage)
                del active_positions[active_sym]
                continue
            elif pos['direction'] == 'SHORT' and l_price <= pos['tp_price']:
                exit_price = pos['tp_price'] * (1.0 + normal_slippage)
                process_exit(pos, row, ts, exit_price, 'Take Profit Hit (+0.6%)', normal_slippage)
                del active_positions[active_sym]
                continue

            # SL hit (Slow ST)
            if pos['direction'] == 'LONG' and c_price < st_slow_val:
                exit_price = min(c_price, st_slow_val) * (1.0 - normal_slippage)
                process_exit(pos, row, ts, exit_price, 'LTF ST_Slow Trailing Stop', normal_slippage)
                del active_positions[active_sym]
                continue
            elif pos['direction'] == 'SHORT' and c_price > st_slow_val:
                exit_price = max(c_price, st_slow_val) * (1.0 + normal_slippage)
                process_exit(pos, row, ts, exit_price, 'LTF ST_Slow Trailing Stop', normal_slippage)
                del active_positions[active_sym]
                continue

        # 3. 15-min Candidate Polling
        minute_of_day = (ts // (60 * 1000)) % (24 * 60)
        is_poll_bar = (minute_of_day % poll_interval_mins == 0)
        if is_poll_bar or last_poll_ts is None:
            last_poll_ts = ts
            candidates = []
            for sym, recs in symbol_records.items():
                if ts not in recs: continue
                r = recs[ts]
                to24 = float(r.get('to_24h', 0.0))
                chg24 = float(r.get('chg_24h', 0.0))
                if to24 >= min_turnover:
                    candidates.append((sym, chg24, to24))
            candidates.sort(key=lambda x: x[1], reverse=True)
            current_candidates = [x[0] for x in candidates[:top_n]]
            for c_sym in current_candidates:
                if c_sym not in discovery_timestamps:
                    discovery_timestamps[c_sym] = ts

        # 4. Check Pending Limits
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
            o_price = float(row['open'])
            h_price = float(row['high'])
            l_price = float(row['low'])
            c_price = float(row['close'])
            limit_p = order['limit_price']
            side = order['direction']

            htf_st = int(row['htf_state'])
            fast_dir = int(row['ltf_st_fast_dir'])
            slow_dir = int(row['ltf_st_slow_dir'])
            is_valid = (side == 'LONG' and htf_st == 1 and fast_dir == 1 and slow_dir == 1) or \
                       (side == 'SHORT' and htf_st == -1 and fast_dir == -1 and slow_dir == -1)

            if not is_valid or sym not in current_candidates:
                del pending_orders[sym]
                continue

            filled = False
            fill_price = None
            if side == 'LONG' and l_price <= limit_p:
                filled = True
                fill_price = min(o_price, limit_p)
            elif side == 'SHORT' and h_price >= limit_p:
                filled = True
                fill_price = max(o_price, limit_p)

            if filled and fill_price is not None and fill_price > 0:
                ord_notional = order['order_notional']
                m_locked = order['margin_locked']
                qty = ord_notional / fill_price
                st_slow_val = float(row['ltf_st_slow'])
                tp_price = fill_price * (1.0 + tp_pct) if side == 'LONG' else fill_price * (1.0 - tp_pct)

                active_positions[sym] = {
                    'id': trade_id,
                    'symbol': sym,
                    'direction': side,
                    'entry_price': fill_price,
                    'entry_time': ts,
                    'margin_locked': m_locked,
                    'order_notional': ord_notional,
                    'qty': qty,
                    'st_slow_val': st_slow_val,
                    'tp_price': tp_price,
                    'bars_held': 0
                }
                trade_id += 1
                del pending_orders[sym]

        # 5. Place/Resync Limits (Dynamic Multi-Slot)
        if (start_ms <= ts <= end_ms) and in_session:
            if current_balance < min_margin:
                break

            total_allocatable = current_balance * margin_pct
            active_m = sum(p['margin_locked'] for p in active_positions.values())

            # Determine dynamic slot limit based on capital
            dynamic_slots = max(1, math.ceil(total_allocatable / max_margin_per_trade))
            effective_max_slots = min(max_slots, dynamic_slots)

            total_committed = len(active_positions) + len(pending_orders)

            for target_sym in current_candidates:
                if total_committed >= effective_max_slots and target_sym not in pending_orders:
                    break
                if target_sym in active_positions:
                    continue
                if cooldown_bars > 0 and target_sym in last_exit_ts:
                    if (ts - last_exit_ts[target_sym]) // bar_ms < cooldown_bars:
                        continue

                sym_dict = symbol_records.get(target_sym)
                if sym_dict is None or ts not in sym_dict:
                    continue

                row = sym_dict[ts]
                long_ready = bool(row['long_ready'])
                short_ready = bool(row['short_ready'])
                st_fast_val = float(row['ltf_st_fast'])
                st_slow_val = float(row['ltf_st_slow'])

                desired_side = 'LONG' if long_ready else ('SHORT' if short_ready else None)
                if desired_side is None:
                    if target_sym in pending_orders:
                        del pending_orders[target_sym]
                    continue

                dist_pct = (abs(st_fast_val - st_slow_val) / st_fast_val) * 100.0
                if dist_pct < min_sl_dist_pct:
                    if target_sym in pending_orders:
                        del pending_orders[target_sym]
                    continue

                # Multi-Slot Sizing:
                other_pending_m = sum(o['margin_locked'] for s, o in pending_orders.items() if s != target_sym)
                remaining_m = max(0.0, total_allocatable - active_m - other_pending_m)

                slot_margin = min(max_margin_per_trade, remaining_m)
                order_notional = slot_margin * leverage
                margin_locked = slot_margin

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
                        'order_notional': order_notional,
                        'placed_time': ts
                    }
                    total_committed += 1

    return executed_trades, current_balance


def main():
    pkl_path = 'data_cache/pit_universe_1m_2026-09-01_28d_option_a_top20.pkl'
    print(f"📦 Loading 28-day Option A dataset from {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        bundle = pickle.load(f)

    universe_raw = bundle['data']
    start_date_str = bundle['start_date']
    duration_days = bundle['duration_days']

    dt_start = datetime.strptime(start_date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    dt_end = dt_start + timedelta(days=duration_days)
    start_ms = int(dt_start.timestamp() * 1000)
    end_ms = int(dt_end.timestamp() * 1000)

    print("⚙️ Pre-computing MTF matrices...")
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
    print(f"✅ Ready: {len(dfs_by_symbol)} symbols.\n")

    models = [
        ("Model 1: Current Baseline (Max 1 Slot Sniper, $500 cap)", 1),
        ("Model 2: Dynamic Multi-Slot (Max 2 Slots, $500 cap/trade)", 2),
        ("Model 3: Dynamic Multi-Slot (Max 3 Slots, $500 cap/trade)", 3),
        ("Model 4: Dynamic Multi-Slot (Max 5 Slots, $500 cap/trade)", 5),
    ]

    results = []
    for name, slots in models:
        print(f"🚀 Running {name}...")
        t0 = time.time()
        trades, ending_bal = run_simulation_with_model(
            symbol_records=symbol_records,
            start_ms=start_ms,
            end_ms=end_ms,
            max_slots=slots,
            max_notional_per_trade=500.0,
            initial_equity=10.0,
            margin_pct=0.90,
            leverage=10.0
        )
        elapsed = time.time() - t0
        m = calculate_scalping_metrics(trades, 10.0, ending_bal)
        results.append({
            'Model': name,
            'Max Slots': slots,
            'Ending Balance': ending_bal,
            'Net Profit ($)': m['net_profit'],
            'ROI (%)': m['roi_pct'],
            'Total Trades': m['total_trades'],
            'Wins': m['wins'],
            'Losses': m['losses'],
            'Win Rate (%)': m['win_rate'],
            'Profit Factor': m['profit_factor'],
            'Max Drawdown (%)': m['max_dd_pct'],
            'Time (s)': elapsed
        })
        print(f"   Done in {elapsed:.2f}s | Balance: ${ending_bal:.2f} | Trades: {m['total_trades']} | Win Rate: {m['win_rate']:.1f}% | Max DD: {m['max_dd_pct']:.1f}%\n")

    res_df = pd.DataFrame(results)
    print("\n" + "=" * 110)
    print(" 📊 COMPARISON SUMMARY: DYNAMIC MULTI-SLOT SIZING (Sep 01 to Sep 29, 28 Days) 📊 ".center(110))
    print("=" * 110)
    print(res_df[['Model', 'Ending Balance', 'ROI (%)', 'Total Trades', 'Win Rate (%)', 'Profit Factor', 'Max Drawdown (%)']].to_string(index=False))
    print("=" * 110)

if __name__ == '__main__':
    main()
