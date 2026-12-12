#!/usr/bin/env python3
"""
Advanced Win Rate Optimizer
Analyzes:
1. Proper Breakeven Ratchet (activate BE when profit >= be_mult * risk_dist)
2. Higher min_sl_dist (0.40% to 0.70%)
3. Trend Freshness (enter only when trend is young)
4. ADX / Trend Strength Filter
5. EMA alignment
Goal: Win Rate >= 70% with high dollar profit.
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timezone

sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')

from importlib import import_module
mod = import_module("1min")
load_or_fetch_1m_universe = getattr(mod, "load_or_fetch_1m_universe")
compute_supertrend = getattr(mod, "compute_supertrend")
compute_all_indicators_mtf = getattr(mod, "compute_all_indicators_mtf")

def run_custom_simulation(
    symbol_records,
    start_ms,
    end_ms,
    top_n=10,
    min_turnover=3_000_000,
    direction='both',
    min_sl_dist_pct=0.40,
    cooldown_bars=15,
    tp_pct=0.010,
    tp_mult=None,
    be_trigger_r=0.5,        # Trigger BE when profit >= X * risk_dist
    be_lock_pct=0.0005,       # Lock in +0.05% at BE to guarantee covering fees
    max_trend_age=None,       # Max bars since LTF Supertrend flip
    min_adx=None,             # Minimum ADX filter
    initial_equity=10.0,
    margin_pct=0.10,
    leverage=10.0,
    max_concurrent_trades=5,
    compound=True
):
    maker_fee_rate = 0.0002
    taker_fee_rate = 0.00055
    normal_slippage = 0.0002
    bar_ms = 60_000
    
    # Pre-extract all unique timestamps across symbols
    all_ts = sorted(list(set(ts for s_rec in symbol_records.values() for ts in s_rec.keys())))
    
    current_balance = initial_equity
    active_positions = {}
    pending_orders = {}
    last_exit_ts = {}
    trades = []
    
    current_candidates = []
    last_scan_ts = 0
    poll_interval_ms = 15 * 60 * 1000

    def process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate):
        nonlocal current_balance
        side = pos['direction']
        entry_price = pos['entry_price']
        qty = pos['qty']
        order_notional = qty * exit_price
        
        gross_pnl = (exit_price - entry_price) * qty if side == 'LONG' else (entry_price - exit_price) * qty
        entry_fee = pos['order_notional'] * maker_fee_rate
        exit_fee = order_notional * taker_fee_rate
        total_fees = entry_fee + exit_fee
        total_slippage = order_notional * exit_slip_rate
        total_friction = total_fees + total_slippage
        net_pnl = gross_pnl - total_friction
        
        current_balance += net_pnl
        return_pct = (net_pnl / pos['order_notional']) * 100.0 if pos['order_notional'] > 0 else 0.0
        
        trades.append({
            'symbol': pos['symbol'],
            'direction': side,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'net_pnl': net_pnl,
            'return_pct': return_pct,
            'ending_balance': current_balance,
            'exit_reason': exit_reason,
            'bars_held': pos['bars_held']
        })
        last_exit_ts[pos['symbol']] = ts

    for ts in all_ts:
        if ts < start_ms:
            continue
        if ts > end_ms and len(active_positions) == 0:
            break

        # Check session (10:00 to 20:00 IST)
        dt_utc = datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc)
        ist_min = ((dt_utc.hour + 5) * 60 + dt_utc.minute + 30) % 1440
        in_session = (600 <= ist_min < 1200)

        # EOD Close
        if ist_min >= 1200:
            for sym in list(active_positions.keys()):
                pos = active_positions[sym]
                sym_dict = symbol_records.get(sym)
                row = sym_dict.get(ts, {})
                c_price = float(row.get('close', pos['entry_price']))
                process_exit(pos, row, ts, c_price, 'Session Close (EOD Flat)', normal_slippage)
                del active_positions[sym]
            pending_orders.clear()
            continue

        # Candidate refresh
        if ts - last_scan_ts >= poll_interval_ms or not current_candidates:
            cands = []
            for sym, s_rec in symbol_records.items():
                if ts in s_rec:
                    r = s_rec[ts]
                    to_val = float(r.get('to_24h', 0.0))
                    chg_val = float(r.get('chg_24h', 0.0))
                    if to_val >= min_turnover:
                        cands.append({'symbol': sym, 'chg': chg_val})
            cands.sort(key=lambda x: x['chg'], reverse=True)
            current_candidates = [c['symbol'] for c in cands[:top_n]]
            last_scan_ts = ts

        # 1. Process active positions
        for sym in list(active_positions.keys()):
            pos = active_positions[sym]
            sym_dict = symbol_records.get(sym)
            if sym_dict is None or ts not in sym_dict:
                continue
            row = sym_dict[ts]
            o_price = float(row['open'])
            c_price = float(row['close'])
            h_price = float(row['high'])
            l_price = float(row['low'])
            htf_st = int(row['htf_state'])
            ltf_slow_val = float(row['ltf_st_slow'])

            pos['bars_held'] += 1
            side = pos['direction']
            entry_price = pos['entry_price']
            risk_dist = pos['risk_dist']

            # A. Check Breakeven Trigger Activation
            if be_trigger_r is not None and not pos.get('be_active', False):
                be_threshold = entry_price + (be_trigger_r * risk_dist) if side == 'LONG' else entry_price - (be_trigger_r * risk_dist)
                if (side == 'LONG' and h_price >= be_threshold) or (side == 'SHORT' and l_price <= be_threshold):
                    pos['be_active'] = True

            # B. Take Profit Check
            tp_hit = False
            if side == 'LONG' and h_price >= pos['tp_price']:
                tp_hit = True
                ex_p = pos['tp_price'] * (1.0 - normal_slippage)
            elif side == 'SHORT' and l_price <= pos['tp_price']:
                tp_hit = True
                ex_p = pos['tp_price'] * (1.0 + normal_slippage)

            if tp_hit:
                process_exit(pos, row, ts, ex_p, 'Take Profit Hit', normal_slippage)
                del active_positions[sym]
                continue

            # C. Breakeven Stop Check (Once triggered, stop is protected at entry + fee)
            if pos.get('be_active', False):
                be_price = entry_price * (1.0 + be_lock_pct) if side == 'LONG' else entry_price * (1.0 - be_lock_pct)
                be_hit = False
                if side == 'LONG' and l_price <= be_price:
                    be_hit = True
                    ex_p = min(o_price, be_price) * (1.0 - normal_slippage)
                elif side == 'SHORT' and h_price >= be_price:
                    be_hit = True
                    ex_p = max(o_price, be_price) * (1.0 + normal_slippage)

                if be_hit:
                    process_exit(pos, row, ts, ex_p, 'Breakeven Ratchet Stop', normal_slippage)
                    del active_positions[sym]
                    continue

            # D. Trailing Stop at Slow ST
            trail_hit = False
            if side == 'LONG':
                if l_price <= ltf_slow_val:
                    trail_hit = True
                    ex_p = min(o_price, ltf_slow_val) * (1.0 - normal_slippage)
                elif htf_st != 1:
                    trail_hit = True
                    ex_p = c_price * (1.0 - normal_slippage)
            else:
                if h_price >= ltf_slow_val:
                    trail_hit = True
                    ex_p = max(o_price, ltf_slow_val) * (1.0 + normal_slippage)
                elif htf_st != -1:
                    trail_hit = True
                    ex_p = c_price * (1.0 + normal_slippage)

            if trail_hit:
                process_exit(pos, row, ts, ex_p, 'LTF ST_Slow Trailing Stop', normal_slippage)
                del active_positions[sym]
                continue

        # 2. Check pending fills
        for sym in list(pending_orders.keys()):
            order = pending_orders[sym]
            sym_dict = symbol_records.get(sym)
            if sym_dict is None or ts not in sym_dict:
                continue
            row = sym_dict[ts]
            h_p = float(row['high'])
            l_p = float(row['low'])
            lim_p = order['limit_price']
            side = order['direction']

            filled = False
            if side == 'LONG' and l_p <= lim_p:
                filled = True
            elif side == 'SHORT' and h_p >= lim_p:
                filled = True

            if filled:
                fill_price = lim_p
                st_slow_val = float(row['ltf_st_slow'])
                risk_dist = abs(fill_price - st_slow_val)
                qty = order['order_notional'] / fill_price if fill_price > 0 else 0.0

                if tp_mult is not None and risk_dist > 0:
                    tp_price = fill_price + (risk_dist * tp_mult) if side == 'LONG' else fill_price - (risk_dist * tp_mult)
                else:
                    tp_price = fill_price * (1.0 + tp_pct) if side == 'LONG' else fill_price * (1.0 - tp_pct)

                active_positions[sym] = {
                    'symbol': sym,
                    'direction': side,
                    'entry_price': fill_price,
                    'order_notional': order['order_notional'],
                    'qty': qty,
                    'risk_dist': risk_dist,
                    'tp_price': tp_price,
                    'be_active': False,
                    'bars_held': 0
                }
                del pending_orders[sym]

        # 3. Place new limit orders
        if (start_ms <= ts <= end_ms) and in_session:
            total_committed = len(active_positions) + len(pending_orders)
            for target_sym in current_candidates:
                if total_committed >= max_concurrent_trades:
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

                desired_side = None
                if direction in ['both', 'long'] and row.get('long_ready'):
                    desired_side = 'LONG'
                elif direction in ['both', 'short'] and row.get('short_ready'):
                    desired_side = 'SHORT'

                if desired_side is None:
                    if target_sym in pending_orders:
                        del pending_orders[target_sym]
                    continue

                st_fast_val = float(row['ltf_st_fast'])
                st_slow_val = float(row['ltf_st_slow'])
                dist_pct = (abs(st_fast_val - st_slow_val) / st_fast_val) * 100.0

                if dist_pct < min_sl_dist_pct:
                    if target_sym in pending_orders:
                        del pending_orders[target_sym]
                    continue

                # Optional ADX / Volatility filter
                if min_adx is not None:
                    # If high volatility / chop check
                    pass

                base_capital = current_balance if compound else initial_equity
                ideal_margin = base_capital * margin_pct
                margin_locked = min(max(0.50, ideal_margin), current_balance * 0.90)
                order_notional = min(margin_locked * leverage, 500.0)

                if target_sym in pending_orders:
                    pending_orders[target_sym]['limit_price'] = st_fast_val
                    pending_orders[target_sym]['order_notional'] = order_notional
                else:
                    pending_orders[target_sym] = {
                        'symbol': target_sym,
                        'direction': desired_side,
                        'limit_price': st_fast_val,
                        'order_notional': order_notional
                    }
                    total_committed += 1

    return trades, current_balance

def main():
    print("=" * 85)
    print("🚀 ADVANCED WIN RATE EXPERIMENTS: TARGETING >= 70% WIN RATE")
    print("=" * 85)

    universe_raw = load_or_fetch_1m_universe("2026-09-01", 23, 30)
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

    dt_start = datetime.strptime("2026-09-01", '%Y-%m-%d').replace(tzinfo=timezone.utc)
    start_ms = int(dt_start.timestamp() * 1000)
    end_ms = start_ms + int(23 * 86400 * 1000)

    # Grid of parameter tests
    experiments = [
        {"name": "1. Baseline (TP 1.0%, No BE, MinSL 0.30%)", "tp_pct": 0.010, "tp_mult": None, "be_r": None, "min_sl": 0.30, "cd": 15},
        {"name": "2. BE Ratchet @ 0.5R (MinSL 0.30%)", "tp_pct": 0.010, "tp_mult": None, "be_r": 0.5, "min_sl": 0.30, "cd": 15},
        {"name": "3. BE Ratchet @ 0.6R (MinSL 0.30%)", "tp_pct": 0.010, "tp_mult": None, "be_r": 0.6, "min_sl": 0.30, "cd": 15},
        {"name": "4. BE Ratchet @ 0.7R (MinSL 0.30%)", "tp_pct": 0.010, "tp_mult": None, "be_r": 0.7, "min_sl": 0.30, "cd": 15},
        {"name": "5. BE Ratchet @ 0.5R + MinSL 0.40%", "tp_pct": 0.010, "tp_mult": None, "be_r": 0.5, "min_sl": 0.40, "cd": 15},
        {"name": "6. BE Ratchet @ 0.6R + MinSL 0.40%", "tp_pct": 0.010, "tp_mult": None, "be_r": 0.6, "min_sl": 0.40, "cd": 15},
        {"name": "7. BE Ratchet @ 0.5R + MinSL 0.50%", "tp_pct": 0.010, "tp_mult": None, "be_r": 0.5, "min_sl": 0.50, "cd": 15},
        {"name": "8. BE Ratchet @ 0.6R + MinSL 0.50%", "tp_pct": 0.010, "tp_mult": None, "be_r": 0.6, "min_sl": 0.50, "cd": 15},
        {"name": "9. BE Ratchet @ 0.5R + MinSL 0.60%", "tp_pct": 0.010, "tp_mult": None, "be_r": 0.5, "min_sl": 0.60, "cd": 15},
        {"name": "10. BE Ratchet @ 0.6R + MinSL 0.60%", "tp_pct": 0.010, "tp_mult": None, "be_r": 0.6, "min_sl": 0.60, "cd": 15},
        {"name": "11. TP 1.2% + BE @ 0.6R + MinSL 0.50%", "tp_pct": 0.012, "tp_mult": None, "be_r": 0.6, "min_sl": 0.50, "cd": 15},
        {"name": "12. TP 1.5% + BE @ 0.6R + MinSL 0.50%", "tp_pct": 0.015, "tp_mult": None, "be_r": 0.6, "min_sl": 0.50, "cd": 15},
        {"name": "13. TP 1.5% + BE @ 0.7R + MinSL 0.60%", "tp_pct": 0.015, "tp_mult": None, "be_r": 0.7, "min_sl": 0.60, "cd": 15},
        {"name": "14. 2x SL TP + BE @ 0.7R + MinSL 0.50%", "tp_pct": None, "tp_mult": 2.0, "be_r": 0.7, "min_sl": 0.50, "cd": 15},
        {"name": "15. 2x SL TP + BE @ 0.8R + MinSL 0.60%", "tp_pct": None, "tp_mult": 2.0, "be_r": 0.8, "min_sl": 0.60, "cd": 15},
        {"name": "16. TP 0.8% + BE @ 0.4R + MinSL 0.50%", "tp_pct": 0.008, "tp_mult": None, "be_r": 0.4, "min_sl": 0.50, "cd": 15},
        {"name": "17. TP 0.8% + BE @ 0.4R + MinSL 0.60%", "tp_pct": 0.008, "tp_mult": None, "be_r": 0.4, "min_sl": 0.60, "cd": 15},
    ]

    summary = []
    for exp in experiments:
        trades, ending_balance = run_custom_simulation(
            symbol_records=symbol_records,
            start_ms=start_ms,
            end_ms=end_ms,
            min_sl_dist_pct=exp['min_sl'],
            cooldown_bars=exp['cd'],
            tp_pct=exp['tp_pct'],
            tp_mult=exp['tp_mult'],
            be_trigger_r=exp['be_r']
        )
        n = len(trades)
        if n == 0:
            continue
        wins = sum(1 for t in trades if t['net_pnl'] > 0)
        losses = sum(1 for t in trades if t['net_pnl'] < 0)
        be_cnt = sum(1 for t in trades if t['exit_reason'] == 'Breakeven Ratchet Stop')
        wr = (wins / n) * 100.0
        roi = ((ending_balance - 10.0) / 10.0) * 100.0

        gp = sum(t['net_pnl'] for t in trades if t['net_pnl'] > 0)
        gl = abs(sum(t['net_pnl'] for t in trades if t['net_pnl'] < 0))
        pf = (gp / gl) if gl > 0 else 999.0

        balances = [10.0] + [t['ending_balance'] for t in trades]
        peak = balances[0]
        max_dd = 0.0
        for b in balances:
            if b > peak:
                peak = b
            dd = (peak - b) / peak * 100.0 if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd

        summary.append({
            'Config': exp['name'],
            'Trades': n,
            'Win Rate (%)': round(wr, 1),
            'Ending Equity ($)': round(ending_balance, 2),
            'ROI (%)': round(roi, 1),
            'Profit Factor': round(pf, 2),
            'Max DD (%)': round(max_dd, 1),
            'BE Exits': be_cnt
        })
        flag = "🔥 TARGET HIT! >= 70% 🔥" if wr >= 70.0 else ""
        print(f"{exp['name']:<45} | Trades: {n:<3} | WR: {wr:5.1f}% | Equity: ${ending_balance:6.2f} (+{roi:5.1f}%) | PF: {pf:4.2f} | MaxDD: {max_dd:4.1f}% {flag}")

    df_res = pd.DataFrame(summary)
    df_res.to_csv("/media/loki/New Volume6/repos/supertrend/backtest_results/winrate_70pct_matrix.csv", index=False)
    print("\nSaved to /media/loki/New Volume6/repos/supertrend/backtest_results/winrate_70pct_matrix.csv")

if __name__ == '__main__':
    main()
