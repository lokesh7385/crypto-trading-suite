#!/usr/bin/env python3
"""
Research script to discover parameter combinations and filters that achieve:
1. Win Rate >= 70% (or higher)
2. Total Ending Equity / Net Profit >= Baseline (~$42+ on $10 initial capital, or equivalent ROI)
3. Lower trade count is completely acceptable.
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timezone

sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')

from importlib import import_module
mod = import_module("1min")
load_or_fetch_1m_universe = getattr(mod, "load_or_fetch_1m_universe")
compute_supertrend = getattr(mod, "compute_supertrend")
compute_all_indicators_mtf = getattr(mod, "compute_all_indicators_mtf")

def run_simulation(
    symbol_records,
    start_ms,
    end_ms,
    top_n=10,
    min_turnover=3_000_000,
    direction='both',
    min_sl_dist_pct=0.40,
    max_sl_dist_pct=None,
    cooldown_bars=15,
    tp_pct=0.010,
    tp_mult=None,
    be_trigger_pct=None,      # Move SL to BE when price moves +X%
    be_lock_pct=0.0015,       # Lock in +0.15% (covers 0.02% maker + 0.055% taker + slippage = net positive)
    require_candle_color=False,# Bullish candle for Long, Bearish for Short
    adx_min=None,             # ADX filter
    rsi_filter=False,         # RSI > 50 for Long, RSI < 50 for Short
    htf_15m_filter=False,     # Trend alignment with 15m HTF
    initial_equity=10.0,
    margin_pct=0.10,
    leverage=10.0,
    max_concurrent_trades=5,
    compound=True
):
    maker_fee_rate = 0.0002
    taker_fee_rate = 0.00055
    normal_slippage = 0.0002
    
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

            # A. Check Breakeven Trigger Activation
            if be_trigger_pct is not None and not pos.get('be_active', False):
                be_threshold = entry_price * (1.0 + be_trigger_pct) if side == 'LONG' else entry_price * (1.0 - be_trigger_pct)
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

            # C. Breakeven Stop Check (Once triggered, stop is protected at entry + lock_pct)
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

            # D. Trailing Stop at Slow ST or HTF trend change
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
            else:
                # Cancel pending order if 1m fast ST flips or HTF flips
                htf_st = int(row['htf_state'])
                ltf_fast_st = int(row['ltf_fast_state'])
                if side == 'LONG' and (htf_st != 1 or ltf_fast_st != 1):
                    del pending_orders[sym]
                elif side == 'SHORT' and (htf_st != -1 or ltf_fast_st != -1):
                    del pending_orders[sym]

        # 3. New Signal Generation
        if not in_session:
            continue
        if len(active_positions) + len(pending_orders) >= max_concurrent_trades:
            continue

        for sym in current_candidates:
            if len(active_positions) + len(pending_orders) >= max_concurrent_trades:
                break
            if sym in active_positions or sym in pending_orders:
                continue

            last_ex = last_exit_ts.get(sym, 0)
            if (ts - last_ex) < (cooldown_bars * 60_000):
                continue

            sym_dict = symbol_records.get(sym)
            if sym_dict is None or ts not in sym_dict:
                continue
            row = sym_dict[ts]

            htf_st = int(row['htf_state'])
            ltf_fast_st = int(row['ltf_fast_state'])
            ltf_slow_st = int(row['ltf_slow_state'])

            # Both STs must agree with HTF
            if htf_st == 1 and ltf_fast_st == 1 and ltf_slow_st == 1:
                sig_side = 'LONG'
            elif htf_st == -1 and ltf_fast_st == -1 and ltf_slow_st == -1:
                sig_side = 'SHORT'
            else:
                continue

            if direction == 'long' and sig_side != 'LONG':
                continue
            if direction == 'short' and sig_side != 'SHORT':
                continue

            c_p = float(row['close'])
            o_p = float(row['open'])
            st_fast_val = float(row['ltf_st_fast'])
            st_slow_val = float(row['ltf_st_slow'])

            # Candle color filter (optional)
            if require_candle_color:
                if sig_side == 'LONG' and c_p <= o_p:
                    continue
                if sig_side == 'SHORT' and c_p >= o_p:
                    continue

            # ADX filter (optional)
            if adx_min is not None and 'adx' in row:
                if float(row['adx']) < adx_min:
                    continue

            # RSI filter (optional)
            if rsi_filter and 'rsi' in row:
                rsi_val = float(row['rsi'])
                if sig_side == 'LONG' and rsi_val <= 50.0:
                    continue
                if sig_side == 'SHORT' and rsi_val >= 50.0:
                    continue

            # SL Distance filter
            sl_dist_pct = abs(st_fast_val - st_slow_val) / st_fast_val
            if min_sl_dist_pct is not None and sl_dist_pct < (min_sl_dist_pct / 100.0):
                continue
            if max_sl_dist_pct is not None and sl_dist_pct > (max_sl_dist_pct / 100.0):
                continue

            # Calculate order notional
            equity_base = current_balance if compound else initial_equity
            order_notional = equity_base * margin_pct * leverage

            pending_orders[sym] = {
                'symbol': sym,
                'direction': sig_side,
                'limit_price': st_fast_val,
                'order_notional': order_notional,
                'created_ts': ts
            }

    n_trades = len(trades)
    if n_trades == 0:
        return 0, 0.0, current_balance, 0.0, 0.0, 0.0, 0, 0

    wins = sum(1 for t in trades if t['net_pnl'] > 0)
    losses = sum(1 for t in trades if t['net_pnl'] < 0)
    win_rate = (wins / n_trades) * 100.0
    roi_pct = ((current_balance - initial_equity) / initial_equity) * 100.0

    gross_profit = sum(t['net_pnl'] for t in trades if t['net_pnl'] > 0)
    gross_loss = abs(sum(t['net_pnl'] for t in trades if t['net_pnl'] < 0))
    pf = (gross_profit / gross_loss) if gross_loss > 0 else 999.0

    balances = [initial_equity] + [t['ending_balance'] for t in trades]
    peak = balances[0]
    max_dd = 0.0
    for b in balances:
        if b > peak:
            peak = b
        dd = (peak - b) / peak * 100.0 if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

    return n_trades, win_rate, current_balance, roi_pct, pf, max_dd, wins, losses

def main():
    print("=" * 80)
    print("🎯 SYSTEMATIC WIN RATE SEARCH: TARGET >= 70% WIN RATE & EQUAL/BETTER PROFIT")
    print("=" * 80)
    
    universe_raw = load_or_fetch_1m_universe(
        start_date_str="2026-09-01",
        duration_days=23,
        universe_size=30
    )
        
    dfs_by_symbol = {}
    for sym, raw_df in universe_raw.items():
        if len(raw_df) >= 1440:
            df_proc = compute_all_indicators_mtf(raw_df.copy(), ltf_mins=1, htf_mins=5)
            if df_proc is not None:
                # Add candle color / RSI / ADX if available
                dfs_by_symbol[sym] = df_proc

    symbol_records = {
        sym: {int(r['timestamp']): r for r in df.to_dict('records')}
        for sym, df in dfs_by_symbol.items()
    }
    
    dt_start = datetime.strptime("2026-09-01", '%Y-%m-%d').replace(tzinfo=timezone.utc)
    start_ms = int(dt_start.timestamp() * 1000)
    end_ms = start_ms + int(23 * 86400 * 1000)

    # Let's run a broad grid search:
    # 1. min_sl_dist: [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    # 2. max_sl_dist: [None, 1.50, 2.00]
    # 3. tp_pct: [0.005, 0.006, 0.007, 0.008, 0.010, 0.012, 0.015]
    # 4. tp_mult: [None, 1.0, 1.2, 1.5, 2.0]
    # 5. be_trigger_pct: [None, 0.004, 0.005, 0.006]
    # 6. require_candle_color: [False, True]
    # 7. margin_pct & max_trades:
    #    - 5 trades @ 10% margin
    #    - 2 trades @ 25% margin
    #    - 1 trade @ 50% margin
    #    - 1 trade @ 92% margin (compounded)

    experiments = []

    # A. TP Scaling with baseline filters
    for tp in [0.005, 0.006, 0.007, 0.008, 0.009, 0.010]:
        for min_sl in [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
            experiments.append({
                'name': f'TP {tp*100:.1f}% | MinSL {min_sl:.2f}%',
                'tp_pct': tp,
                'tp_mult': None,
                'min_sl': min_sl,
                'max_sl': None,
                'be_trigger': None,
                'candle_col': False,
                'margin_pct': 0.10,
                'max_trades': 5
            })

    # B. Breakeven Trailing combinations
    for tp in [0.008, 0.010, 0.012]:
        for min_sl in [0.40, 0.50, 0.60]:
            for be_trig in [0.004, 0.005, 0.006]:
                experiments.append({
                    'name': f'TP {tp*100:.1f}% | MinSL {min_sl:.2f}% | BE@{be_trig*100:.1f}%',
                    'tp_pct': tp,
                    'tp_mult': None,
                    'min_sl': min_sl,
                    'max_sl': None,
                    'be_trigger': be_trig,
                    'candle_col': False,
                    'margin_pct': 0.10,
                    'max_trades': 5
                })

    # C. Candle Color Confirmation filter
    for tp in [0.006, 0.007, 0.008, 0.010]:
        for min_sl in [0.40, 0.50, 0.60]:
            experiments.append({
                'name': f'TP {tp*100:.1f}% | MinSL {min_sl:.2f}% | CandleCol Confirmed',
                'tp_pct': tp,
                'tp_mult': None,
                'min_sl': min_sl,
                'max_sl': None,
                'be_trigger': None,
                'candle_col': True,
                'margin_pct': 0.10,
                'max_trades': 5
            })

    # D. Sizing adjustments for high win-rate setups
    # (If WR is >= 70%, what happens with 1 trade @ 50% or 92% margin, or 2 trades @ 25% margin?)
    for tp in [0.006, 0.007, 0.008]:
        for min_sl in [0.50, 0.60, 0.70]:
            for m_pct, m_trades in [(0.25, 2), (0.50, 1), (0.92, 1)]:
                experiments.append({
                    'name': f'TP {tp*100:.1f}% | MinSL {min_sl:.2f}% | {m_trades}Trd@{int(m_pct*100)}%Mrg',
                    'tp_pct': tp,
                    'tp_mult': None,
                    'min_sl': min_sl,
                    'max_sl': None,
                    'be_trigger': None,
                    'candle_col': False,
                    'margin_pct': m_pct,
                    'max_trades': m_trades
                })

    print(f"🔬 Running {len(experiments)} candidate configurations...\n")

    results = []
    qualifying_70 = []

    for exp in experiments:
        n_trd, wr, eq, roi, pf, mdd, w, l = run_simulation(
            symbol_records=symbol_records,
            start_ms=start_ms,
            end_ms=end_ms,
            top_n=10,
            min_turnover=3_000_000,
            direction='both',
            min_sl_dist_pct=exp['min_sl'],
            max_sl_dist_pct=exp['max_sl'],
            cooldown_bars=15,
            tp_pct=exp['tp_pct'],
            tp_mult=exp['tp_mult'],
            be_trigger_pct=exp['be_trigger'],
            require_candle_color=exp['candle_col'],
            initial_equity=10.0,
            margin_pct=exp['margin_pct'],
            leverage=10.0,
            max_concurrent_trades=exp['max_trades'],
            compound=True
        )

        row = {
            'Config': exp['name'],
            'Trades': n_trd,
            'Win Rate (%)': round(wr, 1),
            'Ending Equity ($)': round(eq, 2),
            'ROI (%)': round(roi, 1),
            'Profit Factor': round(pf, 2),
            'Max DD (%)': round(mdd, 1),
            'Wins': w,
            'Losses': l
        }
        results.append(row)

        if wr >= 70.0:
            qualifying_70.append(row)
            print(f"🌟 [70%+ HIT!] {exp['name']:<55} | Trd: {n_trd:<4} | WR: {wr:5.1f}% | Eq: ${eq:7.2f} (+{roi:6.1f}%) | PF: {pf:4.2f} | DD: {mdd:4.1f}%")

    df_res = pd.DataFrame(results)
    df_res.to_csv("/media/loki/New Volume6/repos/supertrend/backtest_results/broad_winrate_search.csv", index=False)
    
    print("\n" + "=" * 80)
    print(f"🏆 TOP CONFIGURATIONS WITH WIN RATE >= 70% (Sorted by Ending Equity):")
    print("=" * 80)
    
    if qualifying_70:
        df_70 = pd.DataFrame(qualifying_70).sort_values(by='Ending Equity ($)', ascending=False)
        print(df_70.to_string(index=False))
        df_70.to_csv("/media/loki/New Volume6/repos/supertrend/backtest_results/top_70pct_winrate_configs.csv", index=False)
    else:
        print("No configurations hit >= 70.0% win rate in this grid. Top win rates:")
        top_wr = df_res.sort_values(by='Win Rate (%)', ascending=False).head(15)
        print(top_wr.to_string(index=False))

if __name__ == '__main__':
    main()
