#!/usr/bin/env python3
"""
Backtest Simulation: Constant Static TP & Static SL (No Trailing Stop)
Parameters tested:
1. Static TP 0.6% : Static SL 0.8%
2. Static TP 0.8% : Static SL 0.6%
3. Static TP 0.8% : Static SL 0.8%
4. Static TP 1.0% : Static SL 0.8%
Evaluated across:
- 23-day September live universe
- 90-day full summer universe
- 1 trade @ 92%, 1 trade @ 50%, 5 trades @ 10%
"""

import os
import sys
import pickle
import pandas as pd
from datetime import datetime, timezone

sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')

from importlib import import_module
mod = import_module("1min")
load_or_fetch_1m_universe = getattr(mod, "load_or_fetch_1m_universe")
compute_all_indicators_mtf = getattr(mod, "compute_all_indicators_mtf")

def run_static_tp_sl_sim(
    symbol_records,
    start_ms,
    end_ms,
    tp_pct=0.006,        # Constant static Take Profit (e.g. 0.6%)
    sl_pct=0.008,        # Constant static Stop Loss (e.g. 0.8%)
    min_sl_dist_pct=0.70,# Filter for signal entry
    initial_equity=10.0,
    margin_pct=0.92,
    leverage=10.0,
    max_concurrent_trades=1,
    cooldown_bars=15,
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

        # EOD Close at 20:00 IST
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

        # Candidate refresh every 15 min
        if ts - last_scan_ts >= poll_interval_ms or not current_candidates:
            cands = []
            for sym, s_rec in symbol_records.items():
                if ts in s_rec:
                    r = s_rec[ts]
                    to_val = float(r.get('to_24h', 0.0))
                    chg_val = float(r.get('chg_24h', 0.0))
                    if to_val >= 3_000_000:
                        cands.append({'symbol': sym, 'chg': chg_val})
            cands.sort(key=lambda x: x['chg'], reverse=True)
            current_candidates = [c['symbol'] for c in cands[:10]]
            last_scan_ts = ts

        # 1. Process active positions with STRICT STATIC TP and STATIC SL (NO TRAILING)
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

            pos['bars_held'] += 1
            side = pos['direction']
            tp_price = pos['tp_price']
            sl_price = pos['sl_price']

            # Check Take Profit
            tp_hit = False
            if side == 'LONG' and h_price >= tp_price:
                tp_hit = True
                ex_p = tp_price * (1.0 - normal_slippage)
            elif side == 'SHORT' and l_price <= tp_price:
                tp_hit = True
                ex_p = tp_price * (1.0 + normal_slippage)

            # Check Static Stop Loss
            sl_hit = False
            if side == 'LONG' and l_price <= sl_price:
                sl_hit = True
                ex_p = min(o_price, sl_price) * (1.0 - normal_slippage)
            elif side == 'SHORT' and h_price >= sl_price:
                sl_hit = True
                ex_p = max(o_price, sl_price) * (1.0 + normal_slippage)

            # Intrabar ambiguity resolution: if both hit in same 1m bar
            if tp_hit and sl_hit:
                # Conservative: assume stop loss hit first
                tp_hit = False

            if tp_hit:
                process_exit(pos, row, ts, ex_p, f'Static Take Profit (+{tp_pct*100:.1f}%)', normal_slippage)
                del active_positions[sym]
                continue
            elif sl_hit:
                process_exit(pos, row, ts, ex_p, f'Static Stop Loss (-{sl_pct*100:.1f}%)', normal_slippage)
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
                qty = order['order_notional'] / fill_price if fill_price > 0 else 0.0

                # STATIC BRACKET ORDERS:
                if side == 'LONG':
                    tp_price = fill_price * (1.0 + tp_pct)
                    sl_price = fill_price * (1.0 - sl_pct)
                else:
                    tp_price = fill_price * (1.0 - tp_pct)
                    sl_price = fill_price * (1.0 + sl_pct)

                active_positions[sym] = {
                    'symbol': sym,
                    'direction': side,
                    'entry_price': fill_price,
                    'order_notional': order['order_notional'],
                    'qty': qty,
                    'tp_price': tp_price,
                    'sl_price': sl_price,
                    'bars_held': 0
                }
                del pending_orders[sym]
            else:
                # Cancel pending order if 1m fast ST flips or HTF flips
                htf_st = int(row['htf_state'])
                ltf_fast_dir = int(row['ltf_st_fast_dir'])
                if side == 'LONG' and (htf_st != 1 or ltf_fast_dir != 1):
                    del pending_orders[sym]
                elif side == 'SHORT' and (htf_st != -1 or ltf_fast_dir != -1):
                    del pending_orders[sym]

        # 3. Candidate signal evaluation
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
            ltf_fast_dir = int(row['ltf_st_fast_dir'])
            ltf_slow_dir = int(row['ltf_st_slow_dir'])

            if htf_st == 1 and ltf_fast_dir == 1 and ltf_slow_dir == 1:
                sig_side = 'LONG'
            elif htf_st == -1 and ltf_fast_dir == -1 and ltf_slow_dir == -1:
                sig_side = 'SHORT'
            else:
                continue

            st_fast_val = float(row['ltf_st_fast'])
            st_slow_val = float(row['ltf_st_slow'])

            # SL Distance filter (Signal Quality)
            dist_pct = abs(st_fast_val - st_slow_val) / st_fast_val * 100.0
            if dist_pct < min_sl_dist_pct:
                continue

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
        return 0, 0.0, current_balance, 0.0, 0.0, 0.0, 0, 0, 0, 0

    wins = sum(1 for t in trades if t['net_pnl'] > 0)
    losses = sum(1 for t in trades if t['net_pnl'] < 0)
    wr = (wins / n_trades) * 100.0
    roi = ((current_balance - initial_equity) / initial_equity) * 100.0

    gross_w = sum(t['net_pnl'] for t in trades if t['net_pnl'] > 0)
    gross_l = abs(sum(t['net_pnl'] for t in trades if t['net_pnl'] < 0))
    pf = gross_w / gross_l if gross_l > 0 else 999.0

    avg_w = gross_w / wins if wins > 0 else 0.0
    avg_l = gross_l / losses if losses > 0 else 0.0

    balances = [initial_equity] + [t['ending_balance'] for t in trades]
    peak = balances[0]
    max_dd = 0.0
    for b in balances:
        if b > peak:
            peak = b
        dd = (peak - b) / peak * 100.0 if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

    return n_trades, wr, current_balance, roi, pf, max_dd, wins, losses, avg_w, avg_l

def main():
    print("=" * 95)
    print("📊 BACKTEST STUDY: CONSTANT STATIC TP vs STATIC SL (NO TRAILING STOP)")
    print("=" * 95)
    
    import gc

    test_matrix = [
        # (Name, tp_pct, sl_pct, margin_pct, max_trades)
        ("Static TP 0.6% : SL 0.8% | 1trd@92%", 0.006, 0.008, 0.92, 1),
        ("Static TP 0.6% : SL 0.8% | 1trd@50%", 0.006, 0.008, 0.50, 1),
        ("Static TP 0.6% : SL 0.8% | 5trd@10%", 0.006, 0.008, 0.10, 5),
        ("Static TP 0.8% : SL 0.6% | 1trd@92%", 0.008, 0.006, 0.92, 1),
        ("Static TP 0.8% : SL 0.6% | 1trd@50%", 0.008, 0.006, 0.50, 1),
        ("Static TP 0.8% : SL 0.8% | 1trd@92%", 0.008, 0.008, 0.92, 1),
        ("Static TP 0.8% : SL 0.8% | 1trd@50%", 0.008, 0.008, 0.50, 1),
        ("Static TP 1.0% : SL 0.8% | 1trd@92%", 0.010, 0.008, 0.92, 1),
        ("Static TP 1.0% : SL 0.8% | 1trd@50%", 0.010, 0.008, 0.50, 1),
    ]

    def prep_records(raw_univ):
        dfs = {}
        for sym, df in raw_univ.items():
            if len(df) >= 1440:
                p = compute_all_indicators_mtf(df.copy(), 1, 5)
                if p is not None:
                    dfs[sym] = p
        return {s: {int(r['timestamp']): r for r in d.to_dict('records')} for s, d in dfs.items()}

    print("\n📦 Loading 23-day universe...")
    univ_sep = load_or_fetch_1m_universe("2026-09-01", 23, 30)
    print("Computing indicators for 23-day universe...")
    recs_sep = prep_records(univ_sep)
    del univ_sep
    gc.collect()

    dt_sep_s = datetime.strptime("2026-09-01", '%Y-%m-%d').replace(tzinfo=timezone.utc)
    s_ms_sep = int(dt_sep_s.timestamp() * 1000)
    e_ms_sep = s_ms_sep + int(23 * 86400 * 1000)

    print("\n" + "=" * 95)
    print("🗓️ 1. RECENT 23-DAY LIVE WINDOW (2026-09-01 to 2026-09-24)")
    print("=" * 95)
    sep_results = []
    for name, tp, sl, m_pct, m_trd in test_matrix:
        n, wr, eq, roi, pf, dd, w, l, aw, al = run_static_tp_sl_sim(
            symbol_records=recs_sep,
            start_ms=s_ms_sep,
            end_ms=e_ms_sep,
            tp_pct=tp,
            sl_pct=sl,
            min_sl_dist_pct=0.70,
            initial_equity=10.0,
            margin_pct=m_pct,
            leverage=10.0,
            max_concurrent_trades=m_trd,
            compound=True
        )
        sep_results.append({
            'Configuration': name,
            'Trades': n,
            'Win Rate (%)': round(wr, 1),
            'Ending Eq ($)': round(eq, 2),
            'Net ROI (%)': round(roi, 1),
            'Profit Factor': round(pf, 2),
            'Max DD (%)': round(dd, 1),
            'Wins': w,
            'Losses': l
        })
        print(f"✅ {name:<38} | Trd: {n:<4} | WR: {wr:5.1f}% | Equity: ${eq:7.2f} (+{roi:6.1f}%) | PF: {pf:4.2f} | DD: {dd:4.1f}%")

    del recs_sep
    gc.collect()

    print("\n" + "=" * 95)
    print("🗓️ 2. FULL 90-DAY OUT-OF-SAMPLE (2026-06-01 to 2026-09-01)")
    print("=" * 95)
    print("📦 Loading 90-day universe...")
    univ_90d = load_or_fetch_1m_universe("2026-06-01", 90, 30)
    print("Computing indicators for 90-day universe...")
    recs_90d = prep_records(univ_90d)
    del univ_90d
    gc.collect()

    dt_90d_s = datetime.strptime("2026-06-01", '%Y-%m-%d').replace(tzinfo=timezone.utc)
    s_ms_90d = int(dt_90d_s.timestamp() * 1000)
    e_ms_90d = s_ms_90d + int(90 * 86400 * 1000)

    results_90d = []
    for name, tp, sl, m_pct, m_trd in test_matrix:
        n, wr, eq, roi, pf, dd, w, l, aw, al = run_static_tp_sl_sim(
            symbol_records=recs_90d,
            start_ms=s_ms_90d,
            end_ms=e_ms_90d,
            tp_pct=tp,
            sl_pct=sl,
            min_sl_dist_pct=0.70,
            initial_equity=10.0,
            margin_pct=m_pct,
            leverage=10.0,
            max_concurrent_trades=m_trd,
            compound=True
        )
        results_90d.append({
            'Configuration': name,
            'Trades': n,
            'Win Rate (%)': round(wr, 1),
            'Ending Eq ($)': round(eq, 2),
            'Net ROI (%)': round(roi, 1),
            'Profit Factor': round(pf, 2),
            'Max DD (%)': round(dd, 1),
            'Wins': w,
            'Losses': l
        })
        print(f"✅ {name:<38} | Trd: {n:<4} | WR: {wr:5.1f}% | Equity: ${eq:7.2f} (+{roi:6.1f}%) | PF: {pf:4.2f} | DD: {dd:4.1f}%")

    df_sep = pd.DataFrame(sep_results)
    df_90d = pd.DataFrame(results_90d)
    df_sep.to_csv("/media/loki/New Volume6/repos/supertrend/backtest_results/static_tp_sl_23d_results.csv", index=False)
    df_90d.to_csv("/media/loki/New Volume6/repos/supertrend/backtest_results/static_tp_sl_90d_results.csv", index=False)

if __name__ == '__main__':
    main()
