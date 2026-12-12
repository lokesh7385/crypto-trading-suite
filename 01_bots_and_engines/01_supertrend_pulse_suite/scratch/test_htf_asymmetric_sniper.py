#!/usr/bin/env python3
"""
HTF Asymmetric Sniper:
Key Principles:
1. Tight Structural Entry: Only enter when distance to support (SL) is <= 1.20% (No chasing!).
2. Asymmetric Risk-Reward: Risk = 0.8% - 1.2%, Reward = +2.5% to +8.0% (1:2 to 1:5+ R:R).
3. Two-Stage Execution:
   - Stage 1: Close 50% at +2.0% (or 2.0R).
   - Breakeven Ratchet: Move SL to entry + 0.10% (Trade becomes completely risk-free).
   - Stage 2: Target +5.0% / +8.0% or trail with 15m Slow ST for mega-moves (+10% to +25%+).
"""
import sys
import os
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timezone

sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')
import importlib
one_min = importlib.import_module('1min')
compute_all_indicators_mtf = one_min.compute_all_indicators_mtf
calculate_scalping_metrics = one_min.calculate_scalping_metrics

def run_asymmetric_sim(recs, start_ms, end_ms, ltf_mins=15, max_risk_pct=0.012, tp1_pct=0.020, tp2_pct=0.060, leverage=5.0, margin_pct=0.25, max_trades=3):
    all_timestamps = sorted(list(set.union(*[set(r.keys()) for r in recs.values()])))

    maker_fee = 0.0002
    taker_fee = 0.00055
    normal_slip = 0.0002
    sl_slip = 0.0005
    funding_rate_8h = 0.0001
    bars_per_8h = int(480 / ltf_mins)

    capital = 100.0
    active_pos = {}
    pending_orders = {}
    executed_trades = []

    current_candidates = []
    last_poll_ts = None

    for ts in all_timestamps:
        if ts < start_ms: continue
        if ts > end_ms and len(active_pos) == 0: break

        # Discovery every 15m
        minute_of_day = (ts // (60 * 1000)) % (24 * 60)
        if (minute_of_day % 15 == 0) or last_poll_ts is None:
            last_poll_ts = ts
            candidates = []
            for s, r_dict in recs.items():
                if ts not in r_dict: continue
                r = r_dict[ts]
                to24 = float(r.get('to_24h', 0.0))
                chg24 = float(r.get('chg_24h', 0.0))
                if to24 >= 1_000_000.0:
                    candidates.append((s, chg24, to24))
            candidates.sort(key=lambda x: x[1], reverse=True)
            current_candidates = [x[0] for x in candidates[:10]]

        # Exits
        for s in list(active_pos.keys()):
            pos = active_pos[s]
            r_dict = recs.get(s)
            if r_dict is None or ts not in r_dict: continue
            row = r_dict[ts]

            h = float(row['high'])
            l = float(row['low'])
            c = float(row['close'])
            o = float(row['open'])
            ep = pos['entry_price']
            side = pos['direction']
            st_slow = float(row['ltf_st_slow'])

            pos['bars_held'] += 1
            exit_price = None
            exit_reason = None
            exit_slip = normal_slip

            # Stage 1 TP
            if not pos['tp1_hit']:
                target1 = ep * (1.0 + tp1_pct) if side == 'LONG' else ep * (1.0 - tp1_pct)
                if (side == 'LONG' and h >= target1) or (side == 'SHORT' and l <= target1):
                    pos['tp1_hit'] = True
                    leg1_gross = (target1 - ep) * (pos['orig_qty'] * 0.5) if side == 'LONG' else (ep - target1) * (pos['orig_qty'] * 0.5)
                    leg1_fees = (target1 * pos['orig_qty'] * 0.5 * taker_fee) + (ep * pos['orig_qty'] * 0.5 * maker_fee)
                    leg1_net = leg1_gross - leg1_fees
                    capital += leg1_net
                    pos['pnl_accum'] += leg1_net
                    pos['qty'] = pos['orig_qty'] * 0.5
                    pos['sl_price'] = ep * (1.0 + 0.001) if side == 'LONG' else ep * (1.0 - 0.001)

            # Stage 2 Runner or SL
            if pos['tp1_hit']:
                if tp2_pct is not None:
                    target2 = ep * (1.0 + tp2_pct) if side == 'LONG' else ep * (1.0 - tp2_pct)
                    if (side == 'LONG' and h >= target2) or (side == 'SHORT' and l <= target2):
                        exit_price = target2
                        exit_reason = f"Stage 2 Big Target (+{tp2_pct*100:.1f}%)"

                if exit_price is None:
                    if side == 'LONG':
                        sl_ref = max(pos['sl_price'], st_slow)
                        if c < sl_ref or l <= pos['sl_price']:
                            exit_price = min(c, sl_ref) * (1.0 - normal_slip)
                            exit_reason = "Runner Trailing Exit"
                    else:
                        sl_ref = min(pos['sl_price'], st_slow)
                        if c > sl_ref or h >= pos['sl_price']:
                            exit_price = max(c, sl_ref) * (1.0 + normal_slip)
                            exit_reason = "Runner Trailing Exit"
            else:
                # Pre-TP1 Stop Loss
                if side == 'LONG':
                    if l <= pos['cat_sl']:
                        exit_slip = sl_slip
                        exit_price = min(o, pos['cat_sl']) * (1.0 - sl_slip)
                        exit_reason = "Structural Stop Loss"
                    elif c < st_slow:
                        exit_price = c * (1.0 - normal_slip)
                        exit_reason = "15m ST Slow Invalidation"
                else:
                    if h >= pos['cat_sl']:
                        exit_slip = sl_slip
                        exit_price = max(o, pos['cat_sl']) * (1.0 + sl_slip)
                        exit_reason = "Structural Stop Loss"
                    elif c > st_slow:
                        exit_price = c * (1.0 + normal_slip)
                        exit_reason = "15m ST Slow Invalidation"

            if exit_price is not None:
                qty_rem = pos['qty']
                gross = (exit_price - ep) * qty_rem if side == 'LONG' else (ep - exit_price) * qty_rem
                fees = exit_price * qty_rem * taker_fee
                if not pos['tp1_hit']:
                    fees += ep * pos['orig_qty'] * maker_fee
                slip_cost = exit_price * qty_rem * exit_slip
                funding = (ep * qty_rem) * (int(pos['bars_held'] / bars_per_8h) * funding_rate_8h)
                net_rem = gross - fees - slip_cost - funding
                total_pnl = pos['pnl_accum'] + net_rem
                capital += net_rem

                raw_move = (exit_price - ep) / ep * 100.0 if side == 'LONG' else (ep - exit_price) / ep * 100.0
                if pos['tp1_hit']:
                    raw_move = (tp1_pct * 50.0) + (raw_move * 50.0)

                executed_trades.append({
                    'symbol': s,
                    'direction': side,
                    'entry_price': ep,
                    'exit_price': exit_price,
                    'net_pnl': total_pnl,
                    'pct_gain': raw_move,
                    'bars_held': pos['bars_held'],
                    'reason': exit_reason
                })
                del active_pos[s]

        # Fills
        for s in list(pending_orders.keys()):
            order = pending_orders[s]
            r_dict = recs.get(s)
            if r_dict is None or ts not in r_dict:
                del pending_orders[s]
                continue
            row = r_dict[ts]
            h = float(row['high'])
            l = float(row['low'])
            limit_p = order['limit_p']
            side = order['side']

            filled = False
            if side == 'LONG' and l <= limit_p: filled = True
            elif side == 'SHORT' and h >= limit_p: filled = True

            if filled:
                qty = order['notional'] / limit_p
                active_pos[s] = {
                    'symbol': s,
                    'direction': side,
                    'entry_price': limit_p,
                    'orig_qty': qty,
                    'qty': qty,
                    'cat_sl': order['sl_p'],
                    'tp1_hit': False,
                    'pnl_accum': 0.0,
                    'bars_held': 0
                }
                del pending_orders[s]

        # New Orders
        total_comm = len(active_pos) + len(pending_orders)
        for s in current_candidates:
            if total_comm >= max_trades: break
            if s in active_pos: continue

            r_dict = recs.get(s)
            if r_dict is None or ts not in r_dict: continue
            row = r_dict[ts]

            long_ready = bool(row['long_ready'])
            short_ready = bool(row['short_ready'])
            st_fast = float(row['ltf_st_fast'])
            st_slow = float(row['ltf_st_slow'])

            desired_side = None
            limit_p = None
            sl_p = None

            if long_ready:
                risk = (st_fast - st_slow) / st_fast
                # Tight risk requirement: risk between 0.4% and max_risk_pct (e.g. 1.2%)
                if 0.004 <= risk <= max_risk_pct:
                    desired_side = 'LONG'
                    limit_p = st_fast
                    sl_p = st_slow
            elif short_ready:
                risk = (st_slow - st_fast) / st_fast
                if 0.004 <= risk <= max_risk_pct:
                    desired_side = 'SHORT'
                    limit_p = st_fast
                    sl_p = st_slow

            if desired_side:
                margin = min(capital * margin_pct, capital * 0.90)
                notional = margin * leverage
                if notional >= 5.0:
                    pending_orders[s] = {
                        'symbol': s,
                        'side': desired_side,
                        'limit_p': limit_p,
                        'sl_p': sl_p,
                        'notional': notional
                    }
                    total_comm += 1

    if not executed_trades:
        return {'trades': 0, 'wr': 0.0, 'pf': 0.0, 'roi': 0.0, 'dd': 0.0, 'moves_2_5': 0, 'moves_5': 0, 'max_win': 0.0}

    wins = [t for t in executed_trades if t['net_pnl'] > 0]
    losses = [t for t in executed_trades if t['net_pnl'] <= 0]
    wr = len(wins) / len(executed_trades) * 100.0
    gw = sum(t['net_pnl'] for t in wins)
    gl = abs(sum(t['net_pnl'] for t in losses))
    pf = gw / gl if gl > 0 else 999.0

    moves_2_5 = len([t for t in executed_trades if t['pct_gain'] >= 2.0])
    moves_5 = len([t for t in executed_trades if t['pct_gain'] >= 4.0])
    max_win = max([t['pct_gain'] for t in executed_trades])

    curve = [100.0]
    curr = 100.0
    for t in executed_trades:
        curr += t['net_pnl']
        curve.append(curr)
    pk = curve[0]
    max_dd = 0.0
    for b in curve:
        if b > pk: pk = b
        dd = (pk - b) / pk * 100.0
        if dd > max_dd: max_dd = dd

    roi = (capital - 100.0) / 100.0 * 100.0
    return {
        'trades': len(executed_trades),
        'wr': wr,
        'pf': pf,
        'roi': roi,
        'dd': max_dd,
        'moves_2_5': moves_2_5,
        'moves_5': moves_5,
        'max_win': max_win
    }

def main():
    print("Loading September 2026 dataset (Aug 30 to Oct 01, 2026)...")
    cache_path = 'data_cache/pit_universe_1m_2026-09-01_30d_option_a_top3.pkl'
    with open(cache_path, 'rb') as f:
        pkg = pickle.load(f)
    raw_data = pkg['data']

    print("Computing 15m/60m MTF indicators...")
    dfs = {}
    for sym, df in raw_data.items():
        if len(df) >= 2880:
            p = compute_all_indicators_mtf(df.copy(), 15, 60)
            if p is not None: dfs[sym] = p
    recs = {s: {int(r['timestamp']): r for r in df.to_dict('records')} for s, df in dfs.items()}

    start_ms = int(datetime(2026, 9, 1, tzinfo=timezone.utc).timestamp() * 1000)
    end_ms = int(datetime(2026, 9, 28, tzinfo=timezone.utc).timestamp() * 1000)

    print("\nEvaluating Asymmetric Sniper Parameters on 15m / 1h HTF:")
    experiments = [
        # (name, max_risk, tp1, tp2, lev, margin, slots)
        ("1. Sniper 1:2 R:R (Max Risk 1.0%, 50% @ +2.0%, 50% @ +4.0%)", 0.010, 0.020, 0.040, 5.0, 0.25, 3),
        ("2. Sniper 1:3 R:R (Max Risk 1.0%, 50% @ +2.0%, 50% @ +6.0%)", 0.010, 0.020, 0.060, 5.0, 0.25, 3),
        ("3. Sniper 1:4 R:R (Max Risk 1.0%, 50% @ +2.0%, 50% @ +8.0%)", 0.010, 0.020, 0.080, 5.0, 0.25, 3),
        ("4. Sniper Wave Runner (Max Risk 1.0%, 50% @ +2.0%, 50% Trail Slow ST)", 0.010, 0.020, None, 5.0, 0.25, 3),
        ("5. Sniper Tight Risk 0.8% (50% @ +1.6%, 50% @ +5.0%)", 0.008, 0.016, 0.050, 5.0, 0.25, 3),
        ("6. Sniper Tight Risk 0.8% (50% @ +1.6%, 50% Trail Slow ST)", 0.008, 0.016, None, 5.0, 0.25, 3),
        ("7. Sniper High Leverage 10x (Max Risk 0.8%, 50% @ +1.6%, 50% @ +5.0%)", 0.008, 0.016, 0.050, 10.0, 0.15, 3),
    ]

    out = []
    for name, m_risk, tp1, tp2, lev, m_pct, slots in experiments:
        r = run_asymmetric_sim(recs, start_ms, end_ms, ltf_mins=15, max_risk_pct=m_risk, tp1_pct=tp1, tp2_pct=tp2, leverage=lev, margin_pct=m_pct, max_trades=slots)
        print(f"\n{name}")
        print(f"Trades: {r['trades']} | Win Rate: {r['wr']:.1f}% | PF: {r['pf']:.2f} | ROI: {r['roi']:+.1f}% | Max DD: {r['dd']:.1f}%")
        print(f"Moves >= 2.0%: {r['moves_2_5']} | Moves >= 4.0%: {r['moves_5']} | Max Move: +{r['max_win']:.1f}%")
        out.append({
            'Setup': name,
            'Trades': r['trades'],
            'Win Rate (%)': round(r['wr'], 1),
            'Profit Factor': round(r['pf'], 2),
            'Compounded ROI (%)': round(r['roi'], 1),
            'Max DD (%)': round(r['dd'], 1),
            'Moves >= 2.0%': r['moves_2_5'],
            'Moves >= 4.0%': r['moves_5'],
            'Max Move (%)': round(r['max_win'], 1)
        })

    df_out = pd.DataFrame(out)
    print("\n" + "="*120)
    print("HTF ASYMMETRIC SNIPER (SEPTEMBER 28-DAY BENCHMARK)")
    print("="*120)
    print(df_out.to_string(index=False))

if __name__ == '__main__':
    main()
