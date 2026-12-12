#!/usr/bin/env python3
"""
Test HTF Sniper with BOTH Long & Short on the 113-Day Dataset:
- Long Candidates: Selected from top positive gainers when 1h Macro is Bullish
- Short Candidates: Selected from top negative gainers (losers) when 1h Macro is Bearish
"""
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timezone
import sys
sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')
import importlib
one_min = importlib.import_module('1min')
compute_all_indicators_mtf = one_min.compute_all_indicators_mtf

cache_113d = 'data_cache/pit_universe_1m_2026-06-01_113d_30syms.pkl'
with open(cache_113d, 'rb') as f:
    pkg = pickle.load(f)
raw_113d = pkg['data']

dfs_113d = {}
for s, df in raw_113d.items():
    if len(df) >= 2880:
        p = compute_all_indicators_mtf(df.copy(), 15, 60)
        if p is not None: dfs_113d[s] = p

recs_113d = {s: {int(r['timestamp']): r for r in df.to_dict('records')} for s, df in dfs_113d.items()}

def run_both_sim(recs, start_ms, end_ms, max_risk_pct=0.010, tp1_pct=0.020, tp2_pct=0.060, leverage=5.0, margin_pct=0.25, max_trades=3):
    all_timestamps = sorted(list(set.union(*[set(r.keys()) for r in recs.values()])))

    maker_fee = 0.0002
    taker_fee = 0.00055
    normal_slip = 0.0002
    sl_slip = 0.0005
    funding_rate_8h = 0.0001
    bars_per_8h = 32

    capital = 100.0
    active_pos = {}
    pending_orders = {}
    executed_trades = []

    current_long_cands = []
    current_short_cands = []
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
            current_long_cands = [x[0] for x in candidates[:5]]
            current_short_cands = [x[0] for x in candidates[-5:]]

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
        # Check Longs
        for s in current_long_cands:
            if total_comm >= max_trades: break
            if s in active_pos: continue
            r_dict = recs.get(s)
            if r_dict is None or ts not in r_dict: continue
            row = r_dict[ts]
            if not bool(row['long_ready']): continue

            st_fast = float(row['ltf_st_fast'])
            st_slow = float(row['ltf_st_slow'])
            risk = (st_fast - st_slow) / st_fast
            if 0.004 <= risk <= max_risk_pct:
                margin = min(capital * margin_pct, capital * 0.90)
                notional = margin * leverage
                if notional >= 5.0:
                    pending_orders[s] = {'symbol': s, 'side': 'LONG', 'limit_p': st_fast, 'sl_p': st_slow, 'notional': notional}
                    total_comm += 1

        # Check Shorts
        for s in current_short_cands:
            if total_comm >= max_trades: break
            if s in active_pos: continue
            r_dict = recs.get(s)
            if r_dict is None or ts not in r_dict: continue
            row = r_dict[ts]
            if not bool(row['short_ready']): continue

            st_fast = float(row['ltf_st_fast'])
            st_slow = float(row['ltf_st_slow'])
            risk = (st_slow - st_fast) / st_fast
            if 0.004 <= risk <= max_risk_pct:
                margin = min(capital * margin_pct, capital * 0.90)
                notional = margin * leverage
                if notional >= 5.0:
                    pending_orders[s] = {'symbol': s, 'side': 'SHORT', 'limit_p': st_fast, 'sl_p': st_slow, 'notional': notional}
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

start_ms = int(datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp() * 1000)
end_ms = int(datetime(2026, 9, 24, tzinfo=timezone.utc).timestamp() * 1000)

print("\nEvaluating Both Directions on 113-Day Dataset:")
experiments = [
    ("1. Both: 50% @ +2.0%, 50% @ +6.0% (Risk 1.0%, 5x)", 0.010, 0.020, 0.060, 5.0, 0.25, 3),
    ("2. Both: 50% @ +2.0%, 50% Trail Runner (Risk 1.0%, 5x)", 0.010, 0.020, None, 5.0, 0.25, 3),
    ("3. Both: 50% @ +2.5%, 50% @ +8.0% (Risk 1.0%, 5x)", 0.010, 0.025, 0.080, 5.0, 0.25, 3),
]

for name, m_risk, tp1, tp2, lev, m_pct, slots in experiments:
    r = run_both_sim(recs_113d, start_ms, end_ms, max_risk_pct=m_risk, tp1_pct=tp1, tp2_pct=tp2, leverage=lev, margin_pct=m_pct, max_trades=slots)
    print(f"\n{name}")
    print(f"Trades: {r['trades']} | Win Rate: {r['wr']:.1f}% | PF: {r['pf']:.2f} | ROI: {r['roi']:+.1f}% | Max DD: {r['dd']:.1f}%")
    print(f"Moves >= 2.0%: {r['moves_2_5']} | Moves >= 4.0%: {r['moves_5']} | Max Move: +{r['max_win']:.1f}%")
