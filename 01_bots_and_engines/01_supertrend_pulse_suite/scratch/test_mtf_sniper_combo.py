#!/usr/bin/env python3
"""
MTF Triple Timeframe Sniper:
Timeframes:
- Macro Gate: 1h Trend (1h Supertrend + 1h EMA 50 Slope)
- Intermediate Gate: 15m Supertrend (Ensures medium-term trend wave)
- Execution: 1m or 5m Limit Pullback (Pristine precision maker fill at value support)

Targets:
- 50% at Stage 1 TP (+1.0% or +1.5%) -> Ratchets SL to Breakeven (+0.10%)
- 50% Runner targeting +3.5%, +5.0%, +8.0% or trailing 15m Slow Supertrend!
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
compute_supertrend = one_min.compute_supertrend
resample_ohlcv_df = one_min.resample_ohlcv_df
calculate_scalping_metrics = one_min.calculate_scalping_metrics

def build_triple_tf_data(raw_data):
    print("Building Triple Timeframe Data (1m Execution, 15m Trend, 1h Macro)...")
    dfs_by_sym = {}
    for sym, df_1m in raw_data.items():
        if len(df_1m) < 2880: continue

        # 1. 1h Macro
        df_1h = resample_ohlcv_df(df_1m, 60)
        h_h = df_1h['high'].values.astype(float)
        h_l = df_1h['low'].values.astype(float)
        h_c = df_1h['close'].values.astype(float)
        st_1h_val, st_1h_dir = compute_supertrend(h_h, h_l, h_c, period=10, multiplier=3.0)
        ema50_1h = pd.Series(h_c).ewm(span=50, adjust=False).mean().values
        ema50_1h_slope = np.zeros(len(h_c))
        ema50_1h_slope[2:] = (ema50_1h[2:] >= ema50_1h[:-2] * 0.9998).astype(int)

        df_1h['macro_dir'] = st_1h_dir
        df_1h['macro_ema50'] = ema50_1h
        df_1h['macro_slope'] = ema50_1h_slope
        df_1h['dt'] = pd.to_datetime(df_1h['timestamp'], unit='ms', utc=True)
        df_1h.set_index('dt', inplace=True)
        df_1h_shifted = df_1h[['macro_dir', 'macro_ema50', 'macro_slope']].shift(1)

        # 2. 15m Intermediate
        df_15m = resample_ohlcv_df(df_1m, 15)
        m_h = df_15m['high'].values.astype(float)
        m_l = df_15m['low'].values.astype(float)
        m_c = df_15m['close'].values.astype(float)
        st_15m_val, st_15m_dir = compute_supertrend(m_h, m_l, m_c, period=14, multiplier=2.5)
        df_15m['med_dir'] = st_15m_dir
        df_15m['med_st'] = st_15m_val
        df_15m['dt'] = pd.to_datetime(df_15m['timestamp'], unit='ms', utc=True)
        df_15m.set_index('dt', inplace=True)
        df_15m_shifted = df_15m[['med_dir', 'med_st']].shift(1)

        # 3. 1m LTF Execution
        df_1m_work = df_1m.copy()
        l_h = df_1m_work['high'].values.astype(float)
        l_l = df_1m_work['low'].values.astype(float)
        l_c = df_1m_work['close'].values.astype(float)
        l_v = df_1m_work['volume'].values.astype(float) if 'volume' in df_1m_work.columns else np.zeros(len(df_1m_work))

        st_fast_val, st_fast_dir = compute_supertrend(l_h, l_l, l_c, period=21, multiplier=1.0)
        st_slow_val, st_slow_dir = compute_supertrend(l_h, l_l, l_c, period=14, multiplier=2.0)
        ema21 = pd.Series(l_c).ewm(span=21, adjust=False).mean().values

        # Rolling 24h metrics
        s_c = pd.Series(l_c)
        chg_24h = s_c.pct_change(1440).values * 100.0
        to_24h = (s_c * pd.Series(l_v)).rolling(1440, min_periods=1440).sum().values

        df_1m_work['ltf_st_fast'] = st_fast_val
        df_1m_work['ltf_st_fast_dir'] = st_fast_dir
        df_1m_work['ltf_st_slow'] = st_slow_val
        df_1m_work['ltf_st_slow_dir'] = st_slow_dir
        df_1m_work['ltf_ema21'] = ema21
        df_1m_work['chg_24h'] = np.nan_to_num(chg_24h, nan=0.0)
        df_1m_work['to_24h'] = np.nan_to_num(to_24h, nan=0.0)

        df_1m_work['dt'] = pd.to_datetime(df_1m_work['timestamp'], unit='ms', utc=True)
        df_1m_work.set_index('dt', inplace=True)

        joined = df_1m_work.join(df_1h_shifted).join(df_15m_shifted).ffill().dropna().reset_index(drop=True)

        # Sniper Signal Alignment:
        # Long: 1h Macro Bull + 15m Med Bull + 1m Fast Bull + 1m Slow Bull + Price >= EMA21
        j_c = joined['close'].values
        j_m_dir = joined['macro_dir'].values
        j_m_slope = joined['macro_slope'].values
        j_med_dir = joined['med_dir'].values
        j_fast_dir = joined['ltf_st_fast_dir'].values
        j_slow_dir = joined['ltf_st_slow_dir'].values

        joined['long_ready'] = (j_m_dir == 1) & (j_m_slope == 1) & (j_med_dir == 1) & (j_fast_dir == 1) & (j_slow_dir == 1) & (j_c >= joined['ltf_ema21'].values)
        joined['short_ready'] = (j_m_dir == -1) & (j_m_slope == 0) & (j_med_dir == -1) & (j_fast_dir == -1) & (j_slow_dir == -1) & (j_c <= joined['ltf_ema21'].values)

        dfs_by_sym[sym] = joined

    return dfs_by_sym

def run_triple_sim(recs, start_ms, end_ms, tp1_pct=0.010, tp2_pct=0.030, leverage=10.0, margin_pct=0.15, max_trades=3):
    all_timestamps = sorted(list(set.union(*[set(r.keys()) for r in recs.values()])))

    maker_fee = 0.0002
    taker_fee = 0.00055
    normal_slip = 0.0002
    sl_slip = 0.0005
    funding_rate_8h = 0.0001
    bars_per_8h = 480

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

            # Stage 2 Runner
            if pos['tp1_hit']:
                if tp2_pct is not None:
                    target2 = ep * (1.0 + tp2_pct) if side == 'LONG' else ep * (1.0 - tp2_pct)
                    if (side == 'LONG' and h >= target2) or (side == 'SHORT' and l <= target2):
                        exit_price = target2
                        exit_reason = f"Stage 2 TP (+{tp2_pct*100:.1f}%)"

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
                        exit_reason = "Catastrophic SL (-2.5%)"
                    elif c < st_slow:
                        exit_price = c * (1.0 - normal_slip)
                        exit_reason = "1m ST Slow Invalidation"
                else:
                    if h >= pos['cat_sl']:
                        exit_slip = sl_slip
                        exit_price = max(o, pos['cat_sl']) * (1.0 + sl_slip)
                        exit_reason = "Catastrophic SL (-2.5%)"
                    elif c > st_slow:
                        exit_price = c * (1.0 + normal_slip)
                        exit_reason = "1m ST Slow Invalidation"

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
                cat_sl = limit_p * 0.975 if side == 'LONG' else limit_p * 1.025
                active_pos[s] = {
                    'symbol': s,
                    'direction': side,
                    'entry_price': limit_p,
                    'orig_qty': qty,
                    'qty': qty,
                    'cat_sl': cat_sl,
                    'tp1_hit': False,
                    'pnl_accum': 0.0,
                    'bars_held': 0
                }
                del pending_orders[s]

        # Orders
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
            if long_ready:
                risk = (st_fast - st_slow) / st_fast
                if 0.003 <= risk <= 0.012:
                    desired_side = 'LONG'
            elif short_ready:
                risk = (st_slow - st_fast) / st_fast
                if 0.003 <= risk <= 0.012:
                    desired_side = 'SHORT'

            if desired_side:
                margin = min(capital * margin_pct, capital * 0.90)
                notional = margin * leverage
                if notional >= 5.0:
                    pending_orders[s] = {
                        'symbol': s,
                        'side': desired_side,
                        'limit_p': st_fast,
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
    moves_5 = len([t for t in executed_trades if t['pct_gain'] >= 3.0])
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

    dfs = build_triple_tf_data(raw_data)
    recs = {s: {int(r['timestamp']): r for r in df.to_dict('records')} for s, df in dfs.items()}

    start_ms = int(datetime(2026, 9, 1, tzinfo=timezone.utc).timestamp() * 1000)
    end_ms = int(datetime(2026, 9, 28, tzinfo=timezone.utc).timestamp() * 1000)

    print("\nEvaluating Triple TF Sniper Architecture (1h Macro + 15m Trend + 1m Limit Pullback):")
    experiments = [
        ("1. Sniper Split: 50% @ +1.0% + BE + 50% @ +3.0% (10x, 15% margin)", 0.010, 0.030, 10.0, 0.15, 3),
        ("2. Sniper Split: 50% @ +1.0% + BE + 50% @ +4.0% (10x, 15% margin)", 0.010, 0.040, 10.0, 0.15, 3),
        ("3. Sniper Split: 50% @ +1.0% + BE + 50% Trail Runner (10x, 15% margin)", 0.010, None, 10.0, 0.15, 3),
        ("4. Sniper Split: 50% @ +1.2% + BE + 50% @ +3.5% (10x, 15% margin)", 0.012, 0.035, 10.0, 0.15, 3),
        ("5. Sniper Split: 50% @ +1.5% + BE + 50% @ +5.0% (10x, 15% margin)", 0.015, 0.050, 10.0, 0.15, 3),
        ("6. Sniper Conservative: 50% @ +1.0% + BE + 50% @ +3.0% (5x, 25% margin)", 0.010, 0.030, 5.0, 0.25, 3),
    ]

    out = []
    for name, tp1, tp2, lev, m_pct, slots in experiments:
        r = run_triple_sim(recs, start_ms, end_ms, tp1_pct=tp1, tp2_pct=tp2, leverage=lev, margin_pct=m_pct, max_trades=slots)
        print(f"\n{name}")
        print(f"Trades: {r['trades']} | Win Rate: {r['wr']:.1f}% | PF: {r['pf']:.2f} | ROI: {r['roi']:+.1f}% | Max DD: {r['dd']:.1f}%")
        print(f"Moves >= 2.0%: {r['moves_2_5']} | Moves >= 3.0%: {r['moves_5']} | Max Move: +{r['max_win']:.1f}%")
        out.append({
            'Setup': name,
            'Trades': r['trades'],
            'Win Rate (%)': round(r['wr'], 1),
            'Profit Factor': round(r['pf'], 2),
            'Compounded ROI (%)': round(r['roi'], 1),
            'Max DD (%)': round(r['dd'], 1),
            'Moves >= 2.0%': r['moves_2_5'],
            'Moves >= 3.0%': r['moves_5'],
            'Max Move (%)': round(r['max_win'], 1)
        })

    df_out = pd.DataFrame(out)
    print("\n" + "="*120)
    print("TRIPLE TIMEFRAME SNIPER RESULTS (SEPTEMBER 28-DAY BENCHMARK)")
    print("="*120)
    print(df_out.to_string(index=False))

if __name__ == '__main__':
    main()
