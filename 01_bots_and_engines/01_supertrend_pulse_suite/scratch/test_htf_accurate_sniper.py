#!/usr/bin/env python3
"""
HTF Sniper Engine: Accurate Multi-Timeframe System with Big Wave Runner
========================================================================
Key Improvements from Empirical Findings:
1. Top Gainers Momentum Discovery: Focuses only on coins with top 24h momentum.
2. Candle Close Trailing Stop: Trailing stop evaluated on candle close (avoids wick stop-outs).
3. Catastrophic Wick Stop: Hard guard at -3.5% (avoids flash crash risk).
4. Asymmetric Profit Scaling:
   - Stage 1: Lock 50% at 1.5R or +2.0% / +2.5% price gain.
   - Breakeven Ratchet: Immediate shift of SL to Entry + 0.10% (100% risk-free).
   - Stage 2: Trail remaining 50% on candle close for +5% to +20%+ big wave runners!
"""
import os
import sys
import gc
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timezone

sys.path.insert(0, '.')
import importlib
m = importlib.import_module('1min')
compute_supertrend = m.compute_supertrend
resample_ohlcv_df = m.resample_ohlcv_df

def compute_kama_er(close, er_len=14):
    s = pd.Series(close)
    change = s.diff(er_len).abs()
    vol = s.diff().abs().rolling(er_len).sum()
    er = (change / vol).replace([np.inf, -np.inf], 0.0).fillna(0.0).values
    return er

def prepare_htf_data(universe_raw, ltf_mins=15, htf_mins=60):
    dfs_by_symbol = {}
    for sym, raw_df in universe_raw.items():
        if len(raw_df) < 2880: continue
        ltf_df = resample_ohlcv_df(raw_df, ltf_mins)
        htf_df = resample_ohlcv_df(raw_df, htf_mins)
        if len(htf_df) < 40 or len(ltf_df) < 40: continue

        # HTF Supertrend
        h_h = htf_df['high'].values.astype(float)
        h_l = htf_df['low'].values.astype(float)
        h_c = htf_df['close'].values.astype(float)
        htf_fast_val, htf_fast_dir = compute_supertrend(h_h, h_l, h_c, period=21, multiplier=1.0)
        htf_slow_val, htf_slow_dir = compute_supertrend(h_h, h_l, h_c, period=14, multiplier=2.0)
        
        s_hc = pd.Series(h_c)
        htf_ema50 = s_hc.ewm(span=50, adjust=False).mean().values
        htf_ema50_slope = np.zeros(len(h_c))
        htf_ema50_slope[2:] = (htf_ema50[2:] >= htf_ema50[:-2] * 0.9998).astype(int)

        htf_bull = (h_c > htf_fast_val) & (h_c > htf_slow_val) & (h_c > htf_ema50) & (htf_ema50_slope == 1)
        htf_bear = (h_c < htf_fast_val) & (h_c < htf_slow_val) & (h_c < htf_ema50) & (htf_ema50_slope == 0)
        htf_state = np.where(htf_bull, 1, np.where(htf_bear, -1, 0))

        htf_df['htf_state'] = htf_state
        htf_df['dt'] = pd.to_datetime(htf_df['timestamp'], unit='ms', utc=True)
        htf_df.set_index('dt', inplace=True)

        # Zero-lookahead shift by 1 HTF bar
        ltf_df['dt'] = pd.to_datetime(ltf_df['timestamp'], unit='ms', utc=True)
        ltf_df.set_index('dt', inplace=True)
        htf_shifted = htf_df[['htf_state']].shift(1)
        joined = ltf_df.join(htf_shifted).ffill().dropna().reset_index(drop=True)

        l_h = joined['high'].values.astype(float)
        l_l = joined['low'].values.astype(float)
        l_c = joined['close'].values.astype(float)
        l_v = joined['volume'].values.astype(float) if 'volume' in joined.columns else np.zeros(len(joined))

        st_fast_val, st_fast_dir = compute_supertrend(l_h, l_l, l_c, period=21, multiplier=1.0)
        st_slow_val, st_slow_dir = compute_supertrend(l_h, l_l, l_c, period=14, multiplier=2.0)

        s_lc = pd.Series(l_c)
        ltf_ema21 = s_lc.ewm(span=21, adjust=False).mean().values
        ltf_er = compute_kama_er(l_c, er_len=14)

        bars_24h = int(1440 / ltf_mins)
        chg_24h = s_lc.pct_change(periods=bars_24h).values * 100.0
        turnover_bar = l_c * l_v
        to_24h = pd.Series(turnover_bar).rolling(window=bars_24h, min_periods=bars_24h).sum().values

        joined['ltf_st_fast'] = st_fast_val
        joined['ltf_st_fast_dir'] = st_fast_dir
        joined['ltf_st_slow'] = st_slow_val
        joined['ltf_st_slow_dir'] = st_slow_dir
        joined['ltf_ema21'] = ltf_ema21
        joined['ltf_er'] = ltf_er
        joined['chg_24h'] = np.nan_to_num(chg_24h, nan=0.0)
        joined['to_24h'] = np.nan_to_num(to_24h, nan=0.0)

        htf_st_arr = joined['htf_state'].values
        joined['long_ready'] = (htf_st_arr == 1) & (st_fast_dir == 1) & (st_slow_dir == 1) & (ltf_er >= 0.12)
        joined['short_ready'] = (htf_st_arr == -1) & (st_fast_dir == -1) & (st_slow_dir == -1) & (ltf_er >= 0.12)

        dfs_by_symbol[sym] = joined

    return dfs_by_symbol

def simulate_sniper(dfs_by_symbol, ltf_mins=15, tp_mode='split', tp1_pct=0.020, tp2_target=0.060, tp_mult=1.5, leverage=5.0, margin_pct=0.20, max_trades=3, direction='both'):
    symbol_records = {
        sym: {int(r['timestamp']): r for r in df.to_dict('records')}
        for sym, df in dfs_by_symbol.items()
    }
    all_timestamps = sorted(list(set.union(*[set(recs.keys()) for recs in symbol_records.values()])))

    initial_equity = 100.0
    current_balance = initial_equity
    active_positions = {}
    pending_orders = {}
    executed_trades = []

    maker_fee_rate = 0.0002
    taker_fee_rate = 0.00055
    normal_slippage = 0.0002
    sl_slippage = 0.0005
    funding_rate_8h = 0.0001
    bars_per_8h = int(480 / ltf_mins)
    min_margin = 5.0 / leverage
    max_notional = 1000.0

    current_candidates = []
    last_poll_ts = None

    for ts in all_timestamps:
        # 1. PIT Discovery every 15 mins (Top Gainers by 24h momentum)
        minute_of_day = (ts // (60 * 1000)) % (24 * 60)
        if (minute_of_day % 15 == 0) or last_poll_ts is None:
            last_poll_ts = ts
            candidates = []
            for sym, recs in symbol_records.items():
                if ts not in recs: continue
                r = recs[ts]
                to24 = float(r.get('to_24h', 0.0))
                chg24 = float(r.get('chg_24h', 0.0))
                if to24 >= 1_000_000.0:
                    candidates.append((sym, chg24, to24))

            candidates.sort(key=lambda x: x[1], reverse=True)
            current_candidates = [x[0] for x in candidates[:10]]

        # 2. Check Exits on Active Positions
        for sym in list(active_positions.keys()):
            pos = active_positions[sym]
            sym_dict = symbol_records.get(sym)
            if sym_dict is None or ts not in sym_dict: continue
            row = sym_dict[ts]

            o_price = float(row['open'])
            c_price = float(row['close'])
            h_price = float(row['high'])
            l_price = float(row['low'])
            htf_st = int(row['htf_state'])
            ltf_slow_val = float(row['ltf_st_slow'])

            pos['bars_held'] += 1
            ep = pos['entry_price']
            side = pos['direction']
            cat_sl = pos['catastrophic_sl']

            exit_price = None
            exit_reason = None
            exit_slip = normal_slippage

            # Check Stage 1 TP
            if tp_mode == 'rr' and pos.get('tp_price') is not None:
                if side == 'LONG' and h_price >= pos['tp_price']:
                    exit_price = pos['tp_price'] * (1.0 - normal_slippage)
                    exit_reason = f'Take Profit (1:{tp_mult}R)'
                elif side == 'SHORT' and l_price <= pos['tp_price']:
                    exit_price = pos['tp_price'] * (1.0 + normal_slippage)
                    exit_reason = f'Take Profit (1:{tp_mult}R)'

            elif tp_mode == 'fixed' and pos.get('tp_price') is not None:
                if side == 'LONG' and h_price >= pos['tp_price']:
                    exit_price = pos['tp_price'] * (1.0 - normal_slippage)
                    exit_reason = f'Fixed TP (+{tp1_pct*100:.1f}%)'
                elif side == 'SHORT' and l_price <= pos['tp_price']:
                    exit_price = pos['tp_price'] * (1.0 + normal_slippage)
                    exit_reason = f'Fixed TP (+{tp1_pct*100:.1f}%)'

            elif tp_mode == 'split':
                if not pos['tp1_hit']:
                    tp1_target = ep * (1.0 + tp1_pct) if side == 'LONG' else ep * (1.0 - tp1_pct)
                    if (side == 'LONG' and h_price >= tp1_target) or (side == 'SHORT' and l_price <= tp1_target):
                        pos['tp1_hit'] = True
                        pnl_leg1 = (tp1_target - ep) * (pos['orig_qty'] * 0.5) if side == 'LONG' else (ep - tp1_target) * (pos['orig_qty'] * 0.5)
                        fees_leg1 = (tp1_target * pos['orig_qty'] * 0.5 * taker_fee_rate) + (ep * pos['orig_qty'] * 0.5 * maker_fee_rate)
                        net_leg1 = pnl_leg1 - fees_leg1
                        current_balance += net_leg1
                        pos['pnl_accum'] += net_leg1
                        pos['qty'] = pos['orig_qty'] * 0.5
                        # Ratchet SL to Breakeven (+0.1% locks win)
                        pos['sl_price'] = ep * (1.0 + 0.001) if side == 'LONG' else ep * (1.0 - 0.001)

                if pos['tp1_hit']:
                    # Stage 2 Runner check: target +6% or trail slow ST on candle close
                    if tp2_target is not None:
                        tp2_p = ep * (1.0 + tp2_target) if side == 'LONG' else ep * (1.0 - tp2_target)
                        if (side == 'LONG' and h_price >= tp2_p) or (side == 'SHORT' and l_price <= tp2_p):
                            exit_price = tp2_p
                            exit_reason = f'Stage 2 Big Target (+{tp2_target*100:.1f}%)'

                    if exit_price is None:
                        # Breakeven or Slow ST Close
                        if side == 'LONG':
                            sl_ref = max(pos['sl_price'], ltf_slow_val)
                            if c_price < sl_ref or l_price <= pos['sl_price']:
                                exit_price = min(c_price, sl_ref) * (1.0 - normal_slippage)
                                exit_reason = 'Stage 2 Runner Trailing Exit'
                        else:
                            sl_ref = min(pos['sl_price'], ltf_slow_val)
                            if c_price > sl_ref or h_price >= pos['sl_price']:
                                exit_price = max(c_price, sl_ref) * (1.0 + normal_slippage)
                                exit_reason = 'Stage 2 Runner Trailing Exit'

            # Stop Loss Check (if not exited)
            if exit_price is None:
                if side == 'LONG':
                    if l_price <= cat_sl:
                        exit_slip = sl_slippage
                        exit_price = min(o_price, cat_sl) * (1.0 - sl_slippage)
                        exit_reason = 'Catastrophic Stop (-3.5%)'
                    elif not pos.get('tp1_hit', False) and c_price < ltf_slow_val:
                        exit_price = c_price * (1.0 - normal_slippage)
                        exit_reason = 'LTF Slow ST Close Exit'
                else:
                    if h_price >= cat_sl:
                        exit_slip = sl_slippage
                        exit_price = max(o_price, cat_sl) * (1.0 + sl_slippage)
                        exit_reason = 'Catastrophic Stop (-3.5%)'
                    elif not pos.get('tp1_hit', False) and c_price > ltf_slow_val:
                        exit_price = c_price * (1.0 + normal_slippage)
                        exit_reason = 'LTF Slow ST Close Exit'

            if exit_price is not None:
                # Settle remaining qty
                qty_rem = pos['qty']
                if side == 'LONG':
                    gross = (exit_price - ep) * qty_rem
                else:
                    gross = (ep - exit_price) * qty_rem

                fees = (exit_price * qty_rem * taker_fee_rate)
                if not pos.get('tp1_hit', False):
                    fees += (ep * pos['orig_qty'] * maker_fee_rate)
                slip_cost = exit_price * qty_rem * exit_slip
                funding = (ep * qty_rem) * (int(pos['bars_held'] / bars_per_8h) * funding_rate_8h)
                net_rem = gross - fees - slip_cost - funding
                total_pnl = pos['pnl_accum'] + net_rem
                current_balance += net_rem

                if side == 'LONG':
                    move_pct = (exit_price - ep) / ep * 100.0 if not pos.get('tp1_hit', False) else (tp1_pct*50 + ((exit_price - ep)/ep * 50))
                else:
                    move_pct = (ep - exit_price) / ep * 100.0 if not pos.get('tp1_hit', False) else (tp1_pct*50 + ((ep - exit_price)/ep * 50))

                executed_trades.append({
                    'symbol': sym,
                    'direction': side,
                    'entry_price': ep,
                    'exit_price': exit_price,
                    'net_pnl': total_pnl,
                    'pct_gain': move_pct,
                    'bars_held': pos['bars_held'],
                    'reason': exit_reason
                })
                del active_positions[sym]

        # 3. Check Pending Limit Order Fills
        for sym in list(pending_orders.keys()):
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
                cat_sl = fill_price * (1.0 - 0.035) if side == 'LONG' else fill_price * (1.0 + 0.035)
                
                tp_price = None
                if tp_mode == 'rr':
                    st_slow_val = float(row['ltf_st_slow'])
                    risk_dist = abs(fill_price - st_slow_val)
                    if risk_dist > 0:
                        tp_price = fill_price + (risk_dist * tp_mult) if side == 'LONG' else fill_price - (risk_dist * tp_mult)
                elif tp_mode == 'fixed':
                    tp_price = fill_price * (1.0 + tp1_pct) if side == 'LONG' else fill_price * (1.0 - tp1_pct)

                active_positions[sym] = {
                    'symbol': sym,
                    'direction': side,
                    'entry_price': fill_price,
                    'orig_qty': qty,
                    'qty': qty,
                    'order_notional': order_notional,
                    'catastrophic_sl': cat_sl,
                    'tp_price': tp_price,
                    'sl_price': float(row['ltf_st_slow']),
                    'tp1_hit': False,
                    'pnl_accum': 0.0,
                    'bars_held': 0
                }
                del pending_orders[sym]

        # 4. Order Placement
        total_committed = len(active_positions) + len(pending_orders)
        for target_sym in current_candidates:
            if total_committed >= max_trades: break
            if target_sym in active_positions: continue

            sym_dict = symbol_records.get(target_sym)
            if sym_dict is None or ts not in sym_dict: continue
            row = sym_dict[ts]

            long_ready = bool(row['long_ready'])
            short_ready = bool(row['short_ready'])
            st_fast_val = float(row['ltf_st_fast'])

            desired_side = None
            if direction in ['both', 'long'] and long_ready:
                desired_side = 'LONG'
            elif direction in ['both', 'short'] and short_ready:
                desired_side = 'SHORT'

            if desired_side is None:
                if target_sym in pending_orders:
                    del pending_orders[target_sym]
                continue

            margin_locked = min(max(min_margin, current_balance * margin_pct), current_balance * 0.90)
            order_notional = min(margin_locked * leverage, max_notional)
            if order_notional < 5.0: continue

            pending_orders[target_sym] = {
                'symbol': target_sym,
                'direction': desired_side,
                'limit_price': st_fast_val,
                'order_notional': order_notional
            }
            total_committed += 1

    if not executed_trades:
        return {'trades': 0, 'wr': 0.0, 'pf': 0.0, 'roi': 0.0, 'dd': 0.0, 'moves_2_5': 0, 'moves_5': 0, 'max_win': 0.0}

    wins = [t for t in executed_trades if t['net_pnl'] > 0]
    losses = [t for t in executed_trades if t['net_pnl'] <= 0]
    wr = len(wins) / len(executed_trades) * 100.0
    gw = sum(t['net_pnl'] for t in wins)
    gl = abs(sum(t['net_pnl'] for t in losses))
    pf = gw / gl if gl > 0 else 999.0

    moves_2_5 = len([t for t in executed_trades if t['pct_gain'] >= 2.0])
    moves_5 = len([t for t in executed_trades if t['pct_gain'] >= 4.5])
    max_win = max([t['pct_gain'] for t in executed_trades])

    curve = [initial_equity]
    curr = initial_equity
    for t in executed_trades:
        curr += t['net_pnl']
        curve.append(curr)
    pk = curve[0]
    max_dd = 0.0
    for b in curve:
        if b > pk: pk = b
        dd = (pk - b) / pk * 100.0
        if dd > max_dd: max_dd = dd

    roi = (current_balance - initial_equity) / initial_equity * 100.0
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
    cache_path = 'data_cache/pit_universe_1m_2026-06-01_113d_30syms.pkl'
    print(f"Loading {cache_path}...")
    with open(cache_path, 'rb') as f:
        pkg = pickle.load(f)
    universe_raw = pkg['data']

    dfs_by_symbol = prepare_htf_data(universe_raw, ltf_mins=15, htf_mins=60)
    del universe_raw, pkg
    gc.collect()

    print("\nEvaluating HTF Sniper Setups on 113-Day Continuous Benchmark:")
    experiments = [
        # (name, tp_mode, tp1_pct, tp2_target, tp_mult, lev, m_pct, slots, dir)
        ("1. Sniper R:R 1:1.5 (Dynamic Volatility, Long Only)", 'rr', None, None, 1.5, 5.0, 0.20, 3, 'long'),
        ("2. Sniper R:R 1:1.5 (Dynamic Volatility, Both)", 'rr', None, None, 1.5, 5.0, 0.20, 3, 'both'),
        ("3. Sniper R:R 1:2.0 (Bigger Move Target, Both)", 'rr', None, None, 2.0, 5.0, 0.20, 3, 'both'),
        ("4. Sniper Fixed +2.5% Target (Both)", 'fixed', 0.025, None, None, 5.0, 0.20, 3, 'both'),
        ("5. Sniper Split: 50% @ +2.0% + BE + 50% @ +6.0% (Both)", 'split', 0.020, 0.060, None, 5.0, 0.20, 3, 'both'),
        ("6. Sniper Split: 50% @ +2.5% + BE + 50% @ +8.0% (Both)", 'split', 0.025, 0.080, None, 5.0, 0.20, 3, 'both'),
        ("7. Sniper Split: 50% @ +2.0% + BE + 50% Trail Runner (Both)", 'split', 0.020, None, None, 5.0, 0.20, 3, 'both'),
        ("8. Sniper High Lev Split: 50% @ +2.0% + BE + 50% @ +6.0% (10x, Both)", 'split', 0.020, 0.060, None, 10.0, 0.15, 3, 'both'),
    ]

    out = []
    for name, mode, tp1, tp2, rr, lev, m_pct, slots, d in experiments:
        r = simulate_sniper(dfs_by_symbol, ltf_mins=15, tp_mode=mode, tp1_pct=tp1, tp2_target=tp2, tp_mult=rr, leverage=lev, margin_pct=m_pct, max_trades=slots, direction=d)
        print(f"\n{name}")
        print(f"Trades: {r['trades']} | Win Rate: {r['wr']:.1f}% | PF: {r['pf']:.2f} | ROI: {r['roi']:+.1f}% | Max DD: {r['dd']:.1f}%")
        print(f"Moves >= 2.0%: {r['moves_2_5']} | Moves >= 4.5%: {r['moves_5']} | Max Move: +{r['max_win']:.1f}%")
        out.append({
            'Setup': name,
            'Trades': r['trades'],
            'Win Rate (%)': round(r['wr'], 1),
            'Profit Factor': round(r['pf'], 2),
            'ROI (%)': round(r['roi'], 1),
            'Max DD (%)': round(r['dd'], 1),
            'Moves >= 2.0%': r['moves_2_5'],
            'Moves >= 4.5%': r['moves_5'],
            'Max Move (%)': round(r['max_win'], 1)
        })

    df_out = pd.DataFrame(out)
    print("\n" + "="*120)
    print("HTF ACCURATE SNIPER 113-DAY RESULTS")
    print("="*120)
    print(df_out.to_string(index=False))

if __name__ == '__main__':
    main()
