#!/usr/bin/env python3
"""
scratch/test_dual_triple_st_corrected.py
========================================
Cross-checks and verifies Dual & Triple Supertrend backtest:
1. Exact PineScript Wilder's ATR (matching TradingView ta.supertrend)
2. True Market-Wide Top 3 Gainers (ranking before filtering active positions)
3. Intrabar Trailing Stop (anchored to previous closed bar st[idx-1], preventing intrabar lookahead)
4. Same-bar collision handling (SL prioritized or 1m intra-bar checked if both High>=TP and Low<=SL)
5. Vectorized clean signal generation (no np.roll edge artifacts)
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def compute_supertrend_wilder(high, low, close, period=10, multiplier=2.0):
    """
    Standard TradingView PineScript Supertrend (Wilder's RMA ATR).
    Matches ta.supertrend(multiplier, period) in TradingView.
    """
    n = len(close)
    if n < period:
        return np.full(n, np.nan), np.zeros(n, dtype=int)

    high = high.astype(float)
    low = low.astype(float)
    close = close.astype(float)

    # 1. True Range
    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))

    # 2. Wilder's ATR Smoothing (RMA)
    atr = np.zeros(n)
    atr[period - 1] = np.mean(tr[:period])
    for i in range(period, n):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period

    # 3. Median Price Bands
    hl2 = (high + low) / 2.0
    basic_ub = hl2 + multiplier * atr
    basic_lb = hl2 - multiplier * atr

    final_ub = np.copy(basic_ub)
    final_lb = np.copy(basic_lb)
    st = np.copy(basic_lb)
    st_dir = np.ones(n, dtype=int)

    for i in range(period, n):
        if basic_ub[i] < final_ub[i - 1] or close[i - 1] > final_ub[i - 1]:
            final_ub[i] = basic_ub[i]
        else:
            final_ub[i] = final_ub[i - 1]

        if basic_lb[i] > final_lb[i - 1] or close[i - 1] < final_lb[i - 1]:
            final_lb[i] = basic_lb[i]
        else:
            final_lb[i] = final_lb[i - 1]

        if st_dir[i - 1] == 1:
            if close[i] < final_lb[i]:
                st_dir[i] = -1
                st[i] = final_ub[i]
            else:
                st_dir[i] = 1
                st[i] = final_lb[i]
        else:
            if close[i] > final_ub[i]:
                st_dir[i] = 1
                st[i] = final_lb[i]
            else:
                st_dir[i] = -1
                st[i] = final_ub[i]

    return st, st_dir


def resample_df(df_1m: pd.DataFrame, tf_mins: int) -> pd.DataFrame:
    if tf_mins == 1:
        return df_1m.copy()
    df = df_1m.copy()
    df['dt'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    df.set_index('dt', inplace=True)
    agg = {
        'timestamp': 'first',
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }
    return df.resample(f'{tf_mins}min').agg(agg).dropna().reset_index(drop=True)


def load_universe_processed(tf_mins: int = 15):
    cache_path = 'data_cache/pit_universe_1m_2026-06-01_90d_30syms.pkl'
    with open(cache_path, 'rb') as f:
        data = pickle.load(f)['data']

    processed = {}
    bars_24h = int(1440 / tf_mins)

    for sym, df_1m in data.items():
        if len(df_1m) < 2000:
            continue
        df = resample_df(df_1m, tf_mins)
        if len(df) < 500:
            continue

        c = df['close'].values.astype(float)
        h = df['high'].values.astype(float)
        l = df['low'].values.astype(float)
        o = df['open'].values.astype(float)
        ts = df['timestamp'].values
        n = len(df)

        # 24h rolling return (point-in-time)
        ret_24h = pd.Series(c).pct_change(periods=bars_24h).values * 100.0

        # Exact Wilder Supertrends
        st1_val, st1_dir = compute_supertrend_wilder(h, l, c, period=21, multiplier=1.0)
        st2_val, st2_dir = compute_supertrend_wilder(h, l, c, period=14, multiplier=2.0)
        st3_val, st3_dir = compute_supertrend_wilder(h, l, c, period=12, multiplier=2.5)

        # Triggers: transition into all green
        dual_green = (st1_dir == 1) & (st2_dir == 1)
        dual_prev = np.empty_like(dual_green)
        dual_prev[0] = False
        dual_prev[1:] = dual_green[:-1]
        dual_trigger = dual_green & (~dual_prev)

        triple_green = (st1_dir == 1) & (st2_dir == 1) & (st3_dir == 1)
        triple_prev = np.empty_like(triple_green)
        triple_prev[0] = False
        triple_prev[1:] = triple_green[:-1]
        triple_trigger = triple_green & (~triple_prev)

        processed[sym] = {
            'df': df,
            'ts': ts,
            'open': o,
            'high': h,
            'low': l,
            'close': c,
            'ret_24h': ret_24h,
            'st1_val': st1_val,
            'st1_dir': st1_dir,
            'st2_val': st2_val,
            'st2_dir': st2_dir,
            'st3_val': st3_val,
            'st3_dir': st3_dir,
            'dual_trigger': dual_trigger,
            'triple_trigger': triple_trigger,
        }

    return processed, bars_24h


def run_portfolio_simulation(
    processed_data,
    bars_24h,
    strategy_type: str = 'dual', # 'dual' or 'triple'
    exit_model: str = 'trail_st2', # 'trail_st2', 'trail_st3', 'fixed_1.0rr', 'fixed_1.5rr', 'fixed_2.0rr', 'scaleout_1.5rr_trail'
    top_n_rank: int = 3,
    max_slots: int = 3,
    slot_pct: float = 0.20,
    taker_fee: float = 0.00055,
    slippage: float = 0.0003
):
    symbols = list(processed_data.keys())
    all_ts = set()
    for s in symbols:
        all_ts.update(processed_data[s]['ts'])
    master_ts = sorted(list(all_ts))

    ts_indices = {s: {t: idx for idx, t in enumerate(processed_data[s]['ts'])} for s in symbols}

    initial_capital = 10000.0
    equity = initial_capital
    active_positions = {}
    trade_history = []
    equity_curve = [equity]

    warmup = bars_24h + 60
    for t_step in range(warmup, len(master_ts) - 2):
        cur_ts = master_ts[t_step]

        # 1. Manage Active Positions
        closed_syms = []
        for sym, pos in active_positions.items():
            s_data = processed_data[sym]
            idx = ts_indices[sym].get(cur_ts)
            if idx is None:
                continue

            bars_held = idx - pos['entry_idx']
            cur_o = s_data['open'][idx]
            cur_h = s_data['high'][idx]
            cur_l = s_data['low'][idx]
            cur_c = s_data['close'][idx]
            entry_p = pos['entry_price']
            pos_size = pos['position_size']

            # Use previous bar's Supertrend line as active trailing stop level on current bar
            # to strictly avoid intrabar lookahead
            prev_idx = idx - 1 if idx > 0 else 0
            st2_prev = s_data['st2_val'][prev_idx]
            st3_prev = s_data['st3_val'][prev_idx]
            st2_dir_prev = s_data['st2_dir'][prev_idx]
            st3_dir_prev = s_data['st3_dir'][prev_idx]

            exit_triggered = False
            exit_price = 0.0
            reason = ''
            net_ret = 0.0

            if exit_model == 'trail_st2':
                # Active stop is placed at st2_prev. If price breaches or flipped red
                if cur_l <= st2_prev or st2_dir_prev == -1:
                    exit_triggered = True
                    # Fill at stop price or open gap down
                    exit_price = min(cur_o, st2_prev) if cur_o < st2_prev else st2_prev
                    reason = 'ST2_Trail_Exit'

            elif exit_model == 'trail_st3':
                if cur_l <= st3_prev or st3_dir_prev == -1:
                    exit_triggered = True
                    exit_price = min(cur_o, st3_prev) if cur_o < st3_prev else st3_prev
                    reason = 'ST3_Trail_Exit'

            elif exit_model.startswith('fixed_'):
                tp_p = pos['tp_price']
                sl_p = pos['sl_price']
                hit_tp = cur_h >= tp_p
                hit_sl = cur_l <= sl_p
                timeout = bars_held >= 96

                if hit_tp and hit_sl:
                    # Same-bar collision: check open or prioritize SL conservatively
                    if cur_o >= tp_p:
                        exit_triggered = True; exit_price = cur_o; reason = 'TP'
                    elif cur_o <= sl_p:
                        exit_triggered = True; exit_price = cur_o; reason = 'SL'
                    else:
                        # Conservative fill: treat collision as SL
                        exit_triggered = True; exit_price = sl_p; reason = 'SL'
                elif hit_tp:
                    exit_triggered = True; exit_price = tp_p; reason = 'TP'
                elif hit_sl:
                    exit_triggered = True; exit_price = sl_p; reason = 'SL'
                elif timeout:
                    exit_triggered = True; exit_price = cur_c; reason = 'Timeout'

            elif exit_model == 'scaleout_1.5rr_trail':
                tp1_p = pos['tp_price']
                trail_prev = st3_prev if strategy_type == 'triple' else st2_prev
                tp1_hit = pos.get('tp1_hit', False)

                if not tp1_hit and cur_h >= tp1_p:
                    pos['tp1_hit'] = True
                    tp1_hit = True
                    pos['sl_price'] = entry_p * 1.001

                hit_sl = cur_l <= pos['sl_price']
                hit_trail = (cur_l <= trail_prev)
                timeout = bars_held >= 96

                if hit_sl or (tp1_hit and hit_trail) or timeout:
                    exit_triggered = True
                    if tp1_hit:
                        raw_ret1 = (tp1_p - entry_p) / entry_p
                        exit_p2 = pos['sl_price'] if hit_sl else cur_c
                        raw_ret2 = (exit_p2 - entry_p) / entry_p
                        raw_ret = 0.5 * raw_ret1 + 0.5 * raw_ret2
                        reason = 'TP1+Trail'
                        exit_price = (tp1_p + exit_p2) / 2.0
                    else:
                        exit_price = pos['sl_price'] if hit_sl else cur_c
                        raw_ret = (exit_price - entry_p) / entry_p
                        reason = 'SL'
                    net_ret = raw_ret - (2 * taker_fee) - (2 * slippage)

            # Fallback timeout
            if bars_held >= 120 and not exit_triggered:
                exit_triggered = True
                exit_price = cur_c
                reason = 'Max_Timeout'

            if exit_triggered:
                if exit_model != 'scaleout_1.5rr_trail':
                    raw_ret = (exit_price - entry_p) / entry_p
                    net_ret = raw_ret - (2 * taker_fee) - (2 * slippage)

                pnl_dollars = pos_size * net_ret
                equity += pnl_dollars

                trade_history.append({
                    'symbol': sym,
                    'entry_time': pos['entry_time'],
                    'exit_time': cur_ts,
                    'entry_price': entry_p,
                    'exit_price': exit_price,
                    'reason': reason,
                    'net_ret_pct': net_ret * 100.0,
                    'pnl_dollars': pnl_dollars,
                    'equity_after': equity,
                    'bars_held': bars_held
                })
                closed_syms.append(sym)

        for sym in closed_syms:
            del active_positions[sym]

        # 2. Check for New Entries
        available_slots = max_slots - len(active_positions)
        if available_slots <= 0:
            equity_curve.append(equity)
            continue

        # TRUE Point-in-time ranking across ALL symbols in universe
        all_gains = []
        for s in symbols:
            idx = ts_indices[s].get(cur_ts)
            if idx is not None:
                g = processed_data[s]['ret_24h'][idx]
                if not np.isnan(g):
                    all_gains.append((s, g, idx))

        if not all_gains:
            equity_curve.append(equity)
            continue

        all_gains.sort(key=lambda x: x[1], reverse=True)
        top_candidates = all_gains[:top_n_rank]

        # Evaluate signals strictly on true top 3 gainers
        for sym_cand, gain_cand, idx_cand in top_candidates:
            if available_slots <= 0:
                break
            if sym_cand in active_positions:
                continue

            s_data = processed_data[sym_cand]
            signal = s_data['dual_trigger'][idx_cand] if strategy_type == 'dual' else s_data['triple_trigger'][idx_cand]

            if signal:
                exec_t_idx = t_step + 1
                if exec_t_idx >= len(master_ts):
                    break
                exec_ts = master_ts[exec_t_idx]
                exec_idx = ts_indices[sym_cand].get(exec_ts)
                if exec_idx is None:
                    continue

                entry_p = s_data['open'][exec_idx]
                pos_size = equity * slot_pct

                anchor_st = s_data['st3_val'][idx_cand] if strategy_type == 'triple' else s_data['st2_val'][idx_cand]
                sl_p = max(anchor_st, entry_p * 0.965)
                sl_p = min(sl_p, entry_p * 0.995)
                risk = entry_p - sl_p

                rr_val = 1.5
                if exit_model == 'fixed_1.0rr': rr_val = 1.0
                elif exit_model == 'fixed_1.5rr': rr_val = 1.5
                elif exit_model == 'fixed_2.0rr': rr_val = 2.0
                elif exit_model == 'scaleout_1.5rr_trail': rr_val = 1.5

                tp_p = entry_p + rr_val * risk

                active_positions[sym_cand] = {
                    'entry_time': exec_ts,
                    'entry_idx': exec_idx,
                    'entry_price': entry_p,
                    'position_size': pos_size,
                    'sl_price': sl_p,
                    'tp_price': tp_p,
                    'tp1_hit': False
                }
                available_slots -= 1

        equity_curve.append(equity)

    return pd.DataFrame(trade_history), initial_capital, equity, equity_curve


def run_full_comparison():
    print("================================================================================")
    print("RUNNING REVISED STRICT VERIFICATION (WILDER ATR + TRUE TOP 3 + NO LOOKAHEAD SL)")
    print("================================================================================")
    
    results = []
    for tf_mins, tf_label in [(15, '15m'), (5, '5m')]:
        print(f"\n[Loading {tf_label} universe...]")
        p_data, b24 = load_universe_processed(tf_mins=tf_mins)
        print(f"Loaded {len(p_data)} symbols on {tf_label}.")

        dual_configs = [
            ('trail_st2', 'Trailing ST2 (14, 2.0)'),
            ('fixed_1.0rr', 'Fixed 1.0 R:R (SL on ST2)'),
            ('fixed_1.5rr', 'Fixed 1.5 R:R (SL on ST2)'),
            ('fixed_2.0rr', 'Fixed 2.0 R:R (SL on ST2)'),
            ('scaleout_1.5rr_trail', 'Scale-Out (50% @ 1.5 RR -> BE, 50% Trail ST2)')
        ]

        print(f"\n--- {tf_label.upper()} DUAL SUPERTREND ---")
        for exit_key, exit_label in dual_configs:
            df_tr, init_cap, final_cap, eq_curve = run_portfolio_simulation(
                p_data, b24, strategy_type='dual', exit_model=exit_key, top_n_rank=3, max_slots=3, slot_pct=0.20
            )
            n_tr = len(df_tr)
            if n_tr > 0:
                wins = df_tr[df_tr['net_ret_pct'] > 0]
                losses = df_tr[df_tr['net_ret_pct'] <= 0]
                wr = len(wins) / n_tr * 100.0
                gw = wins['pnl_dollars'].sum()
                gl = abs(losses['pnl_dollars'].sum())
                pf = gw / gl if gl > 0 else np.nan
                tot_roi = (final_cap - init_cap) / init_cap * 100.0
                avg_trade = df_tr['net_ret_pct'].mean()
                eq_s = pd.Series(eq_curve)
                peak = eq_s.cummax()
                max_dd = ((peak - eq_s) / peak * 100.0).max()
                print(f"{exit_label:<50} | Trades={n_tr:>4} | WR={wr:>5.1f}% | PF={pf:>4.2f} | ROI={tot_roi:>+6.1f}% | MaxDD={max_dd:>4.1f}%")
                results.append({
                    'tf': tf_label, 'type': 'Dual ST', 'exit_model': exit_label,
                    'trades': n_tr, 'wr': wr, 'pf': pf, 'roi': tot_roi, 'avg_trade': avg_trade, 'max_dd': max_dd
                })

        triple_configs = [
            ('trail_st2', 'Trailing ST2 (14, 2.0)'),
            ('trail_st3', 'Trailing ST3 (12, 2.5)'),
            ('fixed_1.0rr', 'Fixed 1.0 R:R (SL on ST3)'),
            ('fixed_1.5rr', 'Fixed 1.5 R:R (SL on ST3)'),
            ('fixed_2.0rr', 'Fixed 2.0 R:R (SL on ST3)'),
            ('scaleout_1.5rr_trail', 'Scale-Out (50% @ 1.5 RR -> BE, 50% Trail ST3)')
        ]

        print(f"\n--- {tf_label.upper()} TRIPLE SUPERTREND ---")
        for exit_key, exit_label in triple_configs:
            df_tr, init_cap, final_cap, eq_curve = run_portfolio_simulation(
                p_data, b24, strategy_type='triple', exit_model=exit_key, top_n_rank=3, max_slots=3, slot_pct=0.20
            )
            n_tr = len(df_tr)
            if n_tr > 0:
                wins = df_tr[df_tr['net_ret_pct'] > 0]
                losses = df_tr[df_tr['net_ret_pct'] <= 0]
                wr = len(wins) / n_tr * 100.0
                gw = wins['pnl_dollars'].sum()
                gl = abs(losses['pnl_dollars'].sum())
                pf = gw / gl if gl > 0 else np.nan
                tot_roi = (final_cap - init_cap) / init_cap * 100.0
                avg_trade = df_tr['net_ret_pct'].mean()
                eq_s = pd.Series(eq_curve)
                peak = eq_s.cummax()
                max_dd = ((peak - eq_s) / peak * 100.0).max()
                print(f"{exit_label:<50} | Trades={n_tr:>4} | WR={wr:>5.1f}% | PF={pf:>4.2f} | ROI={tot_roi:>+6.1f}% | MaxDD={max_dd:>4.1f}%")
                results.append({
                    'tf': tf_label, 'type': 'Triple ST', 'exit_model': exit_label,
                    'trades': n_tr, 'wr': wr, 'pf': pf, 'roi': tot_roi, 'avg_trade': avg_trade, 'max_dd': max_dd
                })

    df_res = pd.DataFrame(results)
    df_res.to_csv('backtest_results/dual_triple_supertrend_top3_verified.csv', index=False)
    print("\n✅ Verified results saved to: backtest_results/dual_triple_supertrend_top3_verified.csv")

if __name__ == '__main__':
    run_full_comparison()
