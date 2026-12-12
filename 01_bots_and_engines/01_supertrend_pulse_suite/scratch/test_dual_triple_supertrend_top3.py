#!/usr/bin/env python3
"""
scratch/test_dual_triple_supertrend_top3.py
===========================================
Backtest Dual Supertrend & Triple Supertrend on Top 3 24h Gainers:
- Timeframes: 5m and 15m
- Period: 90 Days (3 Months: June 1, 2026 – August 30, 2026)
- Universe: Top 3 Gainers (rolling 24h gain point-in-time)
- Portfolio: Max 3 slots, 20% sizing per slot
- Supertrend configurations:
  1. Dual Supertrend: Fast ST1 (21, 1.0) & Slow ST2 (14, 2.0)
  2. Triple Supertrend: ST1 (21, 1.0), ST2 (14, 2.0), ST3 (12, 2.5)
- Exit Variations:
  * Trailing 2nd ST (14, 2.0)
  * Trailing 3rd ST (12, 2.5) [Triple ST]
  * Fixed 1.0 R:R
  * Fixed 1.5 R:R
  * Fixed 2.0 R:R
  * Scale-Out: 50% at 1.5 R:R (Move SL to BE), 50% trails ST
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def compute_supertrend(high, low, close, period=10, multiplier=2.0):
    n = len(close)
    if n < period + 1:
        return np.full(n, np.nan), np.zeros(n, dtype=int)

    tr = np.maximum(high - low, np.maximum(np.abs(high - np.roll(close, 1)), np.abs(low - np.roll(close, 1))))
    tr[0] = high[0] - low[0]
    atr = pd.Series(tr).rolling(period, min_periods=period).mean().values
    hl2 = (high + low) / 2.0

    up_band = hl2 - (multiplier * atr)
    dn_band = hl2 + (multiplier * atr)
    st = np.zeros(n)
    direction = np.ones(n, dtype=int)

    for i in range(period, n):
        if close[i - 1] > st[i - 1]:
            direction[i] = 1 if close[i] >= up_band[i] else -1
        else:
            direction[i] = -1 if close[i] <= dn_band[i] else 1

        if direction[i] == 1:
            st[i] = max(up_band[i], st[i - 1]) if direction[i - 1] == 1 else up_band[i]
        else:
            st[i] = min(dn_band[i], st[i - 1]) if direction[i - 1] == -1 else dn_band[i]

    return st, direction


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
    res = df.resample(f'{tf_mins}min').agg(agg).dropna().reset_index(drop=True)
    return res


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

        # 24h rolling return
        ret_24h = pd.Series(c).pct_change(periods=bars_24h).values * 100.0

        # ST1: (21, 1.0)
        st1_val, st1_dir = compute_supertrend(h, l, c, period=21, multiplier=1.0)
        # ST2: (14, 2.0)
        st2_val, st2_dir = compute_supertrend(h, l, c, period=14, multiplier=2.0)
        # ST3: (12, 2.5)
        st3_val, st3_dir = compute_supertrend(h, l, c, period=12, multiplier=2.5)

        # Dual ST Trigger:
        # Long entry when both are green, triggered on the bar where alignment becomes complete
        dual_green = (st1_dir == 1) & (st2_dir == 1)
        dual_trigger = dual_green & (~np.roll(dual_green, 1))
        dual_trigger[0] = False

        # Triple ST Trigger:
        triple_green = (st1_dir == 1) & (st2_dir == 1) & (st3_dir == 1)
        triple_trigger = triple_green & (~np.roll(triple_green, 1))
        triple_trigger[0] = False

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

    ts_indices = {}
    for s in symbols:
        s_ts = processed_data[s]['ts']
        ts_indices[s] = {t: idx for idx, t in enumerate(s_ts)}

    # Portfolio state
    initial_capital = 10000.0
    equity = initial_capital
    active_positions = {} # {sym: pos_dict}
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
            cur_h = s_data['high'][idx]
            cur_l = s_data['low'][idx]
            cur_c = s_data['close'][idx]
            entry_p = pos['entry_price']
            pos_size = pos['position_size']

            st2_v = s_data['st2_val'][idx]
            st3_v = s_data['st3_val'][idx]
            st2_d = s_data['st2_dir'][idx]
            st3_d = s_data['st3_dir'][idx]

            exit_triggered = False
            exit_price = 0.0
            reason = ''
            net_ret = 0.0

            if exit_model == 'trail_st2':
                # Update trailing stop along ST2
                # Exit when candle breaks below ST2 or ST2 flips red
                if cur_l <= st2_v or st2_d == -1:
                    exit_triggered = True
                    exit_price = min(cur_c, st2_v)
                    reason = 'ST2_Trail_Exit'

            elif exit_model == 'trail_st3':
                # Exit when candle breaks below ST3 or ST3 flips red
                if cur_l <= st3_v or st3_d == -1:
                    exit_triggered = True
                    exit_price = min(cur_c, st3_v)
                    reason = 'ST3_Trail_Exit'

            elif exit_model.startswith('fixed_'):
                # Fixed R:R based on initial ST stop
                tp_p = pos['tp_price']
                sl_p = pos['sl_price']
                hit_tp = cur_h >= tp_p
                hit_sl = cur_l <= sl_p
                timeout = bars_held >= 96 # 24h on 15m, 8h on 5m

                if hit_tp or hit_sl or timeout:
                    exit_triggered = True
                    if hit_tp:
                        exit_price = tp_p
                        reason = 'TP'
                    elif hit_sl:
                        exit_price = sl_p
                        reason = 'SL'
                    else:
                        exit_price = cur_c
                        reason = 'Timeout'

            elif exit_model == 'scaleout_1.5rr_trail':
                # 50% at 1.5 R:R -> Move SL to BE, remaining 50% trails ST2
                tp1_p = pos['tp_price']
                sl_p = pos['sl_price']
                tp1_hit = pos.get('tp1_hit', False)

                if not tp1_hit and cur_h >= tp1_p:
                    pos['tp1_hit'] = True
                    tp1_hit = True
                    # Move SL to Breakeven (+0.1% for fees)
                    pos['sl_price'] = entry_p * 1.001

                trail_v = st3_v if strategy_type == 'triple' else st2_v
                trail_d = st3_d if strategy_type == 'triple' else st2_d
                hit_sl = cur_l <= pos['sl_price']
                hit_trail = cur_l <= trail_v or trail_d == -1

                if hit_sl or (tp1_hit and hit_trail) or (bars_held >= 96):
                    exit_triggered = True
                    if tp1_hit:
                        raw_ret1 = (tp1_p - entry_p) / entry_p
                        raw_ret2 = (cur_c - entry_p) / entry_p
                        raw_ret = 0.5 * raw_ret1 + 0.5 * raw_ret2
                        reason = 'TP1+Trail'
                    else:
                        exit_price = pos['sl_price'] if hit_sl else cur_c
                        raw_ret = (exit_price - entry_p) / entry_p
                        reason = 'SL'
                    net_ret = raw_ret - (2 * taker_fee) - (2 * slippage)

            # Max timeout fallback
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

        # 2. Check for New Entries if slots are available
        available_slots = max_slots - len(active_positions)
        if available_slots <= 0:
            equity_curve.append(equity)
            continue

        # Point-in-time ranking of 24h gain
        gains = []
        for s in symbols:
            # Cannot enter if already holding this symbol
            if s in active_positions:
                continue
            idx = ts_indices[s].get(cur_ts)
            if idx is not None:
                g = processed_data[s]['ret_24h'][idx]
                if not np.isnan(g):
                    gains.append((s, g, idx))

        if not gains:
            equity_curve.append(equity)
            continue

        gains.sort(key=lambda x: x[1], reverse=True)
        top_candidates = gains[:top_n_rank]

        # Check signals on top candidates
        for sym_cand, gain_cand, idx_cand in top_candidates:
            if available_slots <= 0:
                break
            s_data = processed_data[sym_cand]

            signal = s_data['dual_trigger'][idx_cand] if strategy_type == 'dual' else s_data['triple_trigger'][idx_cand]

            if signal:
                # Enter next bar open
                exec_t_idx = t_step + 1
                if exec_t_idx >= len(master_ts):
                    break
                exec_ts = master_ts[exec_t_idx]
                exec_idx = ts_indices[sym_cand].get(exec_ts)
                if exec_idx is None:
                    continue

                entry_p = s_data['open'][exec_idx]
                pos_size = equity * slot_pct

                # Determine initial Stop Loss & Take Profit
                # For dual: anchor to ST2 (14, 2.0)
                # For triple: anchor to ST3 (12, 2.5) or ST2
                anchor_st = s_data['st3_val'][idx_cand] if strategy_type == 'triple' else s_data['st2_val'][idx_cand]
                sl_p = max(anchor_st, entry_p * 0.965) # max 3.5% risk
                sl_p = min(sl_p, entry_p * 0.995)     # min 0.5% risk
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


def run_full_suite():
    print("================================================================================")
    print("DUAL & TRIPLE SUPERTREND BACKTEST ON 24H TOP 3 GAINERS (3 SLOTS, 20% SIZING)")
    print("90-DAY (3-MONTH) TEST: JUNE 1, 2026 – AUGUST 30, 2026")
    print("================================================================================")

    results = []

    for tf_mins, tf_label in [(15, '15m'), (5, '5m')]:
        print(f"\n[Loading {tf_label} universe...]")
        p_data, b24 = load_universe_processed(tf_mins=tf_mins)
        print(f"Loaded {len(p_data)} symbols on {tf_label}.")

        # Dual Supertrend Exits
        dual_configs = [
            ('trail_st2', 'Trailing ST2 (14, 2.0)'),
            ('fixed_1.0rr', 'Fixed 1.0 R:R (SL on ST2)'),
            ('fixed_1.5rr', 'Fixed 1.5 R:R (SL on ST2) [Benchmark]'),
            ('fixed_2.0rr', 'Fixed 2.0 R:R (SL on ST2)'),
            ('scaleout_1.5rr_trail', 'Scale-Out (50% @ 1.5 RR -> BE, 50% Trail ST2)')
        ]

        print(f"\n--- {tf_label.upper()} DUAL SUPERTREND (21, 1.0 & 14, 2.0) ---")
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

                # Portfolio Max Drawdown
                eq_s = pd.Series(eq_curve)
                peak = eq_s.cummax()
                dd = (peak - eq_s) / peak * 100.0
                max_dd = dd.max()

                results.append({
                    'tf': tf_label, 'type': 'Dual ST (21,1 & 14,2)', 'exit_model': exit_label,
                    'trades': n_tr, 'wr': wr, 'pf': pf, 'roi': tot_roi, 'avg_trade': avg_trade, 'max_dd': max_dd
                })
                print(f"{exit_label:<50} | Trades={n_tr:>4} | WR={wr:>5.1f}% | PF={pf:>4.2f} | Port ROI={tot_roi:>+6.1f}% | Avg Trade={avg_trade:>+5.2f}% | MaxDD={max_dd:>4.1f}%")

        # Triple Supertrend Exits
        triple_configs = [
            ('trail_st2', 'Trailing ST2 (14, 2.0)'),
            ('trail_st3', 'Trailing ST3 (12, 2.5)'),
            ('fixed_1.0rr', 'Fixed 1.0 R:R (SL on ST3)'),
            ('fixed_1.5rr', 'Fixed 1.5 R:R (SL on ST3)'),
            ('fixed_2.0rr', 'Fixed 2.0 R:R (SL on ST3)'),
            ('scaleout_1.5rr_trail', 'Scale-Out (50% @ 1.5 RR -> BE, 50% Trail ST3)')
        ]

        print(f"\n--- {tf_label.upper()} TRIPLE SUPERTREND (21, 1.0 & 14, 2.0 & 12, 2.5) ---")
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
                dd = (peak - eq_s) / peak * 100.0
                max_dd = dd.max()

                results.append({
                    'tf': tf_label, 'type': 'Triple ST (21,1 & 14,2 & 12,2.5)', 'exit_model': exit_label,
                    'trades': n_tr, 'wr': wr, 'pf': pf, 'roi': tot_roi, 'avg_trade': avg_trade, 'max_dd': max_dd
                })
                print(f"{exit_label:<50} | Trades={n_tr:>4} | WR={wr:>5.1f}% | PF={pf:>4.2f} | Port ROI={tot_roi:>+6.1f}% | Avg Trade={avg_trade:>+5.2f}% | MaxDD={max_dd:>4.1f}%")

    df_res = pd.DataFrame(results)
    df_res.to_csv('backtest_results/dual_triple_supertrend_top3_90d.csv', index=False)
    print("\n✅ Successfully saved full results to: backtest_results/dual_triple_supertrend_top3_90d.csv")


if __name__ == '__main__':
    run_full_suite()
