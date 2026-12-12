#!/usr/bin/env python3
"""
scratch/test_90d_top_gainer_single_trade.py
===========================================
90-Day (3-Month) Portfolio Backtest:
- Single Concurrent Position: Exactly 1 trade at a time!
- Universe: Top 24h Gainer(s) only (point-in-time rolling 24h return).
- Strategy: BigBeluga Two-Pole Oscillator + Volumatic VIDYA.
  - Long: Two-Pole < -0.5 cross AND VIDYA Green AND Volume Delta > +20%
  - Short: Two-Pole > +0.5 cross AND VIDYA Red AND Volume Delta < -20%
- Stop Loss: Two-Pole line plotted level
- Target: 1.5 R:R (benchmark), also evaluating 1.0 R:R, 2.0 R:R, and Scale-out
- Timeframes tested: 15m, 5m, 1m
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from indicators_bigbeluga import two_pole_oscillator, volumatic_vidya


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


def load_90d_data(tf_mins: int = 15):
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

        # 24h rolling return
        ret_24h = pd.Series(c).pct_change(periods=bars_24h).values * 100.0

        # Indicators
        tp_df = two_pole_oscillator(df, length=15)
        vv_df = volumatic_vidya(df, vidya_length=34, vidya_momentum=20, band_distance=2.0)

        processed[sym] = {
            'df': df,
            'ts': ts,
            'open': o,
            'high': h,
            'low': l,
            'close': c,
            'ret_24h': ret_24h,
            'buy_sig': tp_df['buy_signal_strict'].values,
            'sell_sig': tp_df['sell_signal_strict'].values,
            'buy_line': tp_df['buy_line'].values,
            'sell_line': tp_df['sell_line'].values,
            'is_trend_up': vv_df['is_trend_up'].values,
            'delta_vol': vv_df['delta_volume_pct'].values,
        }

    return processed, bars_24h


def run_single_trade_simulation(
    processed_data,
    bars_24h,
    top_n_rank: int = 1, # 1 = Only #1 top gainer, 3 = Top 3 gainers
    direction_mode: str = 'BOTH', # 'BOTH', 'LONG_ONLY', 'SHORT_ONLY'
    rr_ratio: float = 1.5,
    lag_bars: int = 1, # 1 = next bar open, 2 = 2-candle lag
    taker_fee: float = 0.00055,
    slippage: float = 0.0003,
    min_delta: float = 20.0
):
    symbols = list(processed_data.keys())
    # Master chronological timeline: union of all timestamps across symbols
    all_ts = set()
    for s in symbols:
        all_ts.update(processed_data[s]['ts'])
    master_ts = sorted(list(all_ts))
    
    # Map each symbol timestamp to row index
    ts_indices = {}
    for s in symbols:
        s_ts = processed_data[s]['ts']
        ts_indices[s] = {t: idx for idx, t in enumerate(s_ts)}

    # Track portfolio state
    in_trade = False
    active_sym = None
    entry_price = 0.0
    entry_bar_idx = 0
    entry_ts = 0
    trade_side = None
    sl_price = 0.0
    tp_price = 0.0
    trade_history = []

    # Iterate through chronological timestamps
    warmup = bars_24h + 60
    for t_step in range(warmup, len(master_ts) - 2):
        cur_ts = master_ts[t_step]

        # 1. If in a trade, check exit for the active trade
        if in_trade:
            s_data = processed_data[active_sym]
            idx = ts_indices[active_sym].get(cur_ts)
            if idx is not None:
                bars_held = idx - entry_bar_idx
                cur_h = s_data['high'][idx]
                cur_l = s_data['low'][idx]
                cur_c = s_data['close'][idx]

                hit_tp = (cur_h >= tp_price) if trade_side == 'LONG' else (cur_l <= tp_price)
                hit_sl = (cur_l <= sl_price) if trade_side == 'LONG' else (cur_h >= sl_price)
                timeout = bars_held >= 48

                if hit_tp or hit_sl or timeout:
                    exit_p = tp_price if hit_tp else (sl_price if hit_sl else cur_c)
                    raw_ret = (exit_p - entry_price) / entry_price if trade_side == 'LONG' else (entry_price - exit_p) / entry_price
                    net_ret = raw_ret - (2 * taker_fee) - (2 * slippage)
                    reason = 'TP' if hit_tp else ('SL' if hit_sl else 'Timeout')

                    trade_history.append({
                        'symbol': active_sym,
                        'side': trade_side,
                        'entry_time': entry_ts,
                        'exit_time': cur_ts,
                        'entry_price': entry_price,
                        'exit_price': exit_p,
                        'reason': reason,
                        'net_ret_pct': net_ret * 100.0,
                        'bars_held': bars_held
                    })
                    in_trade = False
                    active_sym = None
            continue

        # 2. If NOT in trade: Rank all symbols by 24h return at this bar
        gains = []
        for s in symbols:
            idx = ts_indices[s].get(cur_ts)
            if idx is not None:
                g = processed_data[s]['ret_24h'][idx]
                if not np.isnan(g):
                    gains.append((s, g, idx))

        if not gains:
            continue

        # Sort descending by 24h return
        gains.sort(key=lambda x: x[1], reverse=True)
        top_candidates = gains[:top_n_rank]

        # 3. Check for BigBeluga signals on the top candidates
        for sym_cand, gain_cand, idx_cand in top_candidates:
            s_data = processed_data[sym_cand]

            buy_signal = s_data['buy_sig'][idx_cand] and s_data['is_trend_up'][idx_cand] and (s_data['delta_vol'][idx_cand] >= min_delta)
            sell_signal = s_data['sell_sig'][idx_cand] and (not s_data['is_trend_up'][idx_cand]) and (s_data['delta_vol'][idx_cand] <= -min_delta)

            if direction_mode == 'LONG_ONLY':
                sell_signal = False
            elif direction_mode == 'SHORT_ONLY':
                buy_signal = False

            if buy_signal or sell_signal:
                exec_t_idx = t_step + lag_bars
                if exec_t_idx >= len(master_ts):
                    break
                exec_ts = master_ts[exec_t_idx]
                exec_idx = ts_indices[sym_cand].get(exec_ts)
                if exec_idx is None:
                    break

                in_trade = True
                active_sym = sym_cand
                trade_side = 'LONG' if buy_signal else 'SHORT'
                entry_bar_idx = exec_idx
                entry_ts = exec_ts
                entry_price = s_data['open'][exec_idx]

                if trade_side == 'LONG':
                    sl_raw = s_data['buy_line'][idx_cand]
                    sl_price = max(sl_raw, entry_price * 0.965)
                    sl_price = min(sl_price, entry_price * 0.997)
                    risk = entry_price - sl_price
                    tp_price = entry_price + rr_ratio * risk
                else:
                    sl_raw = s_data['sell_line'][idx_cand]
                    sl_price = min(sl_raw, entry_price * 1.035)
                    sl_price = max(sl_price, entry_price * 1.003)
                    risk = sl_price - entry_price
                    tp_price = entry_price - rr_ratio * risk

                # Exactly 1 trade entered, break candidate loop
                break

    return pd.DataFrame(trade_history)


def run_all_90d_tests():
    print("================================================================================")
    print("90-DAY (3-MONTH) TEST: 1 TRADE AT A TIME ON 24H TOP GAINER")
    print("================================================================================")

    # 1. 15-Minute Horizon (Primary)
    print("\n[Loading 15m 90-Day Data across 30 symbols...]")
    p_15m, b24_15m = load_90d_data(tf_mins=15)
    print(f"Loaded {len(p_15m)} symbols on 15m.")

    experiments = [
        # (Top N, Direction, RR, Lag, Label)
        (1, 'BOTH', 1.5, 1, "Top 1 Gainer | Both Sides | 1.5 R:R | Immediate"),
        (1, 'BOTH', 1.5, 2, "Top 1 Gainer | Both Sides | 1.5 R:R | 2-Candle Lag"),
        (1, 'LONG_ONLY', 1.5, 1, "Top 1 Gainer | Long-Only  | 1.5 R:R | Immediate"),
        (1, 'LONG_ONLY', 1.5, 2, "Top 1 Gainer | Long-Only  | 1.5 R:R | 2-Candle Lag"),
        (1, 'LONG_ONLY', 1.0, 2, "Top 1 Gainer | Long-Only  | 1.0 R:R | 2-Candle Lag"),
        (1, 'LONG_ONLY', 2.0, 2, "Top 1 Gainer | Long-Only  | 2.0 R:R | 2-Candle Lag"),
        (3, 'BOTH', 1.5, 2, "Top 3 Gainers| Both Sides | 1.5 R:R | 2-Candle Lag"),
        (3, 'LONG_ONLY', 1.5, 2, "Top 3 Gainers| Long-Only  | 1.5 R:R | 2-Candle Lag"),
        (3, 'LONG_ONLY', 2.0, 2, "Top 3 Gainers| Long-Only  | 2.0 R:R | 2-Candle Lag"),
        (5, 'LONG_ONLY', 1.5, 2, "Top 5 Gainers| Long-Only  | 1.5 R:R | 2-Candle Lag"),
    ]

    print("\n--- 15-MINUTE 90-DAY RESULTS ---")
    results_15m = []
    for top_n, side, rr, lag, label in experiments:
        df_tr = run_single_trade_simulation(p_15m, b24_15m, top_n_rank=top_n, direction_mode=side, rr_ratio=rr, lag_bars=lag)
        if len(df_tr) > 0:
            wins = df_tr[df_tr['net_ret_pct'] > 0]
            losses = df_tr[df_tr['net_ret_pct'] <= 0]
            wr = len(wins) / len(df_tr) * 100.0
            gross_w = wins['net_ret_pct'].sum()
            gross_l = abs(losses['net_ret_pct'].sum())
            pf = gross_w / gross_l if gross_l > 0 else np.nan
            tot_pnl = df_tr['net_ret_pct'].sum()
            avg_pnl = df_tr['net_ret_pct'].mean()
            
            # Max DD
            cum = df_tr['net_ret_pct'].cumsum()
            dd = (cum.cummax() - cum).max()

            print(f"{label:<50} | Trades={len(df_tr):>3} | WR={wr:>5.1f}% | PF={pf:>4.2f} | Total={tot_pnl:>+6.1f}% | Avg={avg_pnl:>+5.2f}% | MaxDD={dd:>5.1f}%")
            results_15m.append({
                'tf': '15m', 'label': label, 'trades': len(df_tr), 'wr': wr, 'pf': pf, 'total_pnl': tot_pnl, 'avg_pnl': avg_pnl, 'max_dd': dd
            })
        else:
            print(f"{label:<50} | NO TRADES GENERATED")

    # 2. 5-Minute Horizon
    print("\n[Loading 5m 90-Day Data across 30 symbols...]")
    p_5m, b24_5m = load_90d_data(tf_mins=5)
    print(f"Loaded {len(p_5m)} symbols on 5m.")
    print("\n--- 5-MINUTE 90-DAY RESULTS ---")
    for top_n, side, rr, lag, label in [
        (1, 'LONG_ONLY', 1.5, 2, "5m Top 1 Gainer | Long-Only | 1.5 R:R | 2-Candle Lag"),
        (3, 'LONG_ONLY', 1.5, 2, "5m Top 3 Gainers| Long-Only | 1.5 R:R | 2-Candle Lag"),
        (3, 'LONG_ONLY', 2.0, 2, "5m Top 3 Gainers| Long-Only | 2.0 R:R | 2-Candle Lag")
    ]:
        df_tr = run_single_trade_simulation(p_5m, b24_5m, top_n_rank=top_n, direction_mode=side, rr_ratio=rr, lag_bars=lag)
        if len(df_tr) > 0:
            wins = df_tr[df_tr['net_ret_pct'] > 0]
            losses = df_tr[df_tr['net_ret_pct'] <= 0]
            wr = len(wins) / len(df_tr) * 100.0
            gross_w = wins['net_ret_pct'].sum()
            gross_l = abs(losses['net_ret_pct'].sum())
            pf = gross_w / gross_l if gross_l > 0 else np.nan
            tot_pnl = df_tr['net_ret_pct'].sum()
            avg_pnl = df_tr['net_ret_pct'].mean()
            cum = df_tr['net_ret_pct'].cumsum()
            dd = (cum.cummax() - cum).max()
            print(f"{label:<50} | Trades={len(df_tr):>3} | WR={wr:>5.1f}% | PF={pf:>4.2f} | Total={tot_pnl:>+6.1f}% | Avg={avg_pnl:>+5.2f}% | MaxDD={dd:>5.1f}%")

    # Save summary
    df_out = pd.DataFrame(results_15m)
    df_out.to_csv('backtest_results/90d_top_gainer_single_trade_summary.csv', index=False)
    print("\nSaved summary to: backtest_results/90d_top_gainer_single_trade_summary.csv")


if __name__ == '__main__':
    run_all_90d_tests()
