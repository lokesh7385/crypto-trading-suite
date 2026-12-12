#!/usr/bin/env python3
"""
scratch/optimize_bigbeluga_ideas.py
===================================
Testing custom ideas and enhancements to make BigBeluga Two-Pole + VIDYA profitable:

Ideas tested:
1. Long-Only vs Both Sides (in crypto bull/consolidation regime)
2. Higher Volume Delta filter (>20% vs >35% vs >50%)
3. Trend Alignment with HTF (Price > EMA 50)
4. Dynamic Two-Pole line SL with Breakeven Trailing after 1.0 R:R
5. Fixed Asymmetric TP (+2.0%, +3.0%) with Two-Pole SL
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from indicators_bigbeluga import two_pole_oscillator, volumatic_vidya
from scratch.test_bigbeluga_two_pole_vidya import load_dataset


def run_optimizations():
    print("Testing Optimizations on 15m and 5m datasets...")
    universe_15m = load_dataset('15m')
    universe_5m = load_dataset('5m')

    taker_fee = 0.00055
    slippage = 0.0003

    def eval_strategy(universe, tf_label, side_mode='BOTH', min_delta=20.0, rr=1.5, use_ema50=False, lag_bars=1):
        trades = []
        for sym, df in universe.items():
            if len(df) < 250: continue

            tp_df = two_pole_oscillator(df, length=15)
            vv_df = volumatic_vidya(df, vidya_length=34, vidya_momentum=20, band_distance=2.0)

            c = df['close'].values.astype(float)
            h = df['high'].values.astype(float)
            l = df['low'].values.astype(float)
            o = df['open'].values.astype(float)
            n = len(df)

            ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().values if use_ema50 else None

            buy_sig = tp_df['buy_signal_strict'].values
            sell_sig = tp_df['sell_signal_strict'].values
            tp_buy_line = tp_df['buy_line'].values
            tp_sell_line = tp_df['sell_line'].values
            is_trend_up = vv_df['is_trend_up'].values
            delta_vol = vv_df['delta_volume_pct'].values

            in_trade = False
            trade_side = None
            entry_idx = 0
            entry_p = 0.0
            sl_p = 0.0
            tp_p = 0.0

            for i in range(120, n - 20):
                if in_trade:
                    bars_held = i - entry_idx
                    hit_tp = (h[i] >= tp_p) if trade_side == 'LONG' else (l[i] <= tp_p)
                    hit_sl = (l[i] <= sl_p) if trade_side == 'LONG' else (h[i] >= sl_p)
                    timeout = bars_held >= 48

                    if hit_tp or hit_sl or timeout:
                        exit_p = tp_p if hit_tp else (sl_p if hit_sl else c[i])
                        raw_ret = (exit_p - entry_p)/entry_p if trade_side == 'LONG' else (entry_p - exit_p)/entry_p
                        net_ret = raw_ret - (2*taker_fee) - (2*slippage)
                        trades.append(net_ret * 100.0)
                        in_trade = False
                else:
                    long_cond = buy_sig[i] and is_trend_up[i] and (delta_vol[i] >= min_delta)
                    short_cond = sell_sig[i] and (not is_trend_up[i]) and (delta_vol[i] <= -min_delta)

                    if use_ema50:
                        long_cond = long_cond and (c[i] > ema50[i])
                        short_cond = short_cond and (c[i] < ema50[i])

                    if side_mode == 'LONG_ONLY':
                        short_cond = False
                    elif side_mode == 'SHORT_ONLY':
                        long_cond = False

                    if long_cond or short_cond:
                        exec_idx = i + lag_bars
                        if exec_idx >= n: continue
                        in_trade = True
                        trade_side = 'LONG' if long_cond else 'SHORT'
                        entry_idx = exec_idx
                        entry_p = o[exec_idx]

                        if trade_side == 'LONG':
                            sl_p = max(tp_buy_line[i], entry_p * 0.965)
                            sl_p = min(sl_p, entry_p * 0.997)
                            risk = entry_p - sl_p
                            tp_p = entry_p + rr * risk
                        else:
                            sl_p = min(tp_sell_line[i], entry_p * 1.035)
                            sl_p = max(sl_p, entry_p * 1.003)
                            risk = sl_p - entry_p
                            tp_p = entry_p - rr * risk

        if len(trades) == 0:
            return None
        trades = np.array(trades)
        wins = trades[trades > 0]
        losses = trades[trades <= 0]
        wr = len(wins) / len(trades) * 100.0
        pf = wins.sum() / abs(losses.sum()) if len(losses) > 0 and losses.sum() != 0 else np.nan
        avg_ret = trades.mean()
        return len(trades), wr, pf, avg_ret

    print("\n--- 15m EXPERIMENTS ---")
    configs_15m = [
        ("Base (Both Sides, Delta>=20, RR=1.5, Lag=1)", 'BOTH', 20.0, 1.5, False, 1),
        ("Base (Both Sides, Delta>=20, RR=1.5, Lag=2)", 'BOTH', 20.0, 1.5, False, 2),
        ("Long-Only (Delta>=20, RR=1.5, Lag=1)", 'LONG_ONLY', 20.0, 1.5, False, 1),
        ("Long-Only (Delta>=20, RR=1.5, Lag=2)", 'LONG_ONLY', 20.0, 1.5, False, 2),
        ("Long-Only + Higher Delta (Delta>=40, RR=1.5, Lag=2)", 'LONG_ONLY', 40.0, 1.5, False, 2),
        ("Long-Only + Higher Delta (Delta>=50, RR=1.5, Lag=2)", 'LONG_ONLY', 50.0, 1.5, False, 2),
        ("Long-Only + EMA50 Filter (Delta>=20, RR=1.5, Lag=2)", 'LONG_ONLY', 20.0, 1.5, True, 2),
        ("Long-Only + EMA50 + Delta>=40 (RR=1.5, Lag=2)", 'LONG_ONLY', 40.0, 1.5, True, 2),
        ("Long-Only + EMA50 + Delta>=40 (RR=2.0, Lag=2)", 'LONG_ONLY', 40.0, 2.0, True, 2),
        ("Long-Only + EMA50 + Delta>=40 (RR=1.0, Lag=2)", 'LONG_ONLY', 40.0, 1.0, True, 2),
    ]

    for label, side, delta, rr, ema, lag in configs_15m:
        res = eval_strategy(universe_15m, '15m', side_mode=side, min_delta=delta, rr=rr, use_ema50=ema, lag_bars=lag)
        if res:
            t, wr, pf, avg = res
            print(f"{label:<55} | Trades={t:>4} | WR={wr:>5.1f}% | PF={pf:>4.2f} | Avg={avg:>+5.2f}%")

    print("\n--- 5m EXPERIMENTS ---")
    configs_5m = [
        ("5m Long-Only (Delta>=20, RR=1.5, Lag=2)", 'LONG_ONLY', 20.0, 1.5, False, 2),
        ("5m Long-Only + EMA50 + Delta>=40 (RR=1.5, Lag=2)", 'LONG_ONLY', 40.0, 1.5, True, 2),
        ("5m Long-Only + EMA50 + Delta>=40 (RR=2.0, Lag=2)", 'LONG_ONLY', 40.0, 2.0, True, 2),
    ]
    for label, side, delta, rr, ema, lag in configs_5m:
        res = eval_strategy(universe_5m, '5m', side_mode=side, min_delta=delta, rr=rr, use_ema50=ema, lag_bars=lag)
        if res:
            t, wr, pf, avg = res
            print(f"{label:<55} | Trades={t:>4} | WR={wr:>5.1f}% | PF={pf:>4.2f} | Avg={avg:>+5.2f}%")


if __name__ == '__main__':
    run_optimizations()
