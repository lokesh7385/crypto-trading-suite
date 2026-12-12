#!/usr/bin/env python3
"""
Evaluate Single Position (max_trades=1) with Compounding:
- Margin 50% vs Margin 100%
- Compared against Margin 10% (1 slot) and Margin 10% (5 slots baseline)
- Tests both BOTH-directions and LONG-only across multiple historical windows
"""

import sys
import os
import time
import math
from datetime import datetime, timedelta, timezone
import pandas as pd
import numpy as np

sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')

import importlib
one_min = importlib.import_module('1min')
load_or_fetch_1m_universe = one_min.load_or_fetch_1m_universe
compute_all_indicators_mtf = one_min.compute_all_indicators_mtf
calculate_scalping_metrics = one_min.calculate_scalping_metrics
run_scalping_simulation = one_min.run_scalping_simulation


def run_benchmark_for_period(start_date_str, duration_days, direction='both'):
    dt_start = datetime.strptime(start_date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    dt_end = dt_start + timedelta(days=duration_days)
    start_ms = int(dt_start.timestamp() * 1000)
    end_ms = int(dt_end.timestamp() * 1000)

    print(f"\n================================================================================")
    print(f"📊 BENCHMARK PERIOD: {start_date_str} ({duration_days} Days, Direction: {direction.upper()})")
    print(f"================================================================================")

    universe_raw = load_or_fetch_1m_universe(
        start_date_str=start_date_str,
        duration_days=duration_days,
        universe_size=30
    )

    if not universe_raw:
        print(f"[Error] Failed to load universe for {start_date_str}")
        return None

    dfs_by_symbol = {}
    for sym, raw_df in universe_raw.items():
        if len(raw_df) >= 1440:
            df_proc = compute_all_indicators_mtf(raw_df.copy(), ltf_mins=1, htf_mins=5)
            if df_proc is not None:
                dfs_by_symbol[sym] = df_proc

    symbol_records = {
        sym: {int(r['timestamp']): r for r in df.to_dict('records')}
        for sym, df in dfs_by_symbol.items()
    }

    configurations = [
        {"name": "1 Slot @ 50% Margin (Compounding)", "max_trades": 1, "margin_pct": 0.50, "compound": True},
        {"name": "1 Slot @ 100% Margin (Compounding)", "max_trades": 1, "margin_pct": 1.00, "compound": True},
        {"name": "1 Slot @ 10% Margin (Compounding)", "max_trades": 1, "margin_pct": 0.10, "compound": True},
        {"name": "5 Slots @ 10% Margin (Baseline)", "max_trades": 5, "margin_pct": 0.10, "compound": True},
    ]

    results = []

    for cfg in configurations:
        t0 = time.time()
        trades, ending_bal, cb_tripped, stats = run_scalping_simulation(
            symbol_records=symbol_records,
            start_ms=start_ms,
            end_ms=end_ms,
            ltf_mins=1,
            top_n=10,
            min_turnover=3_000_000.0,
            poll_interval_mins=15,
            direction=direction,
            catastrophic_sl_pct=0.03,
            min_sl_dist_pct=0.30,
            cooldown_bars=15,
            split_tp=True,
            tp1_pct=0.010,
            tp2_pct=0.030,
            tp_pct=0.010,
            initial_equity=10.0,
            margin_pct=cfg["margin_pct"],
            leverage=10.0,
            max_concurrent_trades=cfg["max_trades"],
            compound=cfg["compound"],
            session_filter=True,
            session_start_ist='10:00',
            session_end_ist='20:00',
            session_close_eod=True
        )
        elapsed = time.time() - t0
        m = calculate_scalping_metrics(trades, 10.0, ending_bal)

        # Count exits breakdown & consecutive losses
        exits = {}
        max_consec_losses = 0
        curr_losses = 0
        if trades:
            tdf = pd.DataFrame(trades)
            exits = tdf['exit_reason'].value_counts().to_dict()
            for t in trades:
                if t['net_pnl'] <= 0:
                    curr_losses += 1
                    if curr_losses > max_consec_losses:
                        max_consec_losses = curr_losses
                else:
                    curr_losses = 0

        res = {
            "Config": cfg["name"],
            "Trades": m.get("total_trades", 0),
            "Wins": m.get("wins", 0),
            "Losses": m.get("losses", 0),
            "Win Rate (%)": round(m.get("win_rate", 0.0), 1),
            "Profit Factor": round(m.get("profit_factor", 0.0), 2),
            "Ending Equity ($)": round(ending_bal, 2),
            "ROI (%)": round(m.get("roi_pct", 0.0), 1),
            "Max DD (%)": round(m.get("max_dd_pct", 0.0), 1),
            "Max Consec Loss": max_consec_losses,
            "TP1 Hits": exits.get("TP1 Partial Hit (+1.0% / 50% Size)", 0),
            "TP2 Hits": exits.get("TP2 Final Hit (+3.0% / Remaining 50%)", 0),
            "Runner Leg 2 Stops": exits.get("LTF ST_Slow Trailing Stop (Runner Leg 2)", 0),
            "Full Trailing Stops": exits.get("LTF ST_Slow Trailing Stop", 0),
            "Catastrophic Stops": exits.get("Catastrophic Stop (-3.0%)", 0),
        }
        results.append(res)
        print(f"  -> {cfg['name']:<35}: {res['Trades']} trades | WR: {res['Win Rate (%)']}% | ROI: {res['ROI (%)']:+}% | Ending: ${res['Ending Equity ($)']:.2f} | MaxDD: {res['Max DD (%)']}% | Max Consec Loss: {max_consec_losses}")

    return pd.DataFrame(results)


def main():
    # 1. Test 22-Days: 2026-09-01 (BOTH directions)
    df_22d_both = run_benchmark_for_period('2026-09-01', 22, direction='both')

    # 2. Test 22-Days: 2026-09-01 (LONG-only)
    df_22d_long = run_benchmark_for_period('2026-09-01', 22, direction='long')

    # 3. Test 1-Day: 2026-09-22 (BOTH directions)
    df_1d_both = run_benchmark_for_period('2026-09-22', 1, direction='both')

    # 4. Test August 14-Days: 2026-08-01 (BOTH directions)
    df_aug_both = run_benchmark_for_period('2026-08-01', 14, direction='both')

    # Save summary tables
    os.makedirs('/media/loki/New Volume6/repos/supertrend/backtest_results', exist_ok=True)
    if df_22d_both is not None:
        df_22d_both.to_csv('/media/loki/New Volume6/repos/supertrend/backtest_results/compare_1slot_22d_both.csv', index=False)
    if df_22d_long is not None:
        df_22d_long.to_csv('/media/loki/New Volume6/repos/supertrend/backtest_results/compare_1slot_22d_long.csv', index=False)

    print("\n" + "=" * 115)
    print(" 🏁 22-DAY BENCHMARK (2026-09-01 to 2026-09-22) — BOTH DIRECTIONS 🏁 ".center(115))
    print("=" * 115)
    cols = ['Config', 'Trades', 'Win Rate (%)', 'Profit Factor', 'Ending Equity ($)', 'ROI (%)', 'Max DD (%)', 'Max Consec Loss', 'TP1 Hits', 'TP2 Hits', 'Runner Leg 2 Stops', 'Full Trailing Stops', 'Catastrophic Stops']
    print(df_22d_both[cols].to_string(index=False))

    print("\n" + "=" * 115)
    print(" 🏁 22-DAY BENCHMARK (2026-09-01 to 2026-09-22) — LONG-ONLY 🏁 ".center(115))
    print("=" * 115)
    print(df_22d_long[cols].to_string(index=False))

    print("\n" + "=" * 115)
    print(" 🏁 1-DAY BENCHMARK (2026-09-22) — BOTH DIRECTIONS 🏁 ".center(115))
    print("=" * 115)
    print(df_1d_both[cols].to_string(index=False))

    print("\n" + "=" * 115)
    print(" 🏁 AUGUST 14-DAY BENCHMARK (2026-08-01 to 2026-08-14) — BOTH DIRECTIONS 🏁 ".center(115))
    print("=" * 115)
    print(df_aug_both[cols].to_string(index=False))


if __name__ == '__main__':
    main()
