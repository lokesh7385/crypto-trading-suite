#!/usr/bin/env python3
"""
Test 100% Full 1.0% TP with Trailing SL across:
- 5 Slots @ 10% Margin
- 1 Slot @ 50% Margin
- 1 Slot @ 100% Margin
Across 22-Day September, 1-Day September 22, and 14-Day August.
"""

import sys
import os
import time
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


def test_full_1pct_tp(start_date_str, duration_days, direction='both'):
    dt_start = datetime.strptime(start_date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    dt_end = dt_start + timedelta(days=duration_days)
    start_ms = int(dt_start.timestamp() * 1000)
    end_ms = int(dt_end.timestamp() * 1000)

    universe_raw = load_or_fetch_1m_universe(
        start_date_str=start_date_str,
        duration_days=duration_days,
        universe_size=30
    )

    if not universe_raw:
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

    configs = [
        {"name": "5 Slots @ 10% Margin", "max_trades": 5, "margin_pct": 0.10},
        {"name": "1 Slot @ 50% Margin", "max_trades": 1, "margin_pct": 0.50},
        {"name": "1 Slot @ 100% Margin", "max_trades": 1, "margin_pct": 1.00},
    ]

    rows = []
    for cfg in configs:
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
            split_tp=False,        # FULL 100% TP
            tp_pct=0.010,          # 1.0% FULL TP TARGET
            initial_equity=10.0,
            margin_pct=cfg["margin_pct"],
            leverage=10.0,
            max_concurrent_trades=cfg["max_trades"],
            compound=True,
            session_filter=True,
            session_start_ist='10:00',
            session_end_ist='20:00',
            session_close_eod=True
        )
        m = calculate_scalping_metrics(trades, 10.0, ending_bal)

        tdf = pd.DataFrame(trades) if trades else pd.DataFrame()
        tp_hits = len(tdf[tdf['exit_reason'].str.contains('Take Profit', na=False)]) if not tdf.empty else 0
        tp_pct = (tp_hits / m['total_trades'] * 100.0) if m['total_trades'] > 0 else 0.0

        max_consec_losses = 0
        curr_losses = 0
        for t in trades:
            if t['net_pnl'] <= 0:
                curr_losses += 1
                if curr_losses > max_consec_losses:
                    max_consec_losses = curr_losses
            else:
                curr_losses = 0

        rows.append({
            "Period": f"{start_date_str} ({duration_days}d)",
            "Direction": direction.upper(),
            "Configuration": cfg["name"],
            "Trades": m["total_trades"],
            "TP Hits": f"{tp_hits} ({tp_pct:.1f}%)",
            "Win Rate": f"{m['win_rate']:.1f}%",
            "Profit Factor": f"{m['profit_factor']:.2f}",
            "Ending Equity": f"${ending_bal:.2f}",
            "ROI %": f"{m['roi_pct']:+.1f}%",
            "Max DD %": f"{m['max_dd_pct']:.1f}%",
            "Max Consec Loss": max_consec_losses
        })

    df = pd.DataFrame(rows)
    print(f"\n=== RESULTS: {start_date_str} ({duration_days}d) [{direction.upper()}] ===")
    print(df.to_string(index=False))
    return df


if __name__ == '__main__':
    all_res = []
    # 1. 22-Day September Both & Long
    r1 = test_full_1pct_tp('2026-09-01', 22, 'both')
    r2 = test_full_1pct_tp('2026-09-01', 22, 'long')
    # 2. 1-Day September 22 Both & Long
    r3 = test_full_1pct_tp('2026-09-22', 1, 'both')
    # 3. 14-Day August Both
    r4 = test_full_1pct_tp('2026-08-01', 14, 'both')

    final_df = pd.concat([r1, r2, r3, r4], ignore_index=True)
    out_path = '/media/loki/New Volume6/repos/supertrend/backtest_results/compare_full_1pct_tp_sizing.csv'
    final_df.to_csv(out_path, index=False)
    print(f"\n💾 Saved full results to: {out_path}")
