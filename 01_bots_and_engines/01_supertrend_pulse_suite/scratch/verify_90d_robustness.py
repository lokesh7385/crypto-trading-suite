#!/usr/bin/env python3
"""
90-Day Out-of-Sample / Robustness Verification for 70%+ Win Rate Configurations
Dataset: 2026-06-01 to 2026-09-01 (90 days, 30 symbols, 1m)
"""

import os
import sys
import pickle
import pandas as pd
from datetime import datetime, timezone

sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')

from importlib import import_module
mod = import_module("1min")
load_or_fetch_1m_universe = getattr(mod, "load_or_fetch_1m_universe")
compute_all_indicators_mtf = getattr(mod, "compute_all_indicators_mtf")
run_scalping_simulation = getattr(mod, "run_scalping_simulation")

def run_90d_validation():
    print("=" * 80)
    print("🧪 90-DAY ROBUSTNESS TEST (2026-06-01 to 2026-09-01)")
    print("=" * 80)
    
    universe_raw = load_or_fetch_1m_universe(
        start_date_str="2026-06-01",
        duration_days=90,
        universe_size=30
    )
    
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
    
    dt_start = datetime.strptime("2026-06-01", '%Y-%m-%d').replace(tzinfo=timezone.utc)
    start_ms = int(dt_start.timestamp() * 1000)
    end_ms = start_ms + int(90 * 86400 * 1000)

    test_configs = [
        ("Baseline (TP 1.0%, MinSL 0.30%, 5trd@10%)", 0.010, None, 0.30, 0.10, 5),
        ("TP 0.7% | MinSL 0.60% | 1trd@50%", 0.007, None, 0.60, 0.50, 1),
        ("TP 0.7% | MinSL 0.60% | 1trd@92%", 0.007, None, 0.60, 0.92, 1),
        ("TP 0.6% | MinSL 0.70% | 1trd@50%", 0.006, None, 0.70, 0.50, 1),
        ("TP 0.6% | MinSL 0.70% | 1trd@92%", 0.006, None, 0.70, 0.92, 1),
        ("TP 0.8% | MinSL 0.60% | 1trd@50%", 0.008, None, 0.60, 0.50, 1),
        ("TP 0.8% | MinSL 0.60% | 1trd@92%", 0.008, None, 0.60, 0.92, 1),
        ("TP 0.8R | MinSL 0.50% | 5trd@10%", None, 0.8, 0.50, 0.10, 5),
        ("TP 1.0R | MinSL 0.50% | 5trd@10%", None, 1.0, 0.50, 0.10, 5),
    ]

    results = []
    for name, tp_pct, tp_mult, min_sl, m_pct, m_trd in test_configs:
        trades, ending_balance, _, _ = run_scalping_simulation(
            symbol_records=symbol_records,
            start_ms=start_ms,
            end_ms=end_ms,
            ltf_mins=1,
            top_n=10,
            direction='both',
            min_sl_dist_pct=min_sl,
            cooldown_bars=15,
            split_tp=False,
            tp_pct=tp_pct,
            tp_mult=tp_mult,
            initial_equity=10.0,
            margin_pct=m_pct,
            leverage=10.0,
            max_concurrent_trades=m_trd,
            compound=True,
            session_filter=True,
            session_start_ist='10:00',
            session_end_ist='20:00',
            session_close_eod=True
        )

        n_trades = len(trades)
        wins = sum(1 for t in trades if t['net_pnl'] > 0)
        losses = sum(1 for t in trades if t['net_pnl'] < 0)
        wr = (wins / n_trades) * 100.0 if n_trades > 0 else 0.0
        roi = ((ending_balance - 10.0) / 10.0) * 100.0

        gross_profit = sum(t['net_pnl'] for t in trades if t['net_pnl'] > 0)
        gross_loss = abs(sum(t['net_pnl'] for t in trades if t['net_pnl'] < 0))
        pf = (gross_profit / gross_loss) if gross_loss > 0 else 999.0

        balances = [10.0] + [t['ending_balance'] for t in trades]
        peak = balances[0]
        max_dd = 0.0
        for b in balances:
            if b > peak:
                peak = b
            dd = (peak - b) / peak * 100.0 if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd

        rec = {
            'Config': name,
            'Trades': n_trades,
            'Win Rate (%)': round(wr, 1),
            'Ending Equity ($)': round(ending_balance, 2),
            'ROI (%)': round(roi, 1),
            'Profit Factor': round(pf, 2),
            'Max DD (%)': round(max_dd, 1),
            'Wins': wins,
            'Losses': losses
        }
        results.append(rec)
        print(f"✅ {name:<45} | Trd: {n_trades:<5} | WR: {wr:5.1f}% | Equity: ${ending_balance:9.2f} (+{roi:7.1f}%) | PF: {pf:4.2f} | DD: {max_dd:4.1f}%")

    df = pd.DataFrame(results)
    out_csv = "/media/loki/New Volume6/repos/supertrend/backtest_results/90d_robustness_test.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n💾 Saved 90-day validation to: {out_csv}")

if __name__ == '__main__':
    run_90d_validation()
