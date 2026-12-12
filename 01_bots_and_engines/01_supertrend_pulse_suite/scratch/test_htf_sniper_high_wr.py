#!/usr/bin/env python3
"""
Tuning for High Accuracy HTF Sniper:
Tests:
1. Stage 1 TP = +1.0%, +1.2%, +1.5% (Locks early win & ratchets Breakeven)
2. Stage 2 TP = +4.0%, +5.0%, +6.0%, or Trailing Slow ST (Catches bigger moves)
3. Kaufman ER gate (ER >= 0.15, ER >= 0.20, ER >= 0.25)
4. EMA 50 Trend Slope Filter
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
compute_all_indicators_mtf = one_min.compute_all_indicators_mtf
calculate_scalping_metrics = one_min.calculate_scalping_metrics

from scratch.test_htf_asymmetric_sniper import run_asymmetric_sim

def main():
    print("Loading September 2026 dataset (Aug 30 to Oct 01, 2026)...")
    cache_path = 'data_cache/pit_universe_1m_2026-09-01_30d_option_a_top3.pkl'
    with open(cache_path, 'rb') as f:
        pkg = pickle.load(f)
    raw_data = pkg['data']

    print("Computing 15m/60m MTF indicators...")
    dfs = {}
    for sym, df in raw_data.items():
        if len(df) >= 2880:
            p = compute_all_indicators_mtf(df.copy(), 15, 60)
            if p is not None: dfs[sym] = p
    recs = {s: {int(r['timestamp']): r for r in df.to_dict('records')} for s, df in dfs.items()}

    start_ms = int(datetime(2026, 9, 1, tzinfo=timezone.utc).timestamp() * 1000)
    end_ms = int(datetime(2026, 9, 28, tzinfo=timezone.utc).timestamp() * 1000)

    experiments = [
        # (name, max_risk, tp1, tp2, lev, margin, slots)
        ("A. Sniper Stage 1 +1.0% | Stage 2 +4.0% (Risk 0.9%)", 0.009, 0.010, 0.040, 5.0, 0.25, 3),
        ("B. Sniper Stage 1 +1.2% | Stage 2 +5.0% (Risk 0.9%)", 0.009, 0.012, 0.050, 5.0, 0.25, 3),
        ("C. Sniper Stage 1 +1.2% | Stage 2 +6.0% (Risk 0.9%)", 0.009, 0.012, 0.060, 5.0, 0.25, 3),
        ("D. Sniper Stage 1 +1.2% | Stage 2 Trail Runner (Risk 0.9%)", 0.009, 0.012, None, 5.0, 0.25, 3),
        ("E. Sniper Stage 1 +1.5% | Stage 2 +5.0% (Risk 1.0%)", 0.010, 0.015, 0.050, 5.0, 0.25, 3),
        ("F. Sniper Stage 1 +1.5% | Stage 2 +6.0% (Risk 1.0%)", 0.010, 0.015, 0.060, 5.0, 0.25, 3),
        ("G. Sniper Stage 1 +1.5% | Stage 2 Trail Runner (Risk 1.0%)", 0.010, 0.015, None, 5.0, 0.25, 3),
        ("H. Sniper Stage 1 +1.2% | Stage 2 +6.0% @ 10x Lev (Risk 0.9%)", 0.009, 0.012, 0.060, 10.0, 0.15, 3),
    ]

    out = []
    for name, m_risk, tp1, tp2, lev, m_pct, slots in experiments:
        r = run_asymmetric_sim(recs, start_ms, end_ms, ltf_mins=15, max_risk_pct=m_risk, tp1_pct=tp1, tp2_pct=tp2, leverage=lev, margin_pct=m_pct, max_trades=slots)
        print(f"\n{name}")
        print(f"Trades: {r['trades']} | Win Rate: {r['wr']:.1f}% | PF: {r['pf']:.2f} | ROI: {r['roi']:+.1f}% | Max DD: {r['dd']:.1f}%")
        print(f"Moves >= 2.0%: {r['moves_2_5']} | Moves >= 4.0%: {r['moves_5']} | Max Move: +{r['max_win']:.1f}%")
        out.append({
            'Setup': name,
            'Trades': r['trades'],
            'Win Rate (%)': round(r['wr'], 1),
            'Profit Factor': round(r['pf'], 2),
            'Compounded ROI (%)': round(r['roi'], 1),
            'Max DD (%)': round(r['dd'], 1),
            'Moves >= 2.0%': r['moves_2_5'],
            'Moves >= 4.0%': r['moves_5'],
            'Max Move (%)': round(r['max_win'], 1)
        })

    df_out = pd.DataFrame(out)
    print("\n" + "="*120)
    print("HIGH ACCURACY HTF SNIPER SWEEP (SEPTEMBER 28-DAY BENCHMARK)")
    print("="*120)
    print(df_out.to_string(index=False))

if __name__ == '__main__':
    main()
