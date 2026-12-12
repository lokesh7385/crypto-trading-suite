#!/usr/bin/env python3
"""
Test Sniper Target Calibration:
What Stage 1 TP (+0.8%, +1.0%, +1.2%, +1.5%) maximizes Win Rate and Profit Factor
while locking Breakeven and letting the Runner catch +5% to +20%+ moves?
"""
import os
import sys
import gc
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timezone

sys.path.insert(0, '.')
from scratch.test_htf_accurate_sniper import prepare_htf_data, simulate_sniper

cache_path = 'data_cache/pit_universe_1m_2026-06-01_113d_30syms.pkl'
print(f"Loading {cache_path}...")
with open(cache_path, 'rb') as f:
    pkg = pickle.load(f)
raw_data = pkg['data']

dfs_by_symbol = prepare_htf_data(raw_data, ltf_mins=15, htf_mins=60)
del raw_data, pkg
gc.collect()

print("\n--- Testing Stage 1 Calibration on 15m / 1h HTF ---")
tp1_tests = [0.008, 0.010, 0.012, 0.015, 0.018, 0.020]
results = []

for tp1 in tp1_tests:
    r = simulate_sniper(
        dfs_by_symbol, ltf_mins=15, tp_mode='split',
        tp1_pct=tp1, tp2_target=None, # Pure trailing runner for Stage 2
        leverage=5.0, margin_pct=0.25, max_trades=3, direction='both'
    )
    print(f"Stage 1 TP +{tp1*100:.1f}% | WR: {r['wr']:.1f}% | PF: {r['pf']:.2f} | ROI: {r['roi']:+.1f}% | DD: {r['dd']:.1f}% | Moves>=2%: {r['moves_2_5']} | Moves>=4.5%: {r['moves_5']} | Max Move: +{r['max_win']:.1f}%")
    results.append({
        'TP1 Target': f"+{tp1*100:.1f}%",
        'Trades': r['trades'],
        'Win Rate (%)': round(r['wr'], 1),
        'Profit Factor': round(r['pf'], 2),
        'ROI (%)': round(r['roi'], 1),
        'Max DD (%)': round(r['dd'], 1),
        'Moves >= 2.0%': r['moves_2_5'],
        'Moves >= 4.5%': r['moves_5'],
        'Max Move (%)': round(r['max_win'], 1)
    })

df_res = pd.DataFrame(results)
print("\n" + "="*90)
print(df_res.to_string(index=False))
