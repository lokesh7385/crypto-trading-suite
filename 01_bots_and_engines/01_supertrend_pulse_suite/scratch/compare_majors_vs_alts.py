#!/usr/bin/env python3
"""
Diagnostic: Compare Majors (BTC, ETH, SOL) vs Altcoins for HTF Sniper
"""
import pickle
import pandas as pd
from datetime import datetime, timezone
import sys
sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')
import importlib
one_min = importlib.import_module('1min')
compute_all_indicators_mtf = one_min.compute_all_indicators_mtf
from scratch.test_htf_asymmetric_sniper import run_asymmetric_sim

cache_path = 'data_cache/pit_universe_1m_2026-09-01_30d_option_a_top3.pkl'
with open(cache_path, 'rb') as f:
    pkg = pickle.load(f)
raw_top3 = pkg['data']

cache_top20 = 'data_cache/pit_universe_1m_2026-09-01_28d_option_a_top20.pkl'
with open(cache_top20, 'rb') as f:
    pkg2 = pickle.load(f)
raw_top20 = pkg2['data']

print("Top 3 symbols:", list(raw_top3.keys()))
print("Top 20 symbols count:", len(raw_top20))

dfs_top3 = {}
for s, df in raw_top3.items():
    if len(df) >= 2880:
        p = compute_all_indicators_mtf(df.copy(), 15, 60)
        if p is not None: dfs_top3[s] = p
recs_top3 = {s: {int(r['timestamp']): r for r in df.to_dict('records')} for s, df in dfs_top3.items()}

start_ms = int(datetime(2026, 9, 1, tzinfo=timezone.utc).timestamp() * 1000)
end_ms = int(datetime(2026, 9, 28, tzinfo=timezone.utc).timestamp() * 1000)

r_top3 = run_asymmetric_sim(recs_top3, start_ms, end_ms, ltf_mins=15, max_risk_pct=0.010, tp1_pct=0.020, tp2_pct=0.060, leverage=5.0, margin_pct=0.25, max_trades=3)
print(f"\nMajors (BTC/ETH/SOL) -> Trades: {r_top3['trades']}, WR: {r_top3['wr']:.1f}%, PF: {r_top3['pf']:.2f}, ROI: {r_top3['roi']:+.1f}%, DD: {r_top3['dd']:.1f}%, Moves>=4%: {r_top3['moves_5']}, Max: +{r_top3['max_win']:.1f}%")

dfs_top20 = {}
for s, df in raw_top20.items():
    if len(df) >= 2880:
        p = compute_all_indicators_mtf(df.copy(), 15, 60)
        if p is not None: dfs_top20[s] = p
recs_top20 = {s: {int(r['timestamp']): r for r in df.to_dict('records')} for s, df in dfs_top20.items()}

r_top20 = run_asymmetric_sim(recs_top20, start_ms, end_ms, ltf_mins=15, max_risk_pct=0.010, tp1_pct=0.020, tp2_pct=0.060, leverage=5.0, margin_pct=0.25, max_trades=3)
print(f"Top 20 Universe -> Trades: {r_top20['trades']}, WR: {r_top20['wr']:.1f}%, PF: {r_top20['pf']:.2f}, ROI: {r_top20['roi']:+.1f}%, DD: {r_top20['dd']:.1f}%, Moves>=4%: {r_top20['moves_5']}, Max: +{r_top20['max_win']:.1f}%")
