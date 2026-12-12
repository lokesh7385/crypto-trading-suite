#!/usr/bin/env python3
"""
Test HTF Sniper on Liquid Universe across the 113-Day Continuous Dataset:
Top liquid coins: BTC, ETH, SOL, AVAX, NEAR, SUI, DOGE, PEPE, BNB, etc.
"""
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timezone
import sys
sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')
import importlib
one_min = importlib.import_module('1min')
compute_all_indicators_mtf = one_min.compute_all_indicators_mtf
from scratch.test_htf_asymmetric_sniper import run_asymmetric_sim

print("Loading 113-day master dataset...")
cache_113d = 'data_cache/pit_universe_1m_2026-06-01_113d_30syms.pkl'
with open(cache_113d, 'rb') as f:
    pkg = pickle.load(f)
raw_113d = pkg['data']

print("Symbols in 113d cache:", list(raw_113d.keys())[:10])

# Precompute 15m/60m MTF indicators
dfs_113d = {}
for s, df in raw_113d.items():
    if len(df) >= 2880:
        p = compute_all_indicators_mtf(df.copy(), 15, 60)
        if p is not None: dfs_113d[s] = p

recs_113d = {s: {int(r['timestamp']): r for r in df.to_dict('records')} for s, df in dfs_113d.items()}
print(f"Computed MTF indicators for {len(recs_113d)} symbols.")

# Filter to top symbols by total turnover across the 113 days
sym_turnovers = {s: sum(float(r.get('to_24h', 0)) for r in r_dict.values()) for s, r_dict in recs_113d.items()}
sorted_syms = sorted(sym_turnovers.keys(), key=lambda s: sym_turnovers[s], reverse=True)
top_liquid_syms = sorted_syms[:10]
print("Top 10 liquid symbols:", top_liquid_syms)

recs_top_liquid = {s: recs_113d[s] for s in top_liquid_syms}

start_ms = int(datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp() * 1000)
end_ms = int(datetime(2026, 9, 24, tzinfo=timezone.utc).timestamp() * 1000)

print("\n--- 113-DAY CONTINUOUS BENCHMARK (JUNE 1 - SEPTEMBER 24, 2026) ---")
experiments = [
    ("1. Sniper 1:3 R:R (50% @ +2.0%, 50% @ +6.0%, Risk 1.0%, 5x)", 0.010, 0.020, 0.060, 5.0, 0.25, 3),
    ("2. Sniper 1:4 R:R (50% @ +2.0%, 50% @ +8.0%, Risk 1.0%, 5x)", 0.010, 0.020, 0.080, 5.0, 0.25, 3),
    ("3. Sniper Wave Runner (50% @ +2.0%, 50% Trail Slow ST, Risk 1.0%, 5x)", 0.010, 0.020, None, 5.0, 0.25, 3),
    ("4. Sniper Tight 1:3 (50% @ +1.6%, 50% @ +5.0%, Risk 0.8%, 5x)", 0.008, 0.016, 0.050, 5.0, 0.25, 3),
    ("5. Sniper Tight Runner (50% @ +1.6%, 50% Trail Slow ST, Risk 0.8%, 5x)", 0.008, 0.016, None, 5.0, 0.25, 3),
    ("6. Sniper 10x Lev (50% @ +2.0%, 50% @ +6.0%, Risk 1.0%, 10x)", 0.010, 0.020, 0.060, 10.0, 0.15, 3),
]

results = []
for name, m_risk, tp1, tp2, lev, m_pct, slots in experiments:
    r = run_asymmetric_sim(recs_top_liquid, start_ms, end_ms, ltf_mins=15, max_risk_pct=m_risk, tp1_pct=tp1, tp2_pct=tp2, leverage=lev, margin_pct=m_pct, max_trades=slots)
    print(f"\n{name}")
    print(f"Trades: {r['trades']} | Win Rate: {r['wr']:.1f}% | PF: {r['pf']:.2f} | ROI: {r['roi']:+.1f}% | Max DD: {r['dd']:.1f}%")
    print(f"Moves >= 2.0%: {r['moves_2_5']} | Moves >= 4.0%: {r['moves_5']} | Max Move: +{r['max_win']:.1f}%")
    results.append({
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

df_res = pd.DataFrame(results)
print("\n" + "="*120)
print("113-DAY CONTINUOUS BENCHMARK RESULTS (TOP LIQUID UNIVERSE)")
print("="*120)
print(df_res.to_string(index=False))
