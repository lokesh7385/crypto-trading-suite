#!/usr/bin/env python3
"""
Test standalone daily ROI with fresh bankroll every morning (No multi-day compounding)
This answers: "If I start each morning with $100 bankroll, what is my average daily ROI?"
"""
import pickle, gc, sys
from datetime import datetime, timezone
import pandas as pd

sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')
import importlib
one_min = importlib.import_module('1min')
from strategy_hybrid_supertrend_ema_kama import build_hybrid_indicators, apply_mode_filter

with open('data_cache/pit_universe_1m_2026-09-01_23d_30syms.pkl', 'rb') as f:
    raw_data = pickle.load(f)['data']

base_recs = {}
for s, df in raw_data.items():
    r = build_hybrid_indicators(df)
    if r is not None:
        base_recs[s] = {int(x['timestamp']): x for x in r.to_dict('records')}
del raw_data; gc.collect()
apply_mode_filter(base_recs, mode='triple_stack')

# Run day by day with fresh $100 every day
start_dt = datetime.strptime('2026-09-01', '%Y-%m-%d').replace(tzinfo=timezone.utc)
daily_results = []

for day_idx in range(23):
    day_s_ms = int((start_dt.timestamp() + day_idx * 86400) * 1000)
    day_e_ms = day_s_ms + int(86400 * 1000)
    cur_date_str = datetime.fromtimestamp(day_s_ms / 1000, tz=timezone.utc).strftime('%Y-%m-%d')

    trades, end_b, _, _ = one_min.run_scalping_simulation(
        symbol_records=base_recs,
        start_ms=day_s_ms, end_ms=day_e_ms,
        cooldown_bars=5, loss_cooldown_bars=15,
        tp_pct=0.006, margin_pct=0.45, leverage=10.0,
        max_concurrent_trades=2, session_filter=False,
        initial_equity=100.0, compound=True,
        max_notional=100000.0
    )

    if not trades:
        daily_results.append({
            'date': cur_date_str, 'trades': 0, 'wins': 0, 'wr': 0.0,
            'pnl': 0.0, 'daily_roi': 0.0
        })
        continue

    wins = [t for t in trades if t['net_pnl'] > 0]
    wr = len(wins) / len(trades) * 100.0
    day_pnl = end_b - 100.0
    day_roi = (day_pnl / 100.0) * 100.0
    daily_results.append({
        'date': cur_date_str, 'trades': len(trades), 'wins': len(wins), 'wr': round(wr, 1),
        'pnl': round(day_pnl, 2), 'daily_roi': round(day_roi, 1)
    })

df_daily = pd.DataFrame(daily_results)
print("\n" + "="*85)
print("STANDALONE DAILY ROI WITH FRESH $100 EVERY MORNING (24H DUAL TURBO, TP 0.60%, 10x)")
print("="*85)
print(df_daily.to_string(index=False))
print("="*85)
print(f"Average Daily ROI: {df_daily['daily_roi'].mean():+.1f}% per day")
print(f"Median Daily ROI : {df_daily['daily_roi'].median():+.1f}% per day")
print(f"Best Day ROI     : {df_daily['daily_roi'].max():+.1f}%")
print(f"Worst Day ROI    : {df_daily['daily_roi'].min():+.1f}%")
print(f"Green Days Ratio : {len(df_daily[df_daily['daily_roi'] > 0])} / {len(df_daily)} ({len(df_daily[df_daily['daily_roi'] > 0])/len(df_daily)*100:.1f}%)")
print(f"Days >= 50% ROI  : {len(df_daily[df_daily['daily_roi'] >= 50.0])} / {len(df_daily)} ({len(df_daily[df_daily['daily_roi'] >= 50.0])/len(df_daily)*100:.1f}%)")
print(f"Days >= 30% ROI  : {len(df_daily[df_daily['daily_roi'] >= 30.0])} / {len(df_daily)} ({len(df_daily[df_daily['daily_roi'] >= 30.0])/len(df_daily)*100:.1f}%)")
print(f"Days >= 20% ROI  : {len(df_daily[df_daily['daily_roi'] >= 20.0])} / {len(df_daily)} ({len(df_daily[df_daily['daily_roi'] >= 20.0])/len(df_daily)*100:.1f}%)")
df_daily.to_csv('backtest_results/standalone_daily_roi_fresh_bankroll_23d.csv', index=False)
