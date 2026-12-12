#!/usr/bin/env python3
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

s_ms = int(datetime.strptime('2026-09-01', '%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp() * 1000)
e_ms = s_ms + int(23 * 86400 * 1000)

trades, end_b, _, _ = one_min.run_scalping_simulation(
    symbol_records=base_recs,
    start_ms=s_ms, end_ms=e_ms,
    cooldown_bars=5, loss_cooldown_bars=15,
    tp_pct=0.006, margin_pct=0.45, leverage=10.0,
    max_concurrent_trades=2, session_filter=False,
    max_notional=100000.0
)
df = pd.DataFrame(trades)
df['date'] = df['exit_time_ist'].astype(str).str[:10]
bals = [10.0] + [t['ending_balance'] for t in trades]

print("\n" + "="*85)
print("DAY-BY-DAY BREAKDOWN: 24-HOUR DUAL TURBO (2 SLOTS @ 45% MARGIN, 10x, TP 0.60%)")
print("="*85)
records = []
for d, g in df.groupby('date'):
    day_pnl = g['net_pnl'].sum()
    start_b = bals[g.index[0]]
    day_roi = (day_pnl / start_b) * 100.0
    wins = len(g[g['net_pnl'] > 0])
    wr = wins / len(g) * 100.0
    end_day_b = g.iloc[-1]['ending_balance']
    print(f"📅 {d}: Trades = {len(g):2d} | Wins = {wins:2d} ({wr:4.1f}%) | Day ROI = {day_roi:+6.1f}% | Start Bal = ${start_b:8.2f} | End Bal = ${end_day_b:8.2f}")
    records.append({
        'Date': d, 'Trades': len(g), 'Wins': wins, 'Win Rate (%)': round(wr, 1),
        'Day ROI (%)': round(day_roi, 1), 'Start Balance ($)': round(start_b, 2),
        'End Balance ($)': round(end_day_b, 2)
    })

pd.DataFrame(records).to_csv('backtest_results/day_by_day_dual_turbo_23d.csv', index=False)
