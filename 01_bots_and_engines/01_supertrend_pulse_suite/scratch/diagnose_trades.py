import pickle, sys
sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from datetime import datetime, timezone
import importlib

m = importlib.import_module('1min')
compute_all_indicators_1m = m.compute_all_indicators_1m
calculate_scalping_metrics = m.calculate_scalping_metrics

with open('data_cache/pit_universe_1m_2026-08-01_14d_20syms.pkl', 'rb') as f:
    bundle = pickle.load(f)
universe_raw = bundle['data']

dfs_by_symbol = {}
for sym, raw_df in universe_raw.items():
    if len(raw_df) >= 1440:
        proc = compute_all_indicators_1m(raw_df.copy(), htf_mins=5)
        if proc is not None:
            dfs_by_symbol[sym] = proc

symbol_records = {
    sym: {int(r['timestamp']): r for r in df.to_dict('records')}
    for sym, df in dfs_by_symbol.items()
}

all_timestamps = sorted(list(set.union(*[set(recs.keys()) for recs in symbol_records.values()])))
start_ms = int(datetime(2026, 8, 1, tzinfo=timezone.utc).timestamp() * 1000)
end_ms = int(datetime(2026, 8, 15, tzinfo=timezone.utc).timestamp() * 1000)

from scratch.test_scalp_refinements import run_scalp_experiment

def analyze():
    import scratch.test_scalp_refinements as s
    metrics, trades = s.run_scalp_experiment(direction='both', require_wick_pullback=False, cooldown_bars=0, return_trades=True)
    print("Baseline Metrics:", metrics)
    df_t = pd.DataFrame(trades)
    print(f"\nTotal trades executed: {len(df_t)}")
    if len(df_t) > 0:
        print("\nExit Reasons breakdown:")
        print(df_t['exit_reason'].value_counts())

        print("\nAverage bars held by exit reason:")
        print(df_t.groupby('exit_reason')['bars_held'].mean())

        print("\nAverage net PnL by exit reason:")
        print(df_t.groupby('exit_reason')['net_pnl'].agg(['count', 'mean', 'sum']))

        print("\nWinners vs Losers:")
        win = df_t[df_t['net_pnl'] > 0]
        loss = df_t[df_t['net_pnl'] <= 0]
        print(f"Winners: {len(win)} | Avg win: ${win['net_pnl'].mean():.4f} ({win['return_pct'].mean():.2f}%) | Avg bars held: {win['bars_held'].mean():.1f}")
        print(f"Losers: {len(loss)} | Avg loss: ${loss['net_pnl'].mean():.4f} ({loss['return_pct'].mean():.2f}%) | Avg bars held: {loss['bars_held'].mean():.1f}")

        print("\nFirst 10 trades:")
        print(df_t[['symbol', 'direction', 'entry_time', 'exit_time', 'bars_held', 'entry_price', 'exit_price', 'return_pct', 'net_pnl', 'exit_reason']].head(10).to_string())

if __name__ == '__main__':
    analyze()

