#!/usr/bin/env python3
"""
Exhaustive Analysis: Find the Strategy with the Most Consistent Daily Profit,
Lowest Daily Drawdown, and Lowest Max Drawdown.

Tests across both:
1. 23-Day Out-of-Sample September 2026 Dataset (High volatility / chop)
2. 90-Day June-August 2026 Benchmark Dataset (Multi-regime)
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
import importlib

sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')

_m = importlib.import_module('1min')
compute_all_indicators_mtf = _m.compute_all_indicators_mtf
run_scalping_simulation = _m.run_scalping_simulation

def load_or_prep_data(pickle_path, cache_name):
    proc_cache = f"data_cache/{cache_name}_proc.pkl"
    if os.path.exists(proc_cache):
        print(f"Loading precomputed indicator records from {proc_cache}...")
        with open(proc_cache, 'rb') as f:
            return pickle.load(f)
            
    print(f"Computing indicators from {pickle_path}...")
    with open(pickle_path, 'rb') as f:
        pkg = pickle.load(f)
    raw_data = pkg['data']
    dfs_by_symbol = {}
    for sym, raw_df in raw_data.items():
        if len(raw_df) >= 1440:
            df_proc = compute_all_indicators_mtf(raw_df.copy(), ltf_mins=1, htf_mins=5)
            if df_proc is not None:
                dfs_by_symbol[sym] = df_proc
                
    symbol_records = {
        sym: {int(r['timestamp']): r for r in df.to_dict('records')}
        for sym, df in dfs_by_symbol.items()
    }
    
    with open(proc_cache, 'wb') as f:
        pickle.dump(symbol_records, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved precomputed indicators to {proc_cache}")
    return symbol_records

def run_daily_breakdown(
    symbol_records,
    start_ms,
    end_ms,
    direction='both',
    tp_pct=0.010,
    tp_mult=None,
    min_sl_dist_pct=0.30,
    margin_pct=0.10,
    max_concurrent_trades=5,
    cooldown_bars=15,
    initial_equity=10.0
):
    trades, ending_balance, _, _ = run_scalping_simulation(
        symbol_records=symbol_records,
        start_ms=start_ms,
        end_ms=end_ms,
        ltf_mins=1,
        top_n=10,
        direction=direction,
        min_sl_dist_pct=min_sl_dist_pct,
        cooldown_bars=cooldown_bars,
        split_tp=False,
        tp_pct=tp_pct,
        tp_mult=tp_mult,
        initial_equity=initial_equity,
        margin_pct=margin_pct,
        leverage=10.0,
        max_concurrent_trades=max_concurrent_trades,
        compound=True,
        session_filter=True,
        session_start_ist='10:00',
        session_end_ist='20:00',
        session_close_eod=True
    )
    
    if not trades:
        return None

    # Calculate overall cumulative peak-to-trough max drawdown
    balances = [initial_equity] + [t['ending_balance'] for t in trades]
    peak = balances[0]
    overall_max_dd = 0.0
    for b in balances:
        if b > peak:
            peak = b
        dd = (peak - b) / peak * 100.0 if peak > 0 else 0.0
        if dd > overall_max_dd:
            overall_max_dd = dd

    df_t = pd.DataFrame(trades)
    if 'exit_time_ist' in df_t.columns:
        df_t['ist_date'] = df_t['exit_time_ist'].astype(str).str[:10]
    else:
        ist_offset_ms = (5 * 3600 + 30 * 60) * 1000
        df_t['ist_date'] = df_t['exit_time'].apply(
            lambda ts: datetime.fromtimestamp((ts + ist_offset_ms) / 1000, tz=timezone.utc).strftime('%Y-%m-%d')
        )

    daily_groups = df_t.groupby('ist_date')
    daily_stats = []
    
    for date_str, grp in daily_groups:
        day_pnl = grp['net_pnl'].sum()
        start_bal = grp.iloc[0]['ending_balance'] - grp.iloc[0]['net_pnl']
        day_roi = (day_pnl / start_bal) * 100.0 if start_bal > 0 else 0.0
        
        # Day intraday drawdown
        day_eq = [start_bal] + list(grp['ending_balance'])
        day_peak = day_eq[0]
        day_dd = 0.0
        for eq in day_eq:
            if eq > day_peak:
                day_peak = eq
            d = (day_peak - eq) / day_peak * 100.0 if day_peak > 0 else 0.0
            if d > day_dd:
                day_dd = d
                
        n_trades = len(grp)
        wins = sum(1 for p in grp['net_pnl'] if p > 0)
        
        daily_stats.append({
            'date': date_str,
            'trades': n_trades,
            'wins': wins,
            'win_rate': (wins / n_trades * 100.0) if n_trades > 0 else 0.0,
            'day_pnl': day_pnl,
            'day_roi_pct': day_roi,
            'day_max_dd_pct': day_dd
        })

    df_d = pd.DataFrame(daily_stats)
    total_days = len(df_d)
    green_days = len(df_d[df_d['day_pnl'] > 0])
    red_days = len(df_d[df_d['day_pnl'] < 0])
    green_day_pct = (green_days / total_days * 100.0) if total_days > 0 else 0.0
    
    mean_daily_roi = df_d['day_roi_pct'].mean()
    median_daily_roi = df_d['day_roi_pct'].median()
    worst_day_roi = df_d['day_roi_pct'].min()
    best_day_roi = df_d['day_roi_pct'].max()
    
    avg_daily_dd = df_d['day_max_dd_pct'].mean()
    worst_daily_dd = df_d['day_max_dd_pct'].max()
    
    wins_total = sum(1 for t in trades if t['net_pnl'] > 0)
    total_wr = wins_total / len(trades) * 100.0
    gross_w = sum(t['net_pnl'] for t in trades if t['net_pnl'] > 0)
    gross_l = abs(sum(t['net_pnl'] for t in trades if t['net_pnl'] < 0))
    pf = (gross_w / gross_l) if gross_l > 0 else 999.0
    roi_total = ((ending_balance - initial_equity) / initial_equity) * 100.0

    return {
        'total_trades': len(trades),
        'trade_win_rate': total_wr,
        'profit_factor': pf,
        'ending_equity': ending_balance,
        'total_roi_pct': roi_total,
        'overall_max_dd_pct': overall_max_dd,
        'active_days': total_days,
        'green_days': green_days,
        'green_day_pct': green_day_pct,
        'mean_daily_roi_pct': mean_daily_roi,
        'median_daily_roi_pct': median_daily_roi,
        'worst_day_roi_pct': worst_day_roi,
        'best_day_roi_pct': best_day_roi,
        'avg_daily_max_dd_pct': avg_daily_dd,
        'worst_daily_max_dd_pct': worst_daily_dd,
    }

def main():
    print("Loading 23-Day (Sep 2026) dataset...")
    recs_23d = load_or_prep_data('data_cache/pit_universe_1m_2026-09-01_23d_30syms.pkl', 'sep_23d')
    dt_23_s = datetime.strptime("2026-09-01", '%Y-%m-%d').replace(tzinfo=timezone.utc)
    s_23 = int(dt_23_s.timestamp() * 1000)
    e_23 = s_23 + int(23 * 86400 * 1000)

    print("Loading 90-Day (Jun-Aug 2026) dataset...")
    recs_90d = load_or_prep_data('data_cache/pit_universe_1m_2026-06-01_90d_30syms.pkl', 'jun_90d')
    dt_90_s = datetime.strptime("2026-06-01", '%Y-%m-%d').replace(tzinfo=timezone.utc)
    s_90 = int(dt_90_s.timestamp() * 1000)
    e_90 = s_90 + int(90 * 86400 * 1000)

    configs = [
        # (Name, direction, tp_pct, tp_mult, min_sl, margin_pct, max_trades)
        ("Baseline: TP 1.0% | MinSL 0.30% | 5trd@10%", 'both', 0.010, None, 0.30, 0.10, 5),
        ("TP 0.75% | MinSL 0.30% | 5trd@10%", 'both', 0.0075, None, 0.30, 0.10, 5),
        ("TP 0.50% | MinSL 0.30% | 5trd@10%", 'both', 0.005, None, 0.30, 0.10, 5),
        ("LONG: TP 1.0% | MinSL 0.30% | 5trd@10%", 'long', 0.010, None, 0.30, 0.10, 5),
        ("LONG: TP 0.75% | MinSL 0.30% | 5trd@10%", 'long', 0.0075, None, 0.30, 0.10, 5),
        ("LONG: TP 0.50% | MinSL 0.30% | 5trd@10%", 'long', 0.005, None, 0.30, 0.10, 5),
        ("Sniper: TP 0.5% | MinSL 0.70% | 1trd@50%", 'both', 0.005, None, 0.70, 0.50, 1),
        ("Sniper: TP 0.6% | MinSL 0.70% | 1trd@50%", 'both', 0.006, None, 0.70, 0.50, 1),
        ("Sniper: TP 0.7% | MinSL 0.70% | 1trd@50%", 'both', 0.007, None, 0.70, 0.50, 1),
        ("Sniper: TP 0.5% | MinSL 0.60% | 1trd@50%", 'both', 0.005, None, 0.60, 0.50, 1),
        ("Sniper: TP 0.6% | MinSL 0.60% | 1trd@50%", 'both', 0.006, None, 0.60, 0.50, 1),
        ("Sniper: TP 0.7% | MinSL 0.60% | 1trd@50%", 'both', 0.007, None, 0.60, 0.50, 1),
        ("RR Scalp: TP 0.8R | MinSL 0.50% | 5trd@10%", 'both', None, 0.8, 0.50, 0.10, 5),
        ("RR Scalp: TP 1.0R | MinSL 0.50% | 5trd@10%", 'both', None, 1.0, 0.50, 0.10, 5),
        ("Ultra-Safe: TP 0.6% | MinSL 0.70% | 5trd@10%", 'both', 0.006, None, 0.70, 0.10, 5),
        ("Ultra-Safe: TP 0.5% | MinSL 0.70% | 5trd@10%", 'both', 0.005, None, 0.70, 0.10, 5),
        ("Ultra-Safe: TP 0.7% | MinSL 0.70% | 5trd@10%", 'both', 0.007, None, 0.70, 0.10, 5),
    ]

    print("\n" + "="*100)
    print("TESTING 23-DAY SEPTEMBER 2026 DATASET (Out-of-sample live regime)")
    print("="*100)
    res_23 = []
    for name, dirn, tp, mult, msl, mpct, mtrd in configs:
        r = run_daily_breakdown(recs_23d, s_23, e_23, dirn, tp, mult, msl, mpct, mtrd)
        if r:
            r['config'] = name
            res_23.append(r)
    df_23 = pd.DataFrame(res_23)
    cols_display = [
        'config', 'green_day_pct', 'mean_daily_roi_pct', 'worst_day_roi_pct',
        'avg_daily_max_dd_pct', 'worst_daily_max_dd_pct', 'overall_max_dd_pct',
        'trade_win_rate', 'profit_factor', 'total_roi_pct'
    ]
    print(df_23.sort_values(by='overall_max_dd_pct')[cols_display].to_string(index=False))

    print("\n" + "="*100)
    print("TESTING 90-DAY JUNE-AUGUST 2026 DATASET (Long-term robustness)")
    print("="*100)
    res_90 = []
    for name, dirn, tp, mult, msl, mpct, mtrd in configs:
        r = run_daily_breakdown(recs_90d, s_90, e_90, dirn, tp, mult, msl, mpct, mtrd)
        if r:
            r['config'] = name
            res_90.append(r)
    df_90 = pd.DataFrame(res_90)
    print(df_90.sort_values(by='overall_max_dd_pct')[cols_display].to_string(index=False))

    # Save to CSV
    df_23.to_csv('backtest_results/compare_daily_lowest_dd_23d.csv', index=False)
    df_90.to_csv('backtest_results/compare_daily_lowest_dd_90d.csv', index=False)
    print("\nSaved detailed comparison CSVs to backtest_results/")

if __name__ == '__main__':
    main()
