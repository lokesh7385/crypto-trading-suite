#!/usr/bin/env python3
"""
Compare Baseline vs No Cooldown vs 5 Max Trades (10% capital) with/without Cooldown
"""
import sys
import os
import time
import math
import argparse
from datetime import datetime, timedelta, timezone
import pandas as pd
import numpy as np

# Add repo root to path
sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')

# Import from 1min.py
import importlib
one_min = importlib.import_module('1min')
load_or_fetch_1m_universe = one_min.load_or_fetch_1m_universe
compute_all_indicators_mtf = one_min.compute_all_indicators_mtf
run_scalping_simulation = one_min.run_scalping_simulation
calculate_scalping_metrics = one_min.calculate_scalping_metrics


def run_all_comparisons(start_date='2026-09-01', duration='19d', direction='long', session_close_eod=True):
    dt_start = datetime.strptime(start_date, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    duration_days = int(duration.rstrip('d')) if duration.endswith('d') else int(duration)
    dt_end = dt_start + timedelta(days=duration_days)
    start_ms = int(dt_start.timestamp() * 1000)
    end_ms = int(dt_end.timestamp() * 1000)

    print(f"Loading data from {start_date} for {duration_days} days...")
    universe_raw = load_or_fetch_1m_universe(
        start_date_str=start_date,
        duration_days=duration_days,
        universe_size=30,
        proxy_url=None
    )

    print(f"Pre-computing MTF matrices for {len(universe_raw)} symbols...")
    t0 = time.time()
    dfs_by_symbol = {}
    for sym, raw_df in universe_raw.items():
        if len(raw_df) >= 1440:
            df_proc = compute_all_indicators_mtf(raw_df.copy(), ltf_mins=1, htf_mins=5)
            if df_proc is not None:
                dfs_by_symbol[sym] = df_proc

    print(f"Pre-computed MTF matrices in {time.time() - t0:.2f}s ({len(dfs_by_symbol)} symbols ready).\n")

    symbol_records = {
        sym: {int(r['timestamp']): r for r in df.to_dict('records')}
        for sym, df in dfs_by_symbol.items()
    }

    scenarios = [
        {
            'name': '1. Baseline (3 trades, 20% cap, 15m CD)',
            'max_trades': 3,
            'margin_pct': 0.20,
            'cooldown_bars': 15,
            'tag': 'baseline_cd15'
        },
        {
            'name': '2. Baseline No Cooldown (3 trades, 20% cap, 0 CD)',
            'max_trades': 3,
            'margin_pct': 0.20,
            'cooldown_bars': 0,
            'tag': 'baseline_cd0'
        },
        {
            'name': '3. 5 Trades @ 10% Capital with Cooldown (5 trades, 10% cap, 15m CD)',
            'max_trades': 5,
            'margin_pct': 0.10,
            'cooldown_bars': 15,
            'tag': '5trades_10pct_cd15'
        },
        {
            'name': '4. 5 Trades @ 10% Capital No Cooldown (5 trades, 10% cap, 0 CD)',
            'max_trades': 5,
            'margin_pct': 0.10,
            'cooldown_bars': 0,
            'tag': '5trades_10pct_cd0'
        },
    ]

    results = []

    for sc in scenarios:
        print(f"Running simulation: {sc['name']}...")
        trades, ending_balance, cb_tripped, order_stats = run_scalping_simulation(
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
            cooldown_bars=sc['cooldown_bars'],
            tp_mult=None,
            be_mult=None,
            initial_equity=10.0,
            margin_pct=sc['margin_pct'],
            leverage=10.0,
            max_concurrent_trades=sc['max_trades'],
            compound=True,
            session_filter=True,
            session_start_ist='10:00',
            session_end_ist='20:00',
            session_close_eod=session_close_eod
        )

        m = calculate_scalping_metrics(trades, 10.0, ending_balance)
        
        # Save trades
        csv_filename = f"backtest_results/compare_{sc['tag']}_{start_date}_{duration_days}d.csv"
        if trades:
            tdf = pd.DataFrame(trades)
            tdf.to_csv(csv_filename, index=False)

        # Count exit reasons
        exit_counts = {}
        for t in trades:
            r = t.get('exit_reason', 'UNKNOWN')
            exit_counts[r] = exit_counts.get(r, 0) + 1

        # Win/Loss amounts
        wins = [t for t in trades if t['net_pnl'] > 0]
        losses = [t for t in trades if t['net_pnl'] <= 0]
        avg_win = (sum(t['net_pnl'] for t in wins) / len(wins)) if wins else 0.0
        avg_loss = (sum(t['net_pnl'] for t in losses) / len(losses)) if losses else 0.0

        res = {
            'Scenario': sc['name'],
            'Max Trades': sc['max_trades'],
            'Margin %': f"{int(sc['margin_pct']*100)}%",
            'Cooldown': f"{sc['cooldown_bars']}m" if sc['cooldown_bars'] > 0 else 'None',
            'Ending Balance': f"${ending_balance:.2f}",
            'Net Profit': f"${m['net_profit']:+.2f}",
            'ROI %': f"{m['roi_pct']:+.1f}%",
            'Win Rate': f"{m['win_rate']:.1f}%",
            'Total Trades': m['total_trades'],
            'Wins': m['wins'],
            'Losses': m['losses'],
            'Profit Factor': f"{m['profit_factor']:.2f}",
            'Max DD %': f"{m['max_dd_pct']:.1f}%",
            'Avg Win': f"${avg_win:+.2f}",
            'Avg Loss': f"${avg_loss:+.2f}",
            'Total Fees': f"${m['total_fees']:.2f}",
            'Total Friction': f"${m['total_friction']:.2f}",
            'Avg Hold (mins)': f"{m['avg_bars_held']:.1f}",
            'Orders Placed': order_stats['orders_placed'],
            'Orders Filled': order_stats['orders_filled'],
            'Exit: Trail': exit_counts.get('TRAIL_SLOW', 0),
            'Exit: Macro': exit_counts.get('HTF_FLIP', 0),
            'Exit: EOD': exit_counts.get('SESSION_EOD', 0),
            'Exit: SL': exit_counts.get('HARD_STOP_LOSS', 0),
            'raw_ending_balance': ending_balance,
            'raw_net_profit': m['net_profit'],
            'raw_roi': m['roi_pct'],
            'raw_win_rate': m['win_rate'],
            'raw_total_trades': m['total_trades'],
            'raw_pf': m['profit_factor'],
            'raw_max_dd': m['max_dd_pct']
        }
        results.append(res)

    res_df = pd.DataFrame(results)
    print("\n" + "="*120)
    print(f"📊 COMPREHENSIVE PERFORMANCE COMPARISON ({start_date} for {duration_days}d | Direction: {direction.upper()})")
    print("="*120)
    display_cols = [
        'Scenario', 'Ending Balance', 'Net Profit', 'ROI %', 'Win Rate',
        'Total Trades', 'Profit Factor', 'Max DD %', 'Avg Win', 'Avg Loss',
        'Total Fees', 'Exit: Trail', 'Exit: Macro', 'Exit: EOD', 'Exit: SL'
    ]
    print(res_df[display_cols].to_string(index=False))
    print("="*120)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--start_date', type=str, default='2026-09-01')
    parser.add_argument('--duration', type=str, default='19d')
    parser.add_argument('--direction', type=str, default='long')
    args = parser.parse_args()
    run_all_comparisons(start_date=args.start_date, duration=args.duration, direction=args.direction)
