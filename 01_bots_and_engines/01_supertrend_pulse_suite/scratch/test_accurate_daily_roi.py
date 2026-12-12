#!/usr/bin/env python3
"""
Test accurate daily ROI using run_scalping_simulation directly from 1min.py.
Locks in TP = 0.60% (fixed) and tests various capital allocation & frequency models.
"""
import os
import sys
import gc
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timezone

sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')
import importlib
one_min = importlib.import_module('1min')
from strategy_hybrid_supertrend_ema_kama import build_hybrid_indicators, apply_mode_filter

def test_daily_roi():
    cache_path = 'data_cache/pit_universe_1m_2026-09-01_23d_30syms.pkl'
    print(f"Loading {cache_path}...")
    with open(cache_path, 'rb') as f:
        pkg = pickle.load(f)
    raw_data = pkg['data']

    print("Building hybrid indicators...")
    base_recs = {}
    for sym, df in list(raw_data.items()):
        res = build_hybrid_indicators(df)
        if res is not None:
            base_recs[sym] = {int(r['timestamp']): r for r in res.to_dict('records')}
    del raw_data, pkg
    gc.collect()

    print("Applying Triple Stack mode filter...")
    apply_mode_filter(base_recs, mode='triple_stack')

    s_ms = int(datetime.strptime('2026-09-01', "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)
    e_ms = s_ms + int(23 * 86400 * 1000)

    configs = [
        {
            'name': '1. Baseline: 5 Slots @ 10% Margin (15m CD, 10h Session)',
            'slots': 5, 'margin': 0.10, 'cd': 15, 'loss_cd': 30, 'session': True
        },
        {
            'name': '2. High-Freq Baseline: 5 Slots @ 10% Margin (5m CD, 10h Session)',
            'slots': 5, 'margin': 0.10, 'cd': 5, 'loss_cd': 15, 'session': True
        },
        {
            'name': '3. Dual Slot: 2 Slots @ 45% Margin (15m CD, 10h Session)',
            'slots': 2, 'margin': 0.45, 'cd': 15, 'loss_cd': 30, 'session': True
        },
        {
            'name': '4. Dual Slot Turbo: 2 Slots @ 45% Margin (5m CD, 10h Session)',
            'slots': 2, 'margin': 0.45, 'cd': 5, 'loss_cd': 15, 'session': True
        },
        {
            'name': '5. Sniper: 1 Slot @ 80% Margin (15m CD, 10h Session)',
            'slots': 1, 'margin': 0.80, 'cd': 15, 'loss_cd': 30, 'session': True
        },
        {
            'name': '6. Sniper Turbo: 1 Slot @ 80% Margin (5m CD, 10h Session)',
            'slots': 1, 'margin': 0.80, 'cd': 5, 'loss_cd': 15, 'session': True
        },
        {
            'name': '7. Full Margin: 1 Slot @ 95% Margin (5m CD, 10h Session)',
            'slots': 1, 'margin': 0.95, 'cd': 5, 'loss_cd': 15, 'session': True
        },
        {
            'name': '8. 24-Hour Dual Turbo: 2 Slots @ 45% Margin (5m CD, 24h)',
            'slots': 2, 'margin': 0.45, 'cd': 5, 'loss_cd': 15, 'session': False
        },
        {
            'name': '9. 24-Hour Sniper Turbo: 1 Slot @ 80% Margin (5m CD, 24h)',
            'slots': 1, 'margin': 0.80, 'cd': 5, 'loss_cd': 15, 'session': False
        },
    ]

    summary_rows = []
    for cfg in configs:
        print(f"\nEvaluating: {cfg['name']}...")
        trades, ending_balance, _, order_stats = one_min.run_scalping_simulation(
            symbol_records=base_recs,
            start_ms=s_ms,
            end_ms=e_ms,
            ltf_mins=1,
            top_n=10,
            direction='long',
            min_sl_dist_pct=0.30,
            cooldown_bars=cfg['cd'],
            loss_cooldown_bars=cfg['loss_cd'],
            tp_pct=0.006,  # Locked in TP = 0.60%
            initial_equity=10.0,
            margin_pct=cfg['margin'],
            leverage=10.0,
            max_concurrent_trades=cfg['slots'],
            compound=True,
            session_filter=cfg['session'],
            session_start_ist='10:00',
            session_end_ist='20:00',
            session_close_eod=True,
            maker_fee_rate=0.0002,
            taker_fee_rate=0.00055,
            normal_slippage=0.0002,
            sl_slippage=0.0005,
            funding_rate_8h=0.0001,
            max_notional=100000.0  # allow full compounding without clamp
        )

        if not trades:
            print("No trades executed.")
            continue

        wins = [t for t in trades if t['net_pnl'] > 0]
        wr = len(wins) / len(trades) * 100.0
        gw = sum(t['net_pnl'] for t in wins)
        gl = abs(sum(t['net_pnl'] for t in trades if t['net_pnl'] < 0))
        pf = gw / gl if gl > 0 else 999.0

        # Equity curve & overall Max Drawdown
        bals = [10.0] + [t['ending_balance'] for t in trades]
        peak = bals[0]
        max_dd = 0.0
        for b in bals:
            if b > peak:
                peak = b
            dd = (peak - b) / peak * 100.0 if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd

        # Daily analysis: group trades by IST date
        df_t = pd.DataFrame(trades)
        df_t['date'] = df_t['exit_time_ist'].astype(str).str[:10]
        
        # Calculate daily starting balance and daily ROI
        # For each date, find start balance (ending balance of last trade before this date or 10.0)
        daily_records = []
        for d, grp in df_t.groupby('date'):
            day_pnl = grp['net_pnl'].sum()
            first_idx = grp.index[0]
            start_b = bals[first_idx] # starting balance before first trade of the day
            day_roi = (day_pnl / start_b) * 100.0 if start_b > 0 else 0.0
            day_wins = len(grp[grp['net_pnl'] > 0])
            day_trades_cnt = len(grp)
            
            # Day drawdown
            day_bals = [start_b] + grp['ending_balance'].tolist()
            d_peak = day_bals[0]
            d_dd = 0.0
            for db in day_bals:
                if db > d_peak:
                    d_peak = db
                ddd = (d_peak - db) / d_peak * 100.0 if d_peak > 0 else 0.0
                if ddd > d_dd:
                    d_dd = ddd

            daily_records.append({
                'date': d,
                'trades': day_trades_cnt,
                'wins': day_wins,
                'pnl': day_pnl,
                'start_b': start_b,
                'day_roi': day_roi,
                'day_dd': d_dd
            })

        df_daily = pd.DataFrame(daily_records)
        avg_d_roi = df_daily['day_roi'].mean()
        best_d_roi = df_daily['day_roi'].max()
        worst_d_roi = df_daily['day_roi'].min()
        green_days_pct = len(df_daily[df_daily['day_roi'] > 0]) / len(df_daily) * 100.0
        days_50_plus = len(df_daily[df_daily['day_roi'] >= 50.0]) / len(df_daily) * 100.0
        days_30_plus = len(df_daily[df_daily['day_roi'] >= 30.0]) / len(df_daily) * 100.0
        days_20_plus = len(df_daily[df_daily['day_roi'] >= 20.0]) / len(df_daily) * 100.0
        days_10_plus = len(df_daily[df_daily['day_roi'] >= 10.0]) / len(df_daily) * 100.0
        total_roi = (ending_balance - 10.0) / 10.0 * 100.0

        print(f"Trades: {len(trades)} | WR: {wr:.1f}% | PF: {pf:.2f} | Total ROI: {total_roi:+.1f}% | Max DD: {max_dd:.1f}%")
        print(f"Avg Daily ROI: {avg_d_roi:+.1f}% | Best Day ROI: {best_d_roi:+.1f}% | Worst Day: {worst_d_roi:+.1f}% | Green Days: {green_days_pct:.1f}%")
        print(f"Days >= 50%: {days_50_plus:.1f}% | Days >= 30%: {days_30_plus:.1f}% | Days >= 20%: {days_20_plus:.1f}% | Days >= 10%: {days_10_plus:.1f}%")

        summary_rows.append({
            'Config': cfg['name'],
            'Trades': len(trades),
            'Win Rate (%)': round(wr, 1),
            'Profit Factor': round(pf, 2),
            'Total ROI (%)': round(total_roi, 1),
            'Max DD (%)': round(max_dd, 1),
            'Avg Daily ROI (%)': round(avg_d_roi, 1),
            'Best Day ROI (%)': round(best_d_roi, 1),
            'Worst Day ROI (%)': round(worst_d_roi, 1),
            'Green Days (%)': round(green_days_pct, 1),
            'Days >= 50% ROI (%)': round(days_50_plus, 1),
            'Days >= 30% ROI (%)': round(days_30_plus, 1),
            'Days >= 20% ROI (%)': round(days_20_plus, 1),
            'Days >= 10% ROI (%)': round(days_10_plus, 1),
        })

    df_res = pd.DataFrame(summary_rows)
    print("\n" + "="*110)
    print("FINAL SUMMARY - 23-DAY SEPTEMBER 2026")
    print("="*110)
    print(df_res.to_string(index=False))
    df_res.to_csv('backtest_results/accurate_daily_roi_study_23d.csv', index=False)
    print("Saved to backtest_results/accurate_daily_roi_study_23d.csv")

if __name__ == '__main__':
    test_daily_roi()
