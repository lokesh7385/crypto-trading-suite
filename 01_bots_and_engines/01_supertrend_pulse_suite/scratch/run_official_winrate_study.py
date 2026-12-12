#!/usr/bin/env python3
"""
Systematic Win Rate Optimizer using official run_scalping_simulation
Testing:
1. TP targets: 0.5%, 0.6%, 0.7%, 0.8%, 0.9%, 1.0%, 1.2%, 1.5%
2. TP R:R: 0.8R, 1.0R, 1.2R, 1.5R, 2.0R
3. Min SL Distance: 0.30%, 0.40%, 0.50%, 0.60%, 0.70%, 0.80%
4. Sizing: 10% (5 trades), 20% (3 trades), 30% (2 trades), 50% (1 trade), 92% (1 trade)
Goal: Win Rate >= 70%, Net Dollar Profit >= $42.38 (Baseline).
"""

import os
import sys
import pickle
import pandas as pd
from datetime import datetime, timezone

sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')

from importlib import import_module
mod = import_module("1min")
load_or_fetch_1m_universe = getattr(mod, "load_or_fetch_1m_universe")
compute_all_indicators_mtf = getattr(mod, "compute_all_indicators_mtf")
run_scalping_simulation = getattr(mod, "run_scalping_simulation")

def run_study():
    start_date_str = "2026-09-01"
    duration_days = 23
    universe_size = 30
    
    print("=" * 80)
    print("🎯 WIN RATE >= 70% OPTIMIZATION STUDY")
    print("=" * 80)
    
    universe_raw = load_or_fetch_1m_universe(
        start_date_str=start_date_str,
        duration_days=duration_days,
        universe_size=universe_size
    )
    
    dfs_by_symbol = {}
    for sym, raw_df in universe_raw.items():
        if len(raw_df) >= 1440:
            df_proc = compute_all_indicators_mtf(raw_df.copy(), ltf_mins=1, htf_mins=5)
            if df_proc is not None:
                dfs_by_symbol[sym] = df_proc

    symbol_records = {
        sym: {int(r['timestamp']): r for r in df.to_dict('records')}
        for sym, df in dfs_by_symbol.items()
    }
    
    dt_start = datetime.strptime(start_date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    start_ms = int(dt_start.timestamp() * 1000)
    end_ms = start_ms + int(duration_days * 86400 * 1000)

    # Baseline configuration:
    # 1.0% TP, min_sl_dist 0.30%, margin 10%, 5 trades
    print("\nRunning baseline test...")
    base_trades, base_eq, _, _ = run_scalping_simulation(
        symbol_records=symbol_records,
        start_ms=start_ms,
        end_ms=end_ms,
        ltf_mins=1,
        top_n=10,
        direction='both',
        min_sl_dist_pct=0.30,
        cooldown_bars=15,
        split_tp=False,
        tp_pct=0.010,
        initial_equity=10.0,
        margin_pct=0.10,
        leverage=10.0,
        max_concurrent_trades=5,
        compound=True,
        session_filter=True,
        session_start_ist='10:00',
        session_end_ist='20:00',
        session_close_eod=True
    )
    base_wr = (sum(1 for t in base_trades if t['net_pnl'] > 0) / len(base_trades)) * 100.0
    print(f"📊 Baseline: Trades={len(base_trades)}, WR={base_wr:.1f}%, Equity=${base_eq:.2f}\n")

    grid = []
    
    # 1. Test different TP targets with min_sl_dist filters (5 trades @ 10% margin)
    for tp in [0.005, 0.006, 0.007, 0.008, 0.009, 0.010]:
        for msl in [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
            grid.append({
                'tp_pct': tp,
                'tp_mult': None,
                'msl': msl,
                'margin_pct': 0.10,
                'max_trades': 5,
                'desc': f"TP {tp*100:.1f}% | MinSL {msl:.2f}% | 5trd@10%"
            })

    # 2. Test R:R based TP targets (tp_mult)
    for mult in [0.8, 1.0, 1.2, 1.5, 2.0]:
        for msl in [0.30, 0.40, 0.50, 0.60, 0.70]:
            grid.append({
                'tp_pct': None,
                'tp_mult': mult,
                'msl': msl,
                'margin_pct': 0.10,
                'max_trades': 5,
                'desc': f"TP {mult}R | MinSL {msl:.2f}% | 5trd@10%"
            })

    # 3. Test High-Winrate Candidate Sizing (2 trades @ 25%, 1 trade @ 50%, 1 trade @ 92%)
    for tp in [0.005, 0.006, 0.007, 0.008]:
        for msl in [0.40, 0.50, 0.60, 0.70]:
            for m_pct, m_trd in [(0.25, 2), (0.50, 1), (0.92, 1)]:
                grid.append({
                    'tp_pct': tp,
                    'tp_mult': None,
                    'msl': msl,
                    'margin_pct': m_pct,
                    'max_trades': m_trd,
                    'desc': f"TP {tp*100:.1f}% | MinSL {msl:.2f}% | {m_trd}trd@{int(m_pct*100)}%"
                })

    print(f"Total configurations to evaluate: {len(grid)}")
    
    results = []
    winners_70 = []

    for idx, cfg in enumerate(grid, 1):
        trades, ending_balance, _, _ = run_scalping_simulation(
            symbol_records=symbol_records,
            start_ms=start_ms,
            end_ms=end_ms,
            ltf_mins=1,
            top_n=10,
            direction='both',
            min_sl_dist_pct=cfg['msl'],
            cooldown_bars=15,
            split_tp=False,
            tp_pct=cfg['tp_pct'],
            tp_mult=cfg['tp_mult'],
            initial_equity=10.0,
            margin_pct=cfg['margin_pct'],
            leverage=10.0,
            max_concurrent_trades=cfg['max_trades'],
            compound=True,
            session_filter=True,
            session_start_ist='10:00',
            session_end_ist='20:00',
            session_close_eod=True
        )

        n_trades = len(trades)
        if n_trades == 0:
            continue

        wins = sum(1 for t in trades if t['net_pnl'] > 0)
        losses = sum(1 for t in trades if t['net_pnl'] < 0)
        wr = (wins / n_trades) * 100.0
        roi = ((ending_balance - 10.0) / 10.0) * 100.0

        gross_profit = sum(t['net_pnl'] for t in trades if t['net_pnl'] > 0)
        gross_loss = abs(sum(t['net_pnl'] for t in trades if t['net_pnl'] < 0))
        pf = (gross_profit / gross_loss) if gross_loss > 0 else 999.0

        balances = [10.0] + [t['ending_balance'] for t in trades]
        peak = balances[0]
        max_dd = 0.0
        for b in balances:
            if b > peak:
                peak = b
            dd = (peak - b) / peak * 100.0 if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd

        rec = {
            'Config': cfg['desc'],
            'Trades': n_trades,
            'Win Rate (%)': round(wr, 1),
            'Ending Equity ($)': round(ending_balance, 2),
            'ROI (%)': round(roi, 1),
            'Profit Factor': round(pf, 2),
            'Max DD (%)': round(max_dd, 1),
            'Wins': wins,
            'Losses': losses
        }
        results.append(rec)

        if wr >= 70.0:
            winners_70.append(rec)
            print(f"🔥 [70%+ WR] {cfg['desc']:<50} | Trd: {n_trades:<4} | WR: {wr:5.1f}% | Equity: ${ending_balance:7.2f} (+{roi:6.1f}%) | PF: {pf:4.2f} | DD: {max_dd:4.1f}%")

    df = pd.DataFrame(results)
    df.to_csv("/media/loki/New Volume6/repos/supertrend/backtest_results/winrate_study_results.csv", index=False)

    print("\n" + "=" * 90)
    print("🏆 ALL CONFIGURATIONS WITH WIN RATE >= 70.0% (Sorted by Ending Equity):")
    print("=" * 90)
    if winners_70:
        df_70 = pd.DataFrame(winners_70).sort_values(by='Ending Equity ($)', ascending=False)
        print(df_70.to_string(index=False))
        df_70.to_csv("/media/loki/New Volume6/repos/supertrend/backtest_results/top_70pct_winrate_ranked.csv", index=False)
    else:
        print("No configurations hit >= 70% win rate. Showing top 15 by Win Rate:")
        top_wr = df.sort_values(by='Win Rate (%)', ascending=False).head(15)
        print(top_wr.to_string(index=False))

if __name__ == '__main__':
    run_study()
