#!/usr/bin/env python3
"""
Diagnostic script to test filters for achieving >= 70% win rate while preserving dollar profit.
Tests:
1. Baseline (Current 1m Dual Supertrend)
2. Breakeven Ratchet (Move SL to entry + fee when profit reaches X%)
3. Trend Freshness (Only enter within N bars of HTF or LTF trend flip)
4. ADX / Trend Strength Filter
5. EMA Trend Filter (e.g. 1m EMA 50 / 200 or 5m EMA)
6. Minimum SL Distance tuning (e.g. 0.40%, 0.50% vs 0.30%)
7. Optimized TP target with BE protection
"""

import os
import sys
import time
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timezone

# Ensure project root in sys.path
sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')

from importlib import import_module
mod = import_module("1min")
load_or_fetch_1m_universe = getattr(mod, "load_or_fetch_1m_universe")
compute_supertrend = getattr(mod, "compute_supertrend")
compute_all_indicators_mtf = getattr(mod, "compute_all_indicators_mtf")
run_scalping_simulation = getattr(mod, "run_scalping_simulation")

def run_test():
    start_date_str = "2026-09-01"
    duration_days = 23
    universe_size = 30
    
    print("=" * 80)
    print("🔬 WIN RATE OPTIMIZATION LAB (Target: >= 70% Win Rate with High Net Profit)")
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
    
    results = []
    
    # Define test matrix
    configs = [
        # (Name, tp_pct, tp_mult, be_mult, min_sl_dist, cooldown)
        ("Baseline (Fixed 1.0% TP, No BE)", 0.010, None, None, 0.30, 15),
        ("2x SL TP (1:2 R:R, No BE)", None, 2.0, None, 0.30, 15),
        ("1.5x SL TP (1:1.5 R:R, No BE)", None, 1.5, None, 0.30, 15),
        ("Fixed 1.0% TP + BE @ 0.6R", 0.010, None, 0.6, 0.30, 15),
        ("Fixed 1.0% TP + BE @ 0.8R", 0.010, None, 0.8, 0.30, 15),
        ("Fixed 1.0% TP + BE @ 1.0R", 0.010, None, 1.0, 0.30, 15),
        ("2x SL TP + BE @ 0.8R", None, 2.0, 0.8, 0.30, 15),
        ("2x SL TP + BE @ 1.0R", None, 2.0, 1.0, 0.30, 15),
        ("Fixed 1.0% TP + Min SL 0.40%", 0.010, None, None, 0.40, 15),
        ("Fixed 1.0% TP + Min SL 0.50%", 0.010, None, None, 0.50, 15),
        ("Fixed 1.0% TP + Min SL 0.50% + BE @ 0.8R", 0.010, None, 0.8, 0.50, 15),
        ("2x SL TP + Min SL 0.40% + BE @ 0.8R", None, 2.0, 0.8, 0.40, 15),
        ("2x SL TP + Min SL 0.50% + BE @ 1.0R", None, 2.0, 1.0, 0.50, 15),
        ("Fixed 0.8% TP + BE @ 0.5R", 0.008, None, 0.5, 0.30, 15),
        ("Fixed 1.2% TP + BE @ 0.8R", 0.012, None, 0.8, 0.30, 15),
    ]
    
    for name, tp_pct, tp_mult, be_mult, min_sl_dist, cooldown in configs:
        trades, ending_balance, cb_tripped, order_stats = run_scalping_simulation(
            symbol_records=symbol_records,
            start_ms=start_ms,
            end_ms=end_ms,
            ltf_mins=1,
            top_n=10,
            min_turnover=3_000_000,
            poll_interval_mins=15,
            direction='both',
            catastrophic_sl_pct=None,
            min_sl_dist_pct=min_sl_dist,
            cooldown_bars=cooldown,
            split_tp=False,
            tp_pct=tp_pct,
            tp_mult=tp_mult,
            be_mult=be_mult,
            initial_equity=10.0,
            margin_pct=0.10,
            leverage=10.0,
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
        be_trades = sum(1 for t in trades if t['net_pnl'] == 0)
        win_rate = (wins / n_trades) * 100.0
        roi_pct = ((ending_balance - 10.0) / 10.0) * 100.0
        
        gross_profit = sum(t['net_pnl'] for t in trades if t['net_pnl'] > 0)
        gross_loss = abs(sum(t['net_pnl'] for t in trades if t['net_pnl'] < 0))
        pf = (gross_profit / gross_loss) if gross_loss > 0 else 999.0
        
        # Max Drawdown
        balances = [10.0] + [t['ending_balance'] for t in trades]
        peak = balances[0]
        max_dd = 0.0
        for b in balances:
            if b > peak:
                peak = b
            dd = (peak - b) / peak * 100.0 if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd
                
        results.append({
            'Config': name,
            'Trades': n_trades,
            'Win Rate (%)': round(win_rate, 1),
            'Ending Equity ($)': round(ending_balance, 2),
            'ROI (%)': round(roi_pct, 1),
            'Profit Factor': round(pf, 2),
            'Max DD (%)': round(max_dd, 1),
            'Wins': wins,
            'Losses': losses
        })
        print(f"✅ {name:<42} | Trades: {n_trades:<4} | WinRate: {win_rate:5.1f}% | Equity: ${ending_balance:6.2f} (+{roi_pct:6.1f}%) | PF: {pf:4.2f} | MaxDD: {max_dd:4.1f}%")

    res_df = pd.DataFrame(results)
    out_csv = "/media/loki/New Volume6/repos/supertrend/backtest_results/winrate_optimization_matrix.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\n💾 Results exported to: {out_csv}")

if __name__ == '__main__':
    run_test()
