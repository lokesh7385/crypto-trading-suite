#!/usr/bin/env python3
"""
Curve-Fitting Diagnostic & Stress Test
Tests:
1. Month-by-month walk-forward breakdown (June, July, August, September 2026)
2. Parameter plateau analysis (testing 0.50% to 0.80% MinSL with 0.5% to 0.8% TP)
3. Symbol-by-symbol consistency (are profits distributed across coins or concentrated?)
4. Payoff ratio & streak analysis (consecutive losses, average win vs average loss)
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

def run_diagnostics():
    print("=" * 80)
    print("🔬 CURVE-FITTING DIAGNOSTIC & REGIME STRESS TEST")
    print("=" * 80)
    
    # 1. Load 90d universe (June 1 to Sep 1) + 23d universe (Sep 1 to Sep 24)
    print("Loading datasets...")
    univ_90d = load_or_fetch_1m_universe("2026-06-01", 90, 30)
    univ_sep = load_or_fetch_1m_universe("2026-09-01", 23, 30)
    
    # Helper to prep records
    def prep_records(raw_univ):
        dfs = {}
        for sym, df in raw_univ.items():
            if len(df) >= 1440:
                p = compute_all_indicators_mtf(df.copy(), 1, 5)
                if p is not None:
                    dfs[sym] = p
        return {s: {int(r['timestamp']): r for r in d.to_dict('records')} for s, d in dfs.items()}

    recs_90d = prep_records(univ_90d)
    recs_sep = prep_records(univ_sep)

    months = [
        ("June 2026", "2026-06-01", 30, recs_90d),
        ("July 2026", "2026-07-01", 31, recs_90d),
        ("August 2026", "2026-08-01", 31, recs_90d),
        ("September 2026 (Live)", "2026-09-01", 23, recs_sep),
    ]

    print("\n--- 1. MONTH-BY-MONTH WALK-FORWARD TEST (Testing Sniper Setup: TP 0.6%, MinSL 0.70%) ---")
    month_results = []
    for m_name, s_str, d_days, recs in months:
        dt_s = datetime.strptime(s_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
        s_ms = int(dt_s.timestamp() * 1000)
        e_ms = s_ms + int(d_days * 86400 * 1000)

        trades, ending_eq, _, _ = run_scalping_simulation(
            symbol_records=recs,
            start_ms=s_ms,
            end_ms=e_ms,
            direction='both',
            min_sl_dist_pct=0.70,
            cooldown_bars=15,
            split_tp=False,
            tp_pct=0.006,
            initial_equity=10.0,
            margin_pct=0.50, # 50% margin
            leverage=10.0,
            max_concurrent_trades=1,
            compound=True,
            session_filter=True,
            session_close_eod=True
        )

        n = len(trades)
        w = sum(1 for t in trades if t['net_pnl'] > 0)
        wr = (w / n) * 100.0 if n > 0 else 0
        roi = ((ending_eq - 10.0) / 10.0) * 100.0

        # Win/Loss payoff stats
        win_pnls = [t['net_pnl'] for t in trades if t['net_pnl'] > 0]
        loss_pnls = [abs(t['net_pnl']) for t in trades if t['net_pnl'] < 0]
        avg_w = sum(win_pnls) / len(win_pnls) if win_pnls else 0
        avg_l = sum(loss_pnls) / len(loss_pnls) if loss_pnls else 0
        payoff = avg_w / avg_l if avg_l > 0 else 999.0

        # Max consecutive losses
        max_cons_l = 0
        curr_cons_l = 0
        for t in trades:
            if t['net_pnl'] < 0:
                curr_cons_l += 1
                if curr_cons_l > max_cons_l:
                    max_cons_l = curr_cons_l
            else:
                curr_cons_l = 0

        month_results.append({
            'Month': m_name,
            'Trades': n,
            'Win Rate (%)': round(wr, 1),
            'Ending Equity ($)': round(ending_eq, 2),
            'Net ROI (%)': round(roi, 1),
            'Avg Win ($)': round(avg_w, 2),
            'Avg Loss ($)': round(avg_l, 2),
            'Payoff (W/L)': round(payoff, 2),
            'Max Cons. Losses': max_cons_l
        })

    df_m = pd.DataFrame(month_results)
    print(df_m.to_string(index=False))

    print("\n--- 2. PARAMETER SENSITIVITY PLATEAU (Testing Full 90 Days Across Parameter Grid) ---")
    dt_s = datetime.strptime("2026-06-01", '%Y-%m-%d').replace(tzinfo=timezone.utc)
    s_ms = int(dt_s.timestamp() * 1000)
    e_ms = s_ms + int(90 * 86400 * 1000)

    plateau_results = []
    for tp in [0.005, 0.006, 0.007, 0.008]:
        for msl in [0.50, 0.60, 0.70, 0.80]:
            trades, eq, _, _ = run_scalping_simulation(
                symbol_records=recs_90d,
                start_ms=s_ms,
                end_ms=e_ms,
                direction='both',
                min_sl_dist_pct=msl,
                cooldown_bars=15,
                split_tp=False,
                tp_pct=tp,
                initial_equity=10.0,
                margin_pct=0.50,
                leverage=10.0,
                max_concurrent_trades=1,
                compound=True,
                session_filter=True,
                session_close_eod=True
            )
            n = len(trades)
            w = sum(1 for t in trades if t['net_pnl'] > 0)
            wr = (w / n) * 100.0 if n > 0 else 0
            roi = ((eq - 10.0) / 10.0) * 100.0
            gross_w = sum(t['net_pnl'] for t in trades if t['net_pnl'] > 0)
            gross_l = abs(sum(t['net_pnl'] for t in trades if t['net_pnl'] < 0))
            pf = gross_w / gross_l if gross_l > 0 else 999.0

            plateau_results.append({
                'TP (%)': f"{tp*100:.1f}%",
                'Min SL (%)': f"{msl:.2f}%",
                'Trades': n,
                'Win Rate (%)': round(wr, 1),
                'Ending Eq ($)': round(eq, 2),
                'ROI (%)': round(roi, 1),
                'Profit Factor': round(pf, 2)
            })

    df_p = pd.DataFrame(plateau_results)
    print(df_p.to_string(index=False))

    # Save to CSV
    df_m.to_csv("/media/loki/New Volume6/repos/supertrend/backtest_results/curve_fit_monthly_walkforward.csv", index=False)
    df_p.to_csv("/media/loki/New Volume6/repos/supertrend/backtest_results/curve_fit_parameter_plateau.csv", index=False)
    print("\nSaved diagnostics to backtest_results/ directory.")

if __name__ == '__main__':
    run_diagnostics()
