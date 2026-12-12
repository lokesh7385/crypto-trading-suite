#!/usr/bin/env python3
"""
Comprehensive Point-in-Time Backtest of Hybrid Strategy with Take Profit Variants
===================================================================================
Models full live exchange execution fidelity:
- 0.02% Maker fee on limit entries
- 0.055% Taker fee on market exits
- 0.02% Exit slippage on normal stops / TPs
- 0.05% Catastrophic stop slippage
- 8h Funding drag (0.01% / 8h)
- Realistic order placement / cancellation / resync queue
- 10:00 AM - 8:00 PM IST session with EOD close
- 15-minute post-trade cooldown
- 5 concurrent positions @ 10% margin, 10x leverage, compounding

Tested TP Variants:
1. Fixed TP: 0.4%, 0.5%, 0.6%, 0.7%, 0.8%, 1.0%
2. Fixed Risk:Reward (R:R): 1:1.0, 1:1.5, 1:2.0
3. Breakeven Ratchet: Arm at 1.0R, move SL to entry + 0.05% (covers fees), trail ST_Slow
4. Trailing Take Profit (Peak Callback):
   - Trigger +0.50%, Callback 0.20%
   - Trigger +0.60%, Callback 0.20%
   - Trigger +0.70%, Callback 0.25%
   - Trigger +1.00%, Callback 0.30%
5. Dynamic Split TP:
   - 50% @ 0.5% + 50% @ 1.5% (with Breakeven on remainder)
   - 50% @ 0.6% + 50% @ 2.0% (with Breakeven on remainder)
   - 50% @ 1.0% + 50% @ 3.0% (with Breakeven on remainder)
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
run_scalping_simulation = one_min.run_scalping_simulation

from strategy_hybrid_supertrend_ema_kama import build_hybrid_indicators, apply_mode_filter


def eval_tp_variant(base_recs, s_ms, e_ms, name, tp_kwargs):
    trades, ending_balance, _, order_stats = run_scalping_simulation(
        symbol_records=base_recs,
        start_ms=s_ms,
        end_ms=e_ms,
        ltf_mins=1,
        top_n=10,
        direction='long',
        min_sl_dist_pct=0.30,
        cooldown_bars=15,
        initial_equity=10.0,
        margin_pct=0.10,
        leverage=10.0,
        max_concurrent_trades=5,
        compound=True,
        session_filter=True,
        session_start_ist='10:00',
        session_end_ist='20:00',
        session_close_eod=True,
        maker_fee_rate=0.0002,
        taker_fee_rate=0.00055,
        normal_slippage=0.0002,
        sl_slippage=0.0005,
        funding_rate_8h=0.0001,
        **tp_kwargs
    )
    if not trades:
        return None

    wins = [t for t in trades if t['net_pnl'] > 0]
    wr = len(wins) / len(trades) * 100.0
    gw = sum(t['net_pnl'] for t in wins)
    gl = abs(sum(t['net_pnl'] for t in trades if t['net_pnl'] < 0))
    pf = gw / gl if gl > 0 else 999.0

    bals = [10.0] + [t['ending_balance'] for t in trades]
    peak = bals[0]
    max_dd = 0.0
    for b in bals:
        if b > peak:
            peak = b
        dd = (peak - b) / peak * 100.0 if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

    df_t = pd.DataFrame(trades)
    df_t['date'] = df_t['exit_time_ist'].astype(str).str[:10]
    daily = df_t.groupby('date')['net_pnl'].sum()
    green = len(daily[daily > 0])
    tot_days = len(daily)
    green_pct = green / tot_days * 100.0 if tot_days > 0 else 0.0
    roi_pct = (ending_balance - 10.0) / 10.0 * 100.0

    return {
        'TP Variant': name,
        'Trades': len(trades),
        'Win Rate (%)': round(wr, 1),
        'Profit Factor': round(pf, 2),
        'Ending Equity ($)': round(ending_balance, 2),
        'ROI (%)': round(roi_pct, 1),
        'Max DD (%)': round(max_dd, 2),
        'Green Days (%)': round(green_pct, 1),
        'Green Ratio': f"{green}/{tot_days}"
    }


def main():
    tp_configurations = [
        # 1. Fixed TP Variants
        ("Fixed TP 0.40%", {'tp_pct': 0.004, 'split_tp': False}),
        ("Fixed TP 0.50% (Baseline)", {'tp_pct': 0.005, 'split_tp': False}),
        ("Fixed TP 0.60%", {'tp_pct': 0.006, 'split_tp': False}),
        ("Fixed TP 0.70%", {'tp_pct': 0.007, 'split_tp': False}),
        ("Fixed TP 0.80%", {'tp_pct': 0.008, 'split_tp': False}),
        ("Fixed TP 1.00%", {'tp_pct': 0.010, 'split_tp': False}),

        # 2. Fixed Risk:Reward (R:R) Variants
        ("Fixed R:R 1:1.0", {'tp_mult': 1.0, 'tp_pct': None, 'split_tp': False}),
        ("Fixed R:R 1:1.5", {'tp_mult': 1.5, 'tp_pct': None, 'split_tp': False}),
        ("Fixed R:R 1:2.0", {'tp_mult': 2.0, 'tp_pct': None, 'split_tp': False}),

        # 3. Breakeven Ratchet (Trail ST_Slow with BE lock at 1.0R)
        ("Breakeven Ratchet (1.0R BE Lock + Trail SL)", {'tp_pct': None, 'be_mult': 1.0, 'split_tp': False}),

        # 4. Trailing Take Profit (Peak Callback)
        ("Trailing TP: +0.50% Trig / 0.20% Callback", {'tp_pct': None, 'trailing_tp_trigger': 0.005, 'trailing_tp_pullback': 0.002, 'split_tp': False}),
        ("Trailing TP: +0.60% Trig / 0.20% Callback", {'tp_pct': None, 'trailing_tp_trigger': 0.006, 'trailing_tp_pullback': 0.002, 'split_tp': False}),
        ("Trailing TP: +0.70% Trig / 0.25% Callback", {'tp_pct': None, 'trailing_tp_trigger': 0.007, 'trailing_tp_pullback': 0.0025, 'split_tp': False}),
        ("Trailing TP: +1.00% Trig / 0.30% Callback", {'tp_pct': None, 'trailing_tp_trigger': 0.010, 'trailing_tp_pullback': 0.003, 'split_tp': False}),

        # 5. Dynamic Split TP
        ("Split TP: 50% @ 0.5% + 50% @ 1.5%", {'split_tp': True, 'tp1_pct': 0.005, 'tp2_pct': 0.015, 'be_mult': 1.0}),
        ("Split TP: 50% @ 0.6% + 50% @ 2.0%", {'split_tp': True, 'tp1_pct': 0.006, 'tp2_pct': 0.020, 'be_mult': 1.0}),
        ("Split TP: 50% @ 1.0% + 50% @ 3.0%", {'split_tp': True, 'tp1_pct': 0.010, 'tp2_pct': 0.030, 'be_mult': 1.0}),
    ]

    # --- 1. 23-DAY LIVE SEPTEMBER 2026 BENCHMARK ---
    print("\n" + "="*110)
    print(" 🚀 BENCHMARK: 23-DAY SEPTEMBER 2026 (Live Regime) - TAKE PROFIT VARIANTS 🚀 ".center(110))
    print("="*110)

    print("Loading 23d universe...")
    with open('data_cache/pit_universe_1m_2026-09-01_23d_30syms.pkl', 'rb') as f:
        pkg_23 = pickle.load(f)
    raw_23 = pkg_23['data']

    print("Building 23d hybrid indicators...")
    base_recs_23 = {}
    while raw_23:
        sym, df = raw_23.popitem()
        res = build_hybrid_indicators(df)
        if res is not None:
            base_recs_23[sym] = {int(r['timestamp']): r for r in res.to_dict('records')}
    del raw_23, pkg_23
    gc.collect()

    # Apply winning Triple Stack Filter
    apply_mode_filter(base_recs_23, mode='triple_stack')

    s_23 = int(datetime(2026, 9, 1, tzinfo=timezone.utc).timestamp() * 1000)
    e_23 = s_23 + int(23 * 86400 * 1000)

    out_23 = []
    for name, kwargs in tp_configurations:
        print(f"Testing 23d: {name}...")
        res = eval_tp_variant(base_recs_23, s_23, e_23, name, kwargs)
        if res:
            out_23.append(res)
    df_23 = pd.DataFrame(out_23)
    print("\n" + df_23.sort_values(by='Max DD (%)').to_string(index=False))
    df_23.to_csv('backtest_results/hybrid_tp_variants_23d.csv', index=False)

    del base_recs_23
    gc.collect()

    # --- 2. 90-DAY JUNE-AUGUST 2026 BENCHMARK ---
    print("\n" + "="*110)
    print(" 🚀 BENCHMARK: 90-DAY JUNE-AUGUST 2026 (Multi-Regime) - TAKE PROFIT VARIANTS 🚀 ".center(110))
    print("="*110)

    print("Loading 90d universe...")
    with open('data_cache/pit_universe_1m_2026-06-01_90d_30syms.pkl', 'rb') as f:
        pkg_90 = pickle.load(f)
    raw_90 = pkg_90['data']

    print("Building 90d hybrid indicators...")
    base_recs_90 = {}
    while raw_90:
        sym, df = raw_90.popitem()
        res = build_hybrid_indicators(df)
        if res is not None:
            base_recs_90[sym] = {int(r['timestamp']): r for r in res.to_dict('records')}
    del raw_90, pkg_90
    gc.collect()

    # Apply winning Triple Stack Filter
    apply_mode_filter(base_recs_90, mode='triple_stack')

    s_90 = int(datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp() * 1000)
    e_90 = s_90 + int(90 * 86400 * 1000)

    out_90 = []
    for name, kwargs in tp_configurations:
        print(f"Testing 90d: {name}...")
        res = eval_tp_variant(base_recs_90, s_90, e_90, name, kwargs)
        if res:
            out_90.append(res)
    df_90 = pd.DataFrame(out_90)
    print("\n" + df_90.sort_values(by='Max DD (%)').to_string(index=False))
    df_90.to_csv('backtest_results/hybrid_tp_variants_90d.csv', index=False)

    print("\n✅ Successfully saved backtest_results/hybrid_tp_variants_23d.csv and 90d.csv.")


if __name__ == '__main__':
    main()
