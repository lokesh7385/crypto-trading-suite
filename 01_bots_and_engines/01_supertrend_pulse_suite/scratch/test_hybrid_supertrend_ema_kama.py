#!/usr/bin/env python3
"""
Test Hybrid Strategy: Dual Supertrend + EMA 50 / EMA 21 + Kaufman ER / MACD
Directly builds upon 1min.py's proven execution engine with:
- Zero lookahead HTF shifting (5m shifted by 1 completed bar)
- 10:00 - 20:00 IST Session filter & 15m cooldown
- Limit orders at LTF ST_Fast
- Compounding 5 slots @ 10% Margin

We test:
1. Baseline: Dual Supertrend 1m (TP 0.5% & TP 0.75%)
2. Hybrid 1: Dual Supertrend + 5m EMA 50 Gate (Price > EMA 50)
3. Hybrid 2: Dual Supertrend + 5m EMA 50 Slope (EMA 50 >= EMA 50[3])
4. Hybrid 3: Dual Supertrend + 5m EMA 50 + 1m EMA 21 (Price > 1m EMA 21)
5. Hybrid 4: Dual Supertrend + 5m EMA 50 + Kaufman Efficiency Ratio (ER >= 0.18)
6. Hybrid 5: Dual Supertrend + 5m EMA 50 + MACD Histogram > 0
7. Triple Stack: Dual Supertrend + EMA 50 Slope + 1m EMA 21 + Kaufman ER >= 0.15
8. Quad Stack: Dual Supertrend + EMA 50 Slope + 1m EMA 21 + MACD Hist > 0
9. Hybrid 2 with 0.75% TP
10. Triple Stack with 0.75% TP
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
compute_supertrend = one_min.compute_supertrend
resample_ohlcv_df = one_min.resample_ohlcv_df
run_scalping_simulation = one_min.run_scalping_simulation

def compute_kama_er_fast(close, er_len=20):
    s = pd.Series(close)
    change = s.diff(er_len).abs()
    vol = s.diff().abs().rolling(er_len).sum()
    er = (change / vol).replace([np.inf, -np.inf], 0.0).fillna(0.0).values
    return er

def compute_macd_fast(close, fast=12, slow=26, signal=9):
    s_c = pd.Series(close)
    exp1 = s_c.ewm(span=fast, adjust=False).mean()
    exp2 = s_c.ewm(span=slow, adjust=False).mean()
    macd_line = exp1 - exp2
    sig_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - sig_line
    return macd_line.values, sig_line.values, hist.values

def build_hybrid_indicators(df_1m, ltf_mins=1, htf_mins=5):
    if len(df_1m) < 1440:
        return None

    ltf_df = resample_ohlcv_df(df_1m, ltf_mins)
    htf_df = resample_ohlcv_df(df_1m, htf_mins)

    if len(htf_df) < 60 or len(ltf_df) < 60:
        return None

    # HTF Dual Supertrend
    h_h = htf_df['high'].values.astype(float)
    h_l = htf_df['low'].values.astype(float)
    h_c = htf_df['close'].values.astype(float)
    htf_fast_val, htf_fast_dir = compute_supertrend(h_h, h_l, h_c, period=21, multiplier=1.0)
    htf_slow_val, htf_slow_dir = compute_supertrend(h_h, h_l, h_c, period=14, multiplier=2.0)

    is_strong_bull = (h_c > htf_fast_val) & (h_c > htf_slow_val)
    is_strong_bear = (h_c < htf_fast_val) & (h_c < htf_slow_val)
    htf_state = np.where(is_strong_bull, 1, np.where(is_strong_bear, -1, 0))

    # HTF EMA 50 & Slope
    s_hc = pd.Series(h_c)
    htf_ema50 = s_hc.ewm(span=50, adjust=False).mean().values
    htf_ema50_slope = np.zeros(len(h_c))
    htf_ema50_slope[3:] = (htf_ema50[3:] >= htf_ema50[:-3] * 0.9995).astype(int)

    # HTF Kaufman ER
    htf_er = compute_kama_er_fast(h_c, er_len=20)

    # HTF MACD
    _, _, htf_macd_hist = compute_macd_fast(h_c)

    htf_df['htf_st_fast'] = htf_fast_val
    htf_df['htf_st_slow'] = htf_slow_val
    htf_df['htf_state'] = htf_state
    htf_df['htf_ema50'] = htf_ema50
    htf_df['htf_ema50_slope'] = htf_ema50_slope
    htf_df['htf_er'] = htf_er
    htf_df['htf_macd_hist'] = htf_macd_hist
    htf_df['dt'] = pd.to_datetime(htf_df['timestamp'], unit='ms', utc=True)
    htf_df.set_index('dt', inplace=True)

    # Align HTF to LTF with Zero Lookahead (Shift completed HTF by 1)
    ltf_df['dt'] = pd.to_datetime(ltf_df['timestamp'], unit='ms', utc=True)
    ltf_df.set_index('dt', inplace=True)
    htf_shifted = htf_df[['htf_st_fast', 'htf_st_slow', 'htf_state', 'htf_ema50', 'htf_ema50_slope', 'htf_er', 'htf_macd_hist']].shift(1)
    joined = ltf_df.join(htf_shifted).ffill().dropna().reset_index(drop=True)

    l_h = joined['high'].values.astype(float)
    l_l = joined['low'].values.astype(float)
    l_c = joined['close'].values.astype(float)
    l_v = joined['volume'].values.astype(float) if 'volume' in joined.columns else np.zeros(len(joined))

    # LTF Dual Supertrend
    st_fast_val, st_fast_dir = compute_supertrend(l_h, l_l, l_c, period=21, multiplier=1.0)
    st_slow_val, st_slow_dir = compute_supertrend(l_h, l_l, l_c, period=14, multiplier=2.0)

    # LTF EMA 21 & EMA 50
    s_lc = pd.Series(l_c)
    ltf_ema21 = s_lc.ewm(span=21, adjust=False).mean().values
    ltf_ema50 = s_lc.ewm(span=50, adjust=False).mean().values

    # 24h rolling turnover & return
    bars_24h = int(1440 / ltf_mins)
    chg_24h = s_lc.pct_change(periods=bars_24h).values * 100.0
    turnover_bar = l_c * l_v
    to_24h = pd.Series(turnover_bar).rolling(window=bars_24h, min_periods=bars_24h).sum().values

    joined['ltf_st_fast'] = st_fast_val
    joined['ltf_st_fast_dir'] = st_fast_dir
    joined['ltf_st_slow'] = st_slow_val
    joined['ltf_st_slow_dir'] = st_slow_dir
    joined['ltf_ema21'] = ltf_ema21
    joined['ltf_ema50'] = ltf_ema50
    joined['chg_24h'] = np.nan_to_num(chg_24h, nan=0.0)
    joined['to_24h'] = np.nan_to_num(to_24h, nan=0.0)

    htf_st_arr = joined['htf_state'].values
    joined['orig_htf_state'] = htf_st_arr
    joined['long_ready'] = (htf_st_arr == 1) & (st_fast_dir == 1) & (st_slow_dir == 1)
    joined['short_ready'] = (htf_st_arr == -1) & (st_fast_dir == -1) & (st_slow_dir == -1)

    return joined

def apply_variant_in_place(recs, variant):
    """
    In-place update of 'htf_state', 'long_ready', 'short_ready'.
    Zero memory allocation, ultra-fast.
    """
    for sym, rec_dict in recs.items():
        for ts, r in rec_dict.items():
            orig_htf = r['orig_htf_state']
            st_fast_dir = r['ltf_st_fast_dir']
            st_slow_dir = r['ltf_st_slow_dir']
            c = r['close']
            
            pass_filter = True
            if variant == 'baseline':
                pass_filter = True
            elif variant == 'ema50_gate':
                if orig_htf == 1 and not (c > r['htf_ema50']):
                    pass_filter = False
            elif variant == 'ema50_slope':
                if orig_htf == 1 and not (c > r['htf_ema50'] and r['htf_ema50_slope'] == 1):
                    pass_filter = False
            elif variant == 'ema50_plus_ema21':
                if orig_htf == 1 and not (c > r['htf_ema50'] and c >= r['ltf_ema21']):
                    pass_filter = False
            elif variant == 'kama_er':
                if orig_htf == 1 and not (c > r['htf_ema50'] and r['htf_er'] >= 0.18):
                    pass_filter = False
            elif variant == 'macd_hist':
                if orig_htf == 1 and not (c > r['htf_ema50'] and r['htf_macd_hist'] > 0):
                    pass_filter = False
            elif variant == 'triple_stack':
                if orig_htf == 1 and not (c > r['htf_ema50'] and r['htf_ema50_slope'] == 1 and c >= r['ltf_ema21'] and r['htf_er'] >= 0.15):
                    pass_filter = False
            elif variant == 'quad_stack':
                if orig_htf == 1 and not (c > r['htf_ema50'] and r['htf_ema50_slope'] == 1 and c >= r['ltf_ema21'] and r['htf_macd_hist'] > 0):
                    pass_filter = False
                    
            new_htf = orig_htf if pass_filter else 0
            r['htf_state'] = new_htf
            r['long_ready'] = (new_htf == 1) and (st_fast_dir == 1) and (st_slow_dir == 1)
            r['short_ready'] = (new_htf == -1) and (st_fast_dir == -1) and (st_slow_dir == -1)

def eval_setup(recs, start_ms, end_ms, tp_pct=0.005, dirn='long'):
    trades, ending_balance, _, _ = run_scalping_simulation(
        symbol_records=recs,
        start_ms=start_ms,
        end_ms=end_ms,
        ltf_mins=1,
        top_n=10,
        direction=dirn,
        min_sl_dist_pct=0.30,
        cooldown_bars=15,
        split_tp=False,
        tp_pct=tp_pct,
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
    
    return {
        'trades': len(trades),
        'win_rate': round(wr, 1),
        'profit_factor': round(pf, 2),
        'ending_equity': round(ending_balance, 2),
        'roi_pct': round((ending_balance - 10.0) / 10.0 * 100.0, 1),
        'max_dd_pct': round(max_dd, 2),
        'green_days_pct': round(green_pct, 1),
        'green_ratio': f"{green}/{tot_days}"
    }

def main():
    experiments = [
        ("1. Baseline Dual ST (0.5% TP)", 'baseline', 0.005),
        ("2. Hybrid: ST + 5m EMA50 Gate (0.5% TP)", 'ema50_gate', 0.005),
        ("3. Hybrid: ST + 5m EMA50 Slope Filter (0.5% TP)", 'ema50_slope', 0.005),
        ("4. Hybrid: ST + EMA50 + 1m EMA21 Sync (0.5% TP)", 'ema50_plus_ema21', 0.005),
        ("5. Hybrid: ST + EMA50 + Kaufman ER>=0.18 (0.5% TP)", 'kama_er', 0.005),
        ("6. Hybrid: ST + EMA50 + MACD Hist > 0 (0.5% TP)", 'macd_hist', 0.005),
        ("7. Triple Stack: ST + EMA50 Slope + EMA21 + KAMA ER (0.5% TP)", 'triple_stack', 0.005),
        ("8. Quad Stack: ST + EMA50 Slope + EMA21 + MACD Hist (0.5% TP)", 'quad_stack', 0.005),
        ("9. Hybrid: ST + 5m EMA50 Slope Filter (0.75% TP)", 'ema50_slope', 0.0075),
        ("10. Triple Stack: ST + EMA50 Slope + EMA21 + KAMA ER (0.75% TP)", 'triple_stack', 0.0075),
    ]

    # --- 1. 23-DAY SEPTEMBER 2026 BENCHMARK ---
    print("\n" + "="*105)
    print(" 🚀 BENCHMARK: 23-DAY SEPTEMBER 2026 (Live Regime) 🚀 ".center(105))
    print("="*105)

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

    s_23 = int(datetime(2026, 9, 1, tzinfo=timezone.utc).timestamp() * 1000)
    e_23 = s_23 + int(23 * 86400 * 1000)

    out_23 = []
    for label, var, tp in experiments:
        print(f"Testing 23d: {label}...")
        apply_variant_in_place(base_recs_23, var)
        res = eval_setup(base_recs_23, s_23, e_23, tp_pct=tp, dirn='long')
        if res:
            res['Config'] = label
            out_23.append(res)
    df_23 = pd.DataFrame(out_23)
    print("\n" + df_23[['Config', 'trades', 'win_rate', 'green_days_pct', 'profit_factor', 'max_dd_pct', 'roi_pct']].sort_values(by='max_dd_pct').to_string(index=False))
    df_23.to_csv('backtest_results/hybrid_supertrend_ema_kama_23d.csv', index=False)

    del base_recs_23
    gc.collect()

    # --- 2. 90-DAY JUNE-AUGUST 2026 BENCHMARK ---
    print("\n" + "="*105)
    print(" 🚀 BENCHMARK: 90-DAY JUNE-AUGUST 2026 (Multi-Regime Robustness) 🚀 ".center(105))
    print("="*105)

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

    s_90 = int(datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp() * 1000)
    e_90 = s_90 + int(90 * 86400 * 1000)

    out_90 = []
    for label, var, tp in experiments:
        print(f"Testing 90d: {label}...")
        apply_variant_in_place(base_recs_90, var)
        res = eval_setup(base_recs_90, s_90, e_90, tp_pct=tp, dirn='long')
        if res:
            res['Config'] = label
            out_90.append(res)
    df_90 = pd.DataFrame(out_90)
    print("\n" + df_90[['Config', 'trades', 'win_rate', 'green_days_pct', 'profit_factor', 'max_dd_pct', 'roi_pct']].sort_values(by='max_dd_pct').to_string(index=False))
    df_90.to_csv('backtest_results/hybrid_supertrend_ema_kama_90d.csv', index=False)

    print("\n✅ Successfully saved backtest_results/hybrid_supertrend_ema_kama_23d.csv and 90d.csv.")

if __name__ == '__main__':
    main()
