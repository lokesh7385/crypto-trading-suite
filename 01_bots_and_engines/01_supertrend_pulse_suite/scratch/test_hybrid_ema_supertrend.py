#!/usr/bin/env python3
"""
Hybrid Strategy: Dual Supertrend + EMA + Kaufman Adaptive Moving Average (KAMA) / MACD
========================================================================================
Design Philosophy:
1. Macro Filter (5m):
   - Dual Supertrend (Fast 21, 1.0 / Slow 14, 2.0) Bullish Sync
   - EMA 50 Gate: Price > EMA 50 AND EMA 50 is upward sloping (EMA 50 >= EMA 50[3])
   - Kaufman Efficiency Ratio (ER): Filters out sideways chop when ER < threshold
2. Micro Execution (1m):
   - Dynamic Limit Order at 1m ST_Fast (zero slippage, 0.02% maker fee)
   - Trend alignment with 1m EMA 21 and 1m Supertrend
3. Risk & Harvesting Engine:
   - 5 Concurrent Slots @ 10% Margin (10x leverage)
   - Micro Take-Profit: Testing 0.50%, 0.75%, 1.00%
   - Protective Structural SL: 1m ST_Slow trailing stop + EMA 50 Invalidation + 2.5% Hard Stop
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timezone

sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')

import importlib
one_min = importlib.import_module('1min')
compute_supertrend = one_min.compute_supertrend
resample_ohlcv = importlib.import_module('scratch.test_timeframes').resample_ohlcv

def compute_kama_er(close, er_len=20):
    n = len(close)
    if n < er_len + 1:
        return np.zeros(n)
    diff = np.abs(np.diff(close, prepend=close[0]))
    er = np.zeros(n)
    for i in range(er_len, n):
        net_change = abs(close[i] - close[i - er_len])
        total_vol = np.sum(diff[i - er_len + 1 : i + 1])
        er[i] = net_change / total_vol if total_vol > 0 else 0.0
    return er

def compute_hybrid_indicators(df_raw, htf_mins=5, er_len=20):
    if len(df_raw) < 1440:
        return None
        
    ltf_df = df_raw.copy()
    htf_df = resample_ohlcv(df_raw, htf_mins)
    if len(htf_df) < 60 or len(ltf_df) < 60:
        return None
        
    h_h = htf_df['high'].values.astype(float)
    h_l = htf_df['low'].values.astype(float)
    h_c = htf_df['close'].values.astype(float)
    
    # 5m Supertrends
    htf_fast_val, htf_fast_dir = compute_supertrend(h_h, h_l, h_c, period=21, multiplier=1.0)
    htf_slow_val, htf_slow_dir = compute_supertrend(h_h, h_l, h_c, period=14, multiplier=2.0)
    
    # 5m EMA 50 & Slope
    s_hc = pd.Series(h_c)
    htf_ema50 = s_hc.ewm(span=50, adjust=False).mean().values
    htf_ema50_slope = np.zeros(len(h_c))
    htf_ema50_slope[3:] = (htf_ema50[3:] >= htf_ema50[:-3] * 0.9995).astype(int)
    
    # 5m Kaufman Efficiency Ratio (ER)
    htf_er = compute_kama_er(h_c, er_len=er_len)
    
    # Macro state: 1 = Strong Bullish with EMA 50 & Slope confirmation
    is_strong_bull = (h_c > htf_fast_val) & (h_c > htf_slow_val) & (h_c > htf_ema50) & (htf_ema50_slope == 1)
    is_strong_bear = (h_c < htf_fast_val) & (h_c < htf_slow_val) & (h_c < htf_ema50) & (htf_ema50_slope == 0)
    htf_state = np.where(is_strong_bull, 1, np.where(is_strong_bear, -1, 0))
    
    htf_df['htf_state'] = htf_state
    htf_df['htf_er'] = htf_er
    htf_df['htf_ema50'] = htf_ema50
    htf_df['dt'] = pd.to_datetime(htf_df['timestamp'], unit='ms', utc=True)
    htf_df.set_index('dt', inplace=True)
    
    ltf_df['dt'] = pd.to_datetime(ltf_df['timestamp'], unit='ms', utc=True)
    ltf_df.set_index('dt', inplace=True)
    
    # Shift HTF by 1 bar to strictly avoid lookahead
    htf_shifted = htf_df[['htf_state', 'htf_er', 'htf_ema50']].shift(1)
    joined = ltf_df.join(htf_shifted).ffill().dropna().reset_index(drop=True)
    
    l_h = joined['high'].values.astype(float)
    l_l = joined['low'].values.astype(float)
    l_c = joined['close'].values.astype(float)
    l_v = joined['volume'].values.astype(float)
    
    # 1m Supertrends
    st_fast_val, st_fast_dir = compute_supertrend(l_h, l_l, l_c, period=21, multiplier=1.0)
    st_slow_val, st_slow_dir = compute_supertrend(l_h, l_l, l_c, period=14, multiplier=2.0)
    
    # 1m EMA 21 and EMA 50
    s_lc = pd.Series(l_c)
    ltf_ema21 = s_lc.ewm(span=21, adjust=False).mean().values
    ltf_ema50 = s_lc.ewm(span=50, adjust=False).mean().values
    
    # 24h rolling turnover and return
    bars_24h = 1440
    chg_24h = s_lc.pct_change(periods=bars_24h).fillna(0).values * 100.0
    turnover_bar = l_c * l_v
    to_24h = pd.Series(turnover_bar).rolling(window=bars_24h, min_periods=bars_24h).sum().fillna(0).values
    
    joined['ltf_st_fast'] = st_fast_val
    joined['ltf_st_fast_dir'] = st_fast_dir
    joined['ltf_st_slow'] = st_slow_val
    joined['ltf_st_slow_dir'] = st_slow_dir
    joined['ltf_ema21'] = ltf_ema21
    joined['ltf_ema50'] = ltf_ema50
    joined['chg_24h'] = chg_24h
    joined['to_24h'] = to_24h
    
    return joined

def run_hybrid_simulation(
    symbol_records,
    start_ms,
    end_ms,
    direction='long',
    tp_pct=0.005,
    min_er=0.20,             # Kaufman ER filter threshold (0.0 = disabled)
    require_ema21_sync=True, # 1m Close must be > 1m EMA 21
    min_sl_dist_pct=0.30,
    catastrophic_sl_pct=0.025,
    margin_pct=0.10,
    leverage=10.0,
    max_concurrent_trades=5,
    initial_equity=10.0
):
    maker_fee = 0.0002
    taker_fee = 0.00055
    slippage = 0.0002
    sl_slippage = 0.0005
    
    all_ts = sorted(list(set.union(*[set(d.keys()) for d in symbol_records.values()])))
    
    current_balance = initial_equity
    active_positions = {}
    pending_orders = {}
    last_exit_ts = {}
    executed_trades = []
    candidates = []
    last_poll_ts = None
    poll_interval_ms = 15 * 60 * 1000
    
    def process_exit(pos, ts, exit_price, exit_reason, exit_slip):
        nonlocal current_balance
        entry_price = pos['entry_price']
        qty = pos['qty']
        order_notional = pos['order_notional']
        side = pos['direction']
        
        gross = (exit_price - entry_price) * qty if side == 'LONG' else (entry_price - exit_price) * qty
        fees = order_notional * maker_fee + (exit_price * qty) * taker_fee
        slip = (exit_price * qty) * exit_slip
        friction = fees + slip
        net_pnl = gross - friction
        
        current_balance += net_pnl
        executed_trades.append({
            'symbol': pos['symbol'],
            'direction': side,
            'entry_time': pos['entry_time'],
            'exit_time': ts,
            'net_pnl': net_pnl,
            'ending_balance': current_balance,
            'exit_reason': exit_reason
        })
        last_exit_ts[pos['symbol']] = ts

    for ts in all_ts:
        if ts < start_ms or ts > end_ms:
            continue
            
        # 1. Update Candidate Top Gainers every 15 min
        if last_poll_ts is None or (ts - last_poll_ts >= poll_interval_ms):
            last_poll_ts = ts
            cands = []
            for sym, recs in symbol_records.items():
                if ts in recs:
                    r = recs[ts]
                    if r.get('to_24h', 0) >= 3_000_000:
                        cands.append((sym, r.get('chg_24h', 0)))
            cands.sort(key=lambda x: x[1], reverse=True)
            candidates = [x[0] for x in cands[:10]]
            
        # 2. Check Exits on Active Positions
        for sym in list(active_positions.keys()):
            pos = active_positions[sym]
            if ts not in symbol_records[sym]:
                continue
            r = symbol_records[sym][ts]
            h = r['high']
            l = r['low']
            c = r['close']
            pos['bars_held'] += 1
            
            exit_price = None
            exit_reason = None
            exit_slip = slippage
            
            # Catastrophic Stop
            if pos['direction'] == 'LONG':
                if l <= pos['cat_sl']:
                    exit_price = pos['cat_sl'] * (1.0 - sl_slippage)
                    exit_reason = 'Catastrophic Stop'
                    exit_slip = sl_slippage
                elif h >= pos['tp_price']:
                    exit_price = pos['tp_price'] * (1.0 - slippage)
                    exit_reason = 'Take Profit Target'
                elif l <= r['ltf_st_slow']:
                    exit_price = min(r['open'], r['ltf_st_slow']) * (1.0 - slippage)
                    exit_reason = '1m ST_Slow Trail'
                elif r['htf_state'] != 1:
                    exit_price = c * (1.0 - slippage)
                    exit_reason = '5m Macro Invalidation'
            else: # SHORT
                if h >= pos['cat_sl']:
                    exit_price = pos['cat_sl'] * (1.0 + sl_slippage)
                    exit_reason = 'Catastrophic Stop'
                    exit_slip = sl_slippage
                elif l <= pos['tp_price']:
                    exit_price = pos['tp_price'] * (1.0 + slippage)
                    exit_reason = 'Take Profit Target'
                elif h >= r['ltf_st_slow']:
                    exit_price = max(r['open'], r['ltf_st_slow']) * (1.0 + slippage)
                    exit_reason = '1m ST_Slow Trail'
                elif r['htf_state'] != -1:
                    exit_price = c * (1.0 + slippage)
                    exit_reason = '5m Macro Invalidation'
                    
            if exit_price is not None:
                process_exit(pos, ts, exit_price, exit_reason, exit_slip)
                del active_positions[sym]

        # 3. Check Pending Limit Order Fills
        for sym in list(pending_orders.keys()):
            order = pending_orders[sym]
            if sym not in symbol_records or ts not in symbol_records[sym]:
                del pending_orders[sym]
                continue
            r = symbol_records[sym][ts]
            l = r['low']
            h = r['high']
            limit_p = order['limit_price']
            
            # Invalidation check while waiting for fill
            if (order['direction'] == 'LONG' and r['htf_state'] != 1) or \
               (order['direction'] == 'SHORT' and r['htf_state'] != -1) or \
               sym not in candidates:
                del pending_orders[sym]
                continue
                
            filled = False
            if order['direction'] == 'LONG' and l <= limit_p:
                filled = True
            elif order['direction'] == 'SHORT' and h >= limit_p:
                filled = True
                
            if filled:
                qty = order['order_notional'] / limit_p
                cat_sl = limit_p * (1.0 - catastrophic_sl_pct) if order['direction'] == 'LONG' else limit_p * (1.0 + catastrophic_sl_pct)
                tp_p = limit_p * (1.0 + tp_pct) if order['direction'] == 'LONG' else limit_p * (1.0 - tp_pct)
                active_positions[sym] = {
                    'symbol': sym,
                    'direction': order['direction'],
                    'entry_price': limit_p,
                    'entry_time': ts,
                    'order_notional': order['order_notional'],
                    'qty': qty,
                    'tp_price': tp_p,
                    'cat_sl': cat_sl,
                    'bars_held': 0
                }
                del pending_orders[sym]

        # 4. Generate New Limit Orders for Eligible Candidates
        if len(active_positions) + len(pending_orders) < max_concurrent_trades:
            for sym in candidates:
                if sym in active_positions or sym in pending_orders:
                    continue
                if len(active_positions) + len(pending_orders) >= max_concurrent_trades:
                    break
                if ts not in symbol_records[sym]:
                    continue
                    
                r = symbol_records[sym][ts]
                htf_st = r['htf_state']
                er_val = r['htf_er']
                fast_dir = r['ltf_st_fast_dir']
                slow_dir = r['ltf_st_slow_dir']
                c = r['close']
                ema21 = r['ltf_ema21']
                
                # Kaufman ER filter check
                if min_er > 0 and er_val < min_er:
                    continue
                    
                eligible_long = False
                eligible_short = False
                
                if direction in ('long', 'both'):
                    if htf_st == 1 and fast_dir == 1 and slow_dir == 1:
                        if not require_ema21_sync or (c >= ema21):
                            eligible_long = True
                            
                if direction in ('short', 'both'):
                    if htf_st == -1 and fast_dir == -1 and slow_dir == -1:
                        if not require_ema21_sync or (c <= ema21):
                            eligible_short = True
                            
                if eligible_long:
                    limit_p = r['ltf_st_fast']
                    # Minimum SL distance check from limit price to slow ST
                    sl_dist = (limit_p - r['ltf_st_slow']) / limit_p * 100.0
                    if sl_dist >= min_sl_dist_pct:
                        margin_locked = current_balance * margin_pct
                        margin_locked = max(0.50, min(margin_locked, current_balance * 0.90))
                        order_notional = margin_locked * leverage
                        pending_orders[sym] = {
                            'symbol': sym,
                            'direction': 'LONG',
                            'limit_price': limit_p,
                            'order_notional': order_notional
                        }
                elif eligible_short:
                    limit_p = r['ltf_st_fast']
                    sl_dist = (r['ltf_st_slow'] - limit_p) / limit_p * 100.0
                    if sl_dist >= min_sl_dist_pct:
                        margin_locked = current_balance * margin_pct
                        margin_locked = max(0.50, min(margin_locked, current_balance * 0.90))
                        order_notional = margin_locked * leverage
                        pending_orders[sym] = {
                            'symbol': sym,
                            'direction': 'SHORT',
                            'limit_price': limit_p,
                            'order_notional': order_notional
                        }

    if not executed_trades:
        return None

    df_t = pd.DataFrame(executed_trades)
    wins = df_t[df_t['net_pnl'] > 0]
    losses = df_t[df_t['net_pnl'] < 0]
    wr = len(wins) / len(df_t) * 100.0
    gw = wins['net_pnl'].sum() if len(wins) > 0 else 0
    gl = abs(losses['net_pnl'].sum()) if len(losses) > 0 else 1
    pf = gw / gl if gl > 0 else 999.0
    
    bals = [initial_equity] + list(df_t['ending_balance'])
    peak = bals[0]
    max_dd = 0.0
    for b in bals:
        if b > peak:
            peak = b
        dd = (peak - b) / peak * 100.0 if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd
            
    ist_offset_ms = (5 * 3600 + 30 * 60) * 1000
    df_t['ist_date'] = df_t['exit_time'].apply(
        lambda t: datetime.fromtimestamp((t + ist_offset_ms) / 1000, tz=timezone.utc).strftime('%Y-%m-%d')
    )
    daily = df_t.groupby('ist_date')['net_pnl'].sum()
    total_days = len(daily)
    green_days = len(daily[daily > 0])
    green_pct = green_days / total_days * 100.0 if total_days > 0 else 0.0
    
    return {
        'trades': len(df_t),
        'win_rate': round(wr, 1),
        'profit_factor': round(pf, 2),
        'ending_equity': round(current_balance, 2),
        'roi_pct': round((current_balance - initial_equity) / initial_equity * 100.0, 1),
        'max_dd_pct': round(max_dd, 2),
        'green_day_pct': round(green_pct, 1),
        'green_days': f"{green_days}/{total_days}"
    }

def main():
    print("Pre-processing Hybrid Indicators on 23-day dataset...")
    with open('data_cache/pit_universe_1m_2026-09-01_23d_30syms.pkl', 'rb') as f:
        pkg_23 = pickle.load(f)
    raw_23 = pkg_23['data']
    recs_23 = {}
    for sym, df in raw_23.items():
        proc = compute_hybrid_indicators(df)
        if proc is not None:
            recs_23[sym] = {int(r['timestamp']): r for r in proc.to_dict('records')}
            
    print("Pre-processing Hybrid Indicators on 90-day dataset...")
    with open('data_cache/pit_universe_1m_2026-06-01_90d_30syms.pkl', 'rb') as f:
        pkg_90 = pickle.load(f)
    raw_90 = pkg_90['data']
    recs_90 = {}
    for sym, df in raw_90.items():
        proc = compute_hybrid_indicators(df)
        if proc is not None:
            recs_90[sym] = {int(r['timestamp']): r for r in proc.to_dict('records')}

    s_23 = int(datetime(2026, 9, 1, tzinfo=timezone.utc).timestamp() * 1000)
    e_23 = s_23 + int(23 * 86400 * 1000)
    s_90 = int(datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp() * 1000)
    e_90 = s_90 + int(90 * 86400 * 1000)

    test_matrix = [
        # Label, direction, tp_pct, min_er, ema21_sync
        ("1. Baseline Dual ST (LONG, 0.5% TP)", 'long', 0.005, 0.0, False),
        ("2. Hybrid: ST + EMA50 Slope + EMA21 (LONG, 0.5% TP)", 'long', 0.005, 0.0, True),
        ("3. Hybrid: ST + EMA50 + KAMA ER>=0.20 (LONG, 0.5% TP)", 'long', 0.005, 0.20, True),
        ("4. Hybrid: ST + EMA50 + KAMA ER>=0.25 (LONG, 0.5% TP)", 'long', 0.005, 0.25, True),
        ("5. Hybrid: ST + EMA50 Slope + EMA21 (LONG, 0.75% TP)", 'long', 0.0075, 0.0, True),
        ("6. Hybrid: ST + EMA50 + KAMA ER>=0.20 (LONG, 0.75% TP)", 'long', 0.0075, 0.20, True),
        ("7. Hybrid: ST + EMA50 Slope + EMA21 (BOTH, 0.5% TP)", 'both', 0.005, 0.0, True),
        ("8. Hybrid: ST + EMA50 + KAMA ER>=0.20 (BOTH, 0.75% TP)", 'both', 0.0075, 0.20, True),
    ]

    print("\n" + "=" * 95)
    print(" 🚀 HYBRID STRATEGY: 23-DAY SEPTEMBER 2026 (Live Regime) 🚀 ".center(95))
    print("=" * 95)
    res_23 = []
    for label, dirn, tp, er, ema21 in test_matrix:
        m = run_hybrid_simulation(recs_23, s_23, e_23, direction=dirn, tp_pct=tp, min_er=er, require_ema21_sync=ema21)
        if m:
            m['Config'] = label
            res_23.append(m)
    df_23 = pd.DataFrame(res_23)
    print(df_23[['Config', 'trades', 'win_rate', 'green_day_pct', 'profit_factor', 'max_dd_pct', 'roi_pct']].to_string(index=False))

    print("\n" + "=" * 95)
    print(" 🚀 HYBRID STRATEGY: 90-DAY JUNE-AUGUST 2026 (Multi-Regime Robustness) 🚀 ".center(95))
    print("=" * 95)
    res_90 = []
    for label, dirn, tp, er, ema21 in test_matrix:
        m = run_hybrid_simulation(recs_90, s_90, e_90, direction=dirn, tp_pct=tp, min_er=er, require_ema21_sync=ema21)
        if m:
            m['Config'] = label
            res_90.append(m)
    df_90 = pd.DataFrame(res_90)
    print(df_90[['Config', 'trades', 'win_rate', 'green_day_pct', 'profit_factor', 'max_dd_pct', 'roi_pct']].to_string(index=False))

    df_23.to_csv('backtest_results/hybrid_ema_supertrend_23d.csv', index=False)
    df_90.to_csv('backtest_results/hybrid_ema_supertrend_90d.csv', index=False)
    print("\nSaved detailed hybrid results to backtest_results/ directory.")

if __name__ == '__main__':
    main()
