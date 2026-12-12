#!/usr/bin/env python3
"""
Explore & Validate: High Win-Rate & Consistent Profit EMA Strategies
Can an EMA-based strategy achieve high win-rate (>70%), consistent daily profit, and low drawdown?

Hypothesis testing:
1. Standard EMA Cross fails because it buys the top of momentum breakout candles.
2. What happens if EMA uses:
   A) EMA Pullback / Bounce Limit Orders at EMA 13 or EMA 21 (entering at dynamic discount).
   B) EMA 50 Macro Trend Filter (5m) + EMA 4/13 or EMA 9/21 cross with tight Fixed Take Profit (0.5% - 1.5%).
   C) Fixed Risk-Reward (1:1.0 and 1:1.5) on EMA entries with 5-slot diversification.
   D) EMA Trend Gate + Micro Scalping (TP 0.75%, SL 1.5%).
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timezone

sys.path.insert(0, '/media/loki/New Volume6/repos/supertrend')

def resample_to_5m(df_1m):
    df = df_1m.copy()
    df['dt'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    df.set_index('dt', inplace=True)
    res = df.resample('5min').agg({
        'timestamp': 'first',
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }).dropna().reset_index(drop=True)
    return res

def test_ema_strategies():
    print("Loading 23-day September 2026 dataset...")
    with open('data_cache/pit_universe_1m_2026-09-01_23d_30syms.pkl', 'rb') as f:
        pkg_23 = pickle.load(f)
    raw_23 = pkg_23['data']

    print("Loading 90-day June-August 2026 dataset...")
    with open('data_cache/pit_universe_1m_2026-06-01_90d_30syms.pkl', 'rb') as f:
        pkg_90 = pickle.load(f)
    raw_90 = pkg_90['data']

    def simulate_ema_setup(
        raw_universe,
        timeframe_mins=5, # 1m or 5m
        entry_mode='pullback_ema13', # 'crossover_ema4_13', 'pullback_ema13', 'pullback_ema21'
        direction='long',
        tp_pct=0.010,
        sl_pct=0.015,
        margin_pct=0.10,
        max_trades=5,
        leverage=10.0,
        initial_equity=10.0
    ):
        maker_fee = 0.0002
        taker_fee = 0.00055
        slippage = 0.0002
        
        # Prepare processed bars
        proc_dfs = {}
        for sym, df_raw in raw_universe.items():
            if len(df_raw) < 1440:
                continue
            if timeframe_mins == 5:
                df = resample_to_5m(df_raw)
            else:
                df = df_raw.copy()
                
            c = df['close'].values.astype(float)
            h = df['high'].values.astype(float)
            l = df['low'].values.astype(float)
            n = len(c)
            if n < 55:
                continue
                
            df['ema4'] = pd.Series(c).ewm(span=4, adjust=False).mean().values
            df['ema9'] = pd.Series(c).ewm(span=9, adjust=False).mean().values
            df['ema13'] = pd.Series(c).ewm(span=13, adjust=False).mean().values
            df['ema21'] = pd.Series(c).ewm(span=21, adjust=False).mean().values
            df['ema50'] = pd.Series(c).ewm(span=50, adjust=False).mean().values
            
            # 24h turnover & return
            bars_24h = int(1440 / timeframe_mins)
            s_c = pd.Series(c)
            chg24 = s_c.pct_change(periods=bars_24h).fillna(0).values * 100.0
            to_bar = c * df['volume'].values.astype(float)
            to24 = pd.Series(to_bar).rolling(window=bars_24h, min_periods=bars_24h).sum().fillna(0).values
            df['chg_24h'] = chg24
            df['to_24h'] = to24
            
            proc_dfs[sym] = {int(r['timestamp']): r for r in df.to_dict('records')}
            
        all_ts = sorted(list(set.union(*[set(d.keys()) for d in proc_dfs.values()])))
        
        balance = initial_equity
        positions = {}
        trades = []
        last_scan_ts = 0
        candidates = []
        scan_interval_ms = 15 * 60 * 1000
        
        for ts in all_ts:
            # Poll top gainers
            if ts - last_scan_ts >= scan_interval_ms or not candidates:
                last_scan_ts = ts
                cands = []
                for sym, recs in proc_dfs.items():
                    if ts in recs:
                        r = recs[ts]
                        if r['to_24h'] >= 3_000_000:
                            cands.append((sym, r['chg_24h']))
                cands.sort(key=lambda x: x[1], reverse=True)
                candidates = [x[0] for x in cands[:10]]
                
            # Check exits
            for sym in list(positions.keys()):
                pos = positions[sym]
                if ts not in proc_dfs[sym]:
                    continue
                row = proc_dfs[sym][ts]
                h_p = row['high']
                l_p = row['low']
                c_p = row['close']
                pos['bars_held'] += 1
                
                exit_price = None
                exit_reason = None
                
                if pos['side'] == 'LONG':
                    if h_p >= pos['tp_price']:
                        exit_price = pos['tp_price'] * (1.0 - slippage)
                        exit_reason = 'Take Profit'
                    elif l_p <= pos['sl_price']:
                        exit_price = pos['sl_price'] * (1.0 - slippage * 2)
                        exit_reason = 'Stop Loss'
                    elif c_p < row['ema50']:
                        exit_price = c_p * (1.0 - slippage)
                        exit_reason = 'EMA 50 Invalidation'
                else: # SHORT
                    if l_p <= pos['tp_price']:
                        exit_price = pos['tp_price'] * (1.0 + slippage)
                        exit_reason = 'Take Profit'
                    elif h_p >= pos['sl_price']:
                        exit_price = pos['sl_price'] * (1.0 + slippage * 2)
                        exit_reason = 'Stop Loss'
                    elif c_p > row['ema50']:
                        exit_price = c_p * (1.0 + slippage)
                        exit_reason = 'EMA 50 Invalidation'
                        
                if exit_price is not None:
                    # Process exit
                    side = pos['side']
                    notional = pos['order_notional']
                    qty = pos['qty']
                    gross_pnl = (exit_price - pos['entry_price']) * qty if side == 'LONG' else (pos['entry_price'] - exit_price) * qty
                    fees = notional * (maker_fee + taker_fee)
                    friction = fees + (notional * slippage)
                    net_pnl = gross_pnl - friction
                    balance += net_pnl
                    
                    trades.append({
                        'symbol': sym,
                        'side': side,
                        'entry_time': pos['entry_time'],
                        'exit_time': ts,
                        'net_pnl': net_pnl,
                        'ending_balance': balance,
                        'exit_reason': exit_reason
                    })
                    del positions[sym]
                    
            # Check entries
            if len(positions) < max_trades:
                for sym in candidates:
                    if sym in positions or len(positions) >= max_trades:
                        continue
                    if ts not in proc_dfs[sym]:
                        continue
                    row = proc_dfs[sym][ts]
                    c_p = row['close']
                    h_p = row['high']
                    l_p = row['low']
                    
                    is_bull = (c_p > row['ema50'])
                    is_bear = (c_p < row['ema50'])
                    
                    enter_long = False
                    enter_short = False
                    entry_fill = c_p
                    
                    if entry_mode == 'crossover_ema4_13':
                        # Bullish cross above
                        if is_bull and row['ema4'] > row['ema13'] and direction in ('long', 'both'):
                            enter_long = True
                        if is_bear and row['ema4'] < row['ema13'] and direction in ('short', 'both'):
                            enter_short = True
                            
                    elif entry_mode == 'pullback_ema13':
                        # Price is in uptrend (above EMA 50), and tests EMA 13 (low <= EMA 13 <= high)
                        if is_bull and (l_p <= row['ema13'] <= h_p) and direction in ('long', 'both'):
                            enter_long = True
                            entry_fill = row['ema13']
                        if is_bear and (l_p <= row['ema13'] <= h_p) and direction in ('short', 'both'):
                            enter_short = True
                            entry_fill = row['ema13']
                            
                    elif entry_mode == 'pullback_ema21':
                        # Price tests EMA 21 while above EMA 50
                        if is_bull and (l_p <= row['ema21'] <= h_p) and direction in ('long', 'both'):
                            enter_long = True
                            entry_fill = row['ema21']
                        if is_bear and (l_p <= row['ema21'] <= h_p) and direction in ('short', 'both'):
                            enter_short = True
                            entry_fill = row['ema21']

                    if enter_long:
                        side = 'LONG'
                        trade_margin = balance * margin_pct
                        trade_margin = max(0.50, min(trade_margin, balance * 0.90))
                        notional = trade_margin * leverage
                        qty = notional / entry_fill
                        tp_price = entry_fill * (1.0 + tp_pct)
                        sl_price = entry_fill * (1.0 - sl_pct)
                        positions[sym] = {
                            'symbol': sym,
                            'side': side,
                            'entry_price': entry_fill,
                            'entry_time': ts,
                            'order_notional': notional,
                            'qty': qty,
                            'tp_price': tp_price,
                            'sl_price': sl_price,
                            'bars_held': 0
                        }
                    elif enter_short:
                        side = 'SHORT'
                        trade_margin = balance * margin_pct
                        trade_margin = max(0.50, min(trade_margin, balance * 0.90))
                        notional = trade_margin * leverage
                        qty = notional / entry_fill
                        tp_price = entry_fill * (1.0 - tp_pct)
                        sl_price = entry_fill * (1.0 + sl_pct)
                        positions[sym] = {
                            'symbol': sym,
                            'side': side,
                            'entry_price': entry_fill,
                            'entry_time': ts,
                            'order_notional': notional,
                            'qty': qty,
                            'tp_price': tp_price,
                            'sl_price': sl_price,
                            'bars_held': 0
                        }

        if not trades:
            return None

        # Calculate metrics
        df_t = pd.DataFrame(trades)
        wins = df_t[df_t['net_pnl'] > 0]
        losses = df_t[df_t['net_pnl'] < 0]
        wr = len(wins) / len(df_t) * 100.0
        gw = wins['net_pnl'].sum() if len(wins) > 0 else 0
        gl = abs(losses['net_pnl'].sum()) if len(losses) > 0 else 1
        pf = gw / gl if gl > 0 else 999.0
        
        # Max DD
        bals = [initial_equity] + list(df_t['ending_balance'])
        peak = bals[0]
        max_dd = 0.0
        for b in bals:
            if b > peak:
                peak = b
            dd = (peak - b) / peak * 100.0 if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd
                
        # Daily metrics
        ist_offset_ms = (5 * 3600 + 30 * 60) * 1000
        df_t['ist_date'] = df_t['exit_time'].apply(
            lambda ts: datetime.fromtimestamp((ts + ist_offset_ms) / 1000, tz=timezone.utc).strftime('%Y-%m-%d')
        )
        daily_pnl = df_t.groupby('ist_date')['net_pnl'].sum()
        total_days = len(daily_pnl)
        green_days = len(daily_pnl[daily_pnl > 0])
        green_pct = green_days / total_days * 100.0 if total_days > 0 else 0.0
        
        return {
            'trades': len(df_t),
            'win_rate': wr,
            'profit_factor': pf,
            'ending_equity': balance,
            'roi_pct': (balance - initial_equity) / initial_equity * 100.0,
            'max_dd_pct': max_dd,
            'green_days_pct': green_pct,
            'green_days': f"{green_days}/{total_days}"
        }

    test_configs = [
        # (Name, tf, mode, dirn, tp, sl)
        ("EMA 4/13 Cross (5m) | TP 1.0% | SL 1.5%", 5, 'crossover_ema4_13', 'long', 0.010, 0.015),
        ("EMA 4/13 Cross (5m) | TP 0.5% | SL 1.0%", 5, 'crossover_ema4_13', 'long', 0.005, 0.010),
        ("EMA 13 Pullback (5m) | TP 1.0% | SL 1.5%", 5, 'pullback_ema13', 'long', 0.010, 0.015),
        ("EMA 13 Pullback (5m) | TP 0.75% | SL 1.5%", 5, 'pullback_ema13', 'long', 0.0075, 0.015),
        ("EMA 13 Pullback (5m) | TP 0.5% | SL 1.0%", 5, 'pullback_ema13', 'long', 0.005, 0.010),
        ("EMA 21 Pullback (5m) | TP 1.0% | SL 1.5%", 5, 'pullback_ema21', 'long', 0.010, 0.015),
        ("EMA 21 Pullback (5m) | TP 0.75% | SL 1.5%", 5, 'pullback_ema21', 'long', 0.0075, 0.015),
        ("EMA 13 Pullback (1m) | TP 0.5% | SL 1.0%", 1, 'pullback_ema13', 'long', 0.005, 0.010),
        ("EMA 13 Pullback (1m) | TP 0.75% | SL 1.0%", 1, 'pullback_ema13', 'long', 0.0075, 0.010),
        ("EMA 21 Pullback (1m) | TP 0.5% | SL 1.0%", 1, 'pullback_ema21', 'long', 0.005, 0.010),
    ]

    print("\n" + "="*90)
    print("RESULTS ON 23-DAY SEPTEMBER 2026 (Live Regime)")
    print("="*90)
    res_23 = []
    for name, tf, mode, dirn, tp, sl in test_configs:
        m = simulate_ema_setup(raw_23, tf, mode, dirn, tp, sl)
        if m:
            m['Config'] = name
            res_23.append(m)
    df_23 = pd.DataFrame(res_23)
    print(df_23[['Config', 'trades', 'win_rate', 'green_days_pct', 'profit_factor', 'max_dd_pct', 'roi_pct']].sort_values(by='win_rate', ascending=False).to_string(index=False))

    print("\n" + "="*90)
    print("RESULTS ON 90-DAY JUNE-AUGUST 2026 (Multi-Regime Robustness)")
    print("="*90)
    res_90 = []
    for name, tf, mode, dirn, tp, sl in test_configs:
        m = simulate_ema_setup(raw_90, tf, mode, dirn, tp, sl)
        if m:
            m['Config'] = name
            res_90.append(m)
    df_90 = pd.DataFrame(res_90)
    print(df_90[['Config', 'trades', 'win_rate', 'green_days_pct', 'profit_factor', 'max_dd_pct', 'roi_pct']].sort_values(by='win_rate', ascending=False).to_string(index=False))

    df_23.to_csv('backtest_results/ema_pullback_optimization_23d.csv', index=False)
    df_90.to_csv('backtest_results/ema_pullback_optimization_90d.csv', index=False)
    print("\nSaved optimization results to backtest_results/ directory.")

if __name__ == '__main__':
    test_ema_strategies()
