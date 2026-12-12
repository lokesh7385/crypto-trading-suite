#!/usr/bin/env python3
"""
scratch/test_bigbeluga_two_pole_vidya.py
========================================
Comprehensive Backtest of BigBeluga Two-Pole Oscillator + Volumatic VIDYA Strategy.

Strategy Rules:
1. Long / Buy:
   - Two-Pole Oscillator crossover(two_p, two_pp) with two_p < -0.5
   - VIDYA is Green (is_trend_up == True)
   - Volume Delta > +20%
2. Short / Sell:
   - Two-Pole Oscillator crossunder(two_p, two_pp) with two_p > +0.5
   - VIDYA is Red/Pink (is_trend_up == False)
   - Volume Delta < -20% (Seller volume exceeds buyer volume by >20%)

Variations Tested:
A. Execution Timing:
   - Immediate Entry (Signal candle close -> next candle open)
   - 2-Candle Lag Entry (Enter 2 candles after signal candle close)
B. SL / TP / RR Variations:
   - 1.0 R:R (Two-Pole Line SL)
   - 1.5 R:R (Two-Pole Line SL) [User Benchmark]
   - 2.0 R:R (Two-Pole Line SL)
   - Partial Scale-Out: 50% at 1.0 R:R -> Move SL to BE, 50% at 2.5 R:R
   - ATR Dynamic SL (1.5x ATR SL, 2.0 R:R TP)
C. Timeframes:
   - 1m, 5m, 15m across liquid perpetual assets.
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from indicators_bigbeluga import two_pole_oscillator, volumatic_vidya


def resample_ohlcv(df_5m: pd.DataFrame, target_tf_mins: int) -> pd.DataFrame:
    """Resample OHLCV dataframe to target timeframe in minutes."""
    if target_tf_mins == 5:
        return df_5m.copy()
    df = df_5m.copy()
    df['dt'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    df.set_index('dt', inplace=True)
    agg = {
        'timestamp': 'first',
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }
    res = df.resample(f'{target_tf_mins}min').agg(agg).dropna().reset_index(drop=True)
    return res


def load_dataset(timeframe: str):
    """
    Loads historical data for the requested timeframe.
    Returns dict: {symbol: df}
    """
    if timeframe == '1m':
        # Load 1m dataset (30 symbols, 30 days)
        path = 'data_cache/pit_universe_1m_2026-08-01_30d_30syms.pkl'
        with open(path, 'rb') as f:
            data = pickle.load(f)['data']
        # Filter symbols with sufficient length
        return {sym: df for sym, df in data.items() if len(df) >= 1000}
    
    elif timeframe == '5m':
        path = 'data_cache/pit_universe_5m_2026-08-01_30d_80syms.pkl'
        with open(path, 'rb') as f:
            data = pickle.load(f)['data']
        return {sym: df for sym, df in data.items() if len(df) >= 500}
        
    elif timeframe == '15m':
        path = 'data_cache/pit_universe_5m_2026-08-01_30d_80syms.pkl'
        with open(path, 'rb') as f:
            data = pickle.load(f)['data']
        res = {}
        for sym, df_5m in data.items():
            if len(df_5m) >= 500:
                res[sym] = resample_ohlcv(df_5m, 15)
        return res
    else:
        raise ValueError(f"Unknown timeframe: {timeframe}")


def backtest_single_symbol(
    df: pd.DataFrame,
    symbol: str,
    lag_bars: int = 1,
    exit_model: str = 'two_pole_1.5rr',
    taker_fee: float = 0.00055,
    slippage: float = 0.0003
):
    """
    Backtests BigBeluga strategy on a single symbol dataframe.
    """
    n = len(df)
    if n < 250:
        return []

    # Compute Indicators
    tp_df = two_pole_oscillator(df, length=15)
    vv_df = volumatic_vidya(df, vidya_length=34, vidya_momentum=20, band_distance=2.0)

    c = df['close'].values.astype(float)
    h = df['high'].values.astype(float)
    l = df['low'].values.astype(float)
    o = df['open'].values.astype(float)
    ts = df['timestamp'].values

    two_p = tp_df['two_p'].values
    buy_sig = tp_df['buy_signal_strict'].values
    sell_sig = tp_df['sell_signal_strict'].values
    tp_buy_line = tp_df['buy_line'].values
    tp_sell_line = tp_df['sell_line'].values
    tp_area = tp_df['area'].values

    is_trend_up = vv_df['is_trend_up'].values
    delta_vol = vv_df['delta_volume_pct'].values

    # Precalculate ATR 14 for alternative exit model
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr14 = pd.Series(tr).rolling(14, min_periods=5).mean().values

    trades = []
    in_trade = False
    side = None
    entry_idx = 0
    entry_price = 0.0
    sl_price = 0.0
    tp_price = 0.0
    tp1_price = 0.0
    tp1_hit = False

    for i in range(120, n - 20):
        if in_trade:
            bars_held = i - entry_idx
            cur_high = h[i]
            cur_low = l[i]
            cur_close = c[i]

            # Evaluate Exits based on exit_model
            if exit_model.startswith('two_pole_') or exit_model == 'atr_2.0rr':
                hit_tp = False
                hit_sl = False

                if side == 'LONG':
                    hit_sl = cur_low <= sl_price
                    hit_tp = cur_high >= tp_price
                else: # SHORT
                    hit_sl = cur_high >= sl_price
                    hit_tp = cur_low <= tp_price

                # Max timeout: 48 bars
                timeout = bars_held >= 48

                if hit_tp or hit_sl or timeout:
                    if hit_tp:
                        exit_p = tp_price
                        reason = 'TP'
                    elif hit_sl:
                        exit_p = sl_price
                        reason = 'SL'
                    else:
                        exit_p = cur_close
                        reason = 'Timeout'

                    raw_ret = (exit_p - entry_price) / entry_price if side == 'LONG' else (entry_price - exit_p) / entry_price
                    net_ret = raw_ret - (2 * taker_fee) - (2 * slippage)

                    trades.append({
                        'symbol': symbol,
                        'side': side,
                        'entry_time': ts[entry_idx],
                        'exit_time': ts[i],
                        'entry_price': entry_price,
                        'exit_price': exit_p,
                        'reason': reason,
                        'net_ret_pct': net_ret * 100.0,
                        'bars_held': bars_held
                    })
                    in_trade = False
                    continue

            elif exit_model == 'partial_scaleout':
                # 50% at 1.0 R:R -> Move SL to BE, remaining 50% at 2.5 R:R
                hit_sl = False
                hit_tp2 = False

                if side == 'LONG':
                    if not tp1_hit and cur_high >= tp1_price:
                        tp1_hit = True
                        sl_price = entry_price  # Move SL to Breakeven
                    hit_sl = cur_low <= sl_price
                    hit_tp2 = cur_high >= tp_price
                else:
                    if not tp1_hit and cur_low <= tp1_price:
                        tp1_hit = True
                        sl_price = entry_price  # Move SL to Breakeven
                    hit_sl = cur_high >= sl_price
                    hit_tp2 = cur_low <= tp_price

                timeout = bars_held >= 48

                if hit_tp2 or hit_sl or timeout:
                    if tp1_hit:
                        # 50% was closed at TP1
                        raw_ret1 = (tp1_price - entry_price) / entry_price if side == 'LONG' else (entry_price - tp1_price) / entry_price
                        if hit_tp2:
                            raw_ret2 = (tp_price - entry_price) / entry_price if side == 'LONG' else (entry_price - tp_price) / entry_price
                            reason = 'TP1+TP2'
                        elif hit_sl:
                            raw_ret2 = 0.0 # Breakeven
                            reason = 'TP1+BE'
                        else:
                            raw_ret2 = (cur_close - entry_price) / entry_price if side == 'LONG' else (entry_price - cur_close) / entry_price
                            reason = 'TP1+Timeout'
                        total_raw_ret = 0.5 * raw_ret1 + 0.5 * raw_ret2
                    else:
                        # TP1 was not hit, entire trade hit SL or Timeout
                        if hit_sl:
                            exit_p = sl_price
                            reason = 'SL'
                        else:
                            exit_p = cur_close
                            reason = 'Timeout'
                        total_raw_ret = (exit_p - entry_price) / entry_price if side == 'LONG' else (entry_price - exit_p) / entry_price

                    net_ret = total_raw_ret - (2 * taker_fee) - (2 * slippage)
                    trades.append({
                        'symbol': symbol,
                        'side': side,
                        'entry_time': ts[entry_idx],
                        'exit_time': ts[i],
                        'entry_price': entry_price,
                        'exit_price': cur_close,
                        'reason': reason,
                        'net_ret_pct': net_ret * 100.0,
                        'bars_held': bars_held
                    })
                    in_trade = False
                    continue

        else:
            # Check for Signals at bar i
            # User Criteria:
            # Long: buy_sig (two_p < -0.5 cross) AND is_trend_up == True AND delta_vol > +20
            # Short: sell_sig (two_p > +0.5 cross) AND is_trend_up == False AND delta_vol < -20
            is_long_signal = buy_sig[i] and is_trend_up[i] and (delta_vol[i] > 20.0)
            is_short_signal = sell_sig[i] and (not is_trend_up[i]) and (delta_vol[i] < -20.0)

            if is_long_signal or is_short_signal:
                exec_idx = i + lag_bars
                if exec_idx >= n:
                    continue

                in_trade = True
                side = 'LONG' if is_long_signal else 'SHORT'
                entry_idx = exec_idx
                entry_price = o[exec_idx]
                tp1_hit = False

                # Stop Loss and Take Profit Determination
                if exit_model.startswith('two_pole_'):
                    rr_ratio = float(exit_model.split('_')[2].replace('rr', ''))
                    if side == 'LONG':
                        sl_price = tp_buy_line[i]
                        risk = entry_price - sl_price
                        # Safety check on risk bounds: minimum 0.3%, max 3.5%
                        if risk <= entry_price * 0.003:
                            sl_price = entry_price * 0.99
                            risk = entry_price * 0.01
                        elif risk > entry_price * 0.035:
                            sl_price = entry_price * 0.965
                            risk = entry_price * 0.035
                        tp_price = entry_price + rr_ratio * risk
                    else: # SHORT
                        sl_price = tp_sell_line[i]
                        risk = sl_price - entry_price
                        if risk <= entry_price * 0.003:
                            sl_price = entry_price * 1.01
                            risk = entry_price * 0.01
                        elif risk > entry_price * 0.035:
                            sl_price = entry_price * 1.035
                            risk = entry_price * 0.035
                        tp_price = entry_price - rr_ratio * risk

                elif exit_model == 'partial_scaleout':
                    if side == 'LONG':
                        sl_price = tp_buy_line[i]
                        risk = entry_price - sl_price
                        if risk <= entry_price * 0.003:
                            sl_price = entry_price * 0.99
                            risk = entry_price * 0.01
                        elif risk > entry_price * 0.035:
                            sl_price = entry_price * 0.965
                            risk = entry_price * 0.035
                        tp1_price = entry_price + 1.0 * risk
                        tp_price = entry_price + 2.5 * risk
                    else:
                        sl_price = tp_sell_line[i]
                        risk = sl_price - entry_price
                        if risk <= entry_price * 0.003:
                            sl_price = entry_price * 1.01
                            risk = entry_price * 0.01
                        elif risk > entry_price * 0.035:
                            sl_price = entry_price * 1.035
                            risk = entry_price * 0.035
                        tp1_price = entry_price - 1.0 * risk
                        tp_price = entry_price - 2.5 * risk

                elif exit_model == 'atr_2.0rr':
                    atr_val = atr14[i] if not np.isnan(atr14[i]) and atr14[i] > 0 else entry_price * 0.01
                    sl_dist = 1.5 * atr_val
                    if side == 'LONG':
                        sl_price = entry_price - sl_dist
                        tp_price = entry_price + 2.0 * sl_dist
                    else:
                        sl_price = entry_price + sl_dist
                        tp_price = entry_price - 2.0 * sl_dist

    return trades


def run_grid_backtest():
    """
    Executes backtest across timeframes (1m, 5m, 15m),
    execution delays (Immediate vs 2-candle lag),
    and SL/TP models.
    """
    timeframes = ['1m', '5m', '15m']
    lags = [
        (1, 'Immediate (Bar i+1 Open)'),
        (2, '2-Candle Lag (Bar i+2 Open)')
    ]
    exit_models = [
        ('two_pole_1.0rr', 'Two-Pole Line SL (1.0 R:R)'),
        ('two_pole_1.5rr', 'Two-Pole Line SL (1.5 R:R) [Benchmark]'),
        ('two_pole_2.0rr', 'Two-Pole Line SL (2.0 R:R)'),
        ('partial_scaleout', 'Scale-Out (50% @ 1.0 RR -> BE, 50% @ 2.5 RR)'),
        ('atr_2.0rr', 'ATR SL (1.5x ATR, 2.0 R:R TP)')
    ]

    all_summary = []

    for tf in timeframes:
        print(f"\n================================================================================")
        print(f"LOADING DATASET FOR TIMEFRAME: {tf}")
        print(f"================================================================================")
        universe = load_dataset(tf)
        print(f"Loaded {len(universe)} symbols for {tf}.")

        for lag_val, lag_label in lags:
            for exit_key, exit_label in exit_models:
                all_trades = []
                for sym, df in universe.items():
                    tr = backtest_single_symbol(df, sym, lag_bars=lag_val, exit_model=exit_key)
                    all_trades.extend(tr)

                df_tr = pd.DataFrame(all_trades)
                total_trades = len(df_tr)

                if total_trades > 0:
                    wins = df_tr[df_tr['net_ret_pct'] > 0]
                    losses = df_tr[df_tr['net_ret_pct'] <= 0]
                    wr = len(wins) / total_trades * 100.0
                    total_pnl = df_tr['net_ret_pct'].sum()
                    avg_pnl = df_tr['net_ret_pct'].mean()
                    gross_win = wins['net_ret_pct'].sum()
                    gross_loss = abs(losses['net_ret_pct'].sum())
                    pf = gross_win / gross_loss if gross_loss > 0 else np.nan
                    
                    # Cumulative drawdown
                    cum = df_tr['net_ret_pct'].cumsum()
                    peak = cum.cummax()
                    dd = peak - cum
                    max_dd = dd.max()

                    # Long vs Short breakdown
                    long_tr = df_tr[df_tr['side'] == 'LONG']
                    short_tr = df_tr[df_tr['side'] == 'SHORT']
                    long_wr = (long_tr['net_ret_pct'] > 0).mean() * 100.0 if len(long_tr) > 0 else 0.0
                    short_wr = (short_tr['net_ret_pct'] > 0).mean() * 100.0 if len(short_tr) > 0 else 0.0

                    all_summary.append({
                        'tf': tf,
                        'timing': lag_label,
                        'exit_model': exit_label,
                        'trades': total_trades,
                        'longs': len(long_tr),
                        'shorts': len(short_tr),
                        'wr': wr,
                        'long_wr': long_wr,
                        'short_wr': short_wr,
                        'pf': pf,
                        'avg_pnl': avg_pnl,
                        'total_pnl': total_pnl,
                        'max_dd': max_dd
                    })

                    print(f"TF={tf:<3} | {lag_label:<25} | {exit_label:<45} | Trades={total_trades:>5} | WR={wr:>5.1f}% | PF={pf:>4.2f} | Avg={avg_pnl:>+5.2f}% | MaxDD={max_dd:>5.1f}%")
                else:
                    print(f"TF={tf:<3} | {lag_label:<25} | {exit_label:<45} | NO TRADES FOUND")

    df_sum = pd.DataFrame(all_summary)
    os.makedirs('backtest_results', exist_ok=True)
    df_sum.to_csv('backtest_results/bigbeluga_two_pole_vidya_summary.csv', index=False)
    print("\nSuccessfully saved full grid search results to: backtest_results/bigbeluga_two_pole_vidya_summary.csv")


if __name__ == '__main__':
    run_grid_backtest()
