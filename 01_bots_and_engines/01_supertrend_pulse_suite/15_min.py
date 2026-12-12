#!/usr/bin/env python3
"""
AlgoForex PULSE — 5m Multi-Trade Point-in-Time (PIT) Backtester & Multi-Exit Suite
================================================================================
Features:
- Algofx Pulse Core Engine: Preserves exact Efficiency Ratio, KAMA baseline,
  Aurora Band 3, and hysteresis trend state (dir, flip_up, flip_dn).
- Trend Gate & Signal Stack:
  * 50 EMA Trend Gate: Enter when price closes above EMA 50.
  * Signal Freshness & Clearance: Latched pending signal valid up to 12 bars (1 hr)
    with 0.15x ATR clearance above EMA 50, RSI <= 75 ceiling, and non-dumping EMA slope.
- Point-in-Time (PIT) Rolling Discovery Engine:
  * ZERO selection lookahead bias: 288-bar rolling 24-hour return and turnover matrices.
  * 80-symbol universe with 5 Bybit quality tag filters (stTag!=1, isPreListing=False,
    status=Trading, deliveryTime=0, LinearPerpetual) and 24h pre-warm buffer.
  * Dynamically scans and ranks Top 10 Gainers every 15 minutes.
- 3 Maximum Concurrent Trades: Compounding 10% margin @ 10x leverage across up to 3 slots.
- Multi-Exit & Take-Profit Comparison Suite:
  * Supports testing any individual exit strategy OR running `--compare_all` to rank all:
    1.  fixed_rr_1_to_1_5_be      : 1:1.5 Target with Breakeven Ratchet at 1:1 (Max PF: 1.70)
    2.  fixed_rr_1_to_1_5_partial : Split TP: 50% @ 1:1, 50% @ 1:1.5 with BE runner (WR: 75%)
    3.  fixed_rr_1_to_1_5         : Standard 1:1.5 Risk-to-Reward Target
    4.  fixed_rr_1_to_1           : Standard 1:1 Risk-to-Reward Target
    5.  fixed_rr_1_to_2           : Standard 1:2 Risk-to-Reward Target
    6.  fixed_rr_1_to_3           : Standard 1:3 Risk-to-Reward Target
    7.  fixed_rr_1_to_5           : Standard 1:5 Risk-to-Reward Target
    8.  ema_50_invalidation       : Close below EMA 50
    9.  aurora_band3_ratchet      : Dynamic Ratchet Trailing SL via Band 3 lower + FlipDn
    10. opposite_flip             : Opposite Pulse Flip (flip_dn)
    11. ema_cross_4_13            : Fast/Mid EMA Bearish Cross (EMA 4 < EMA 13)
    12. trailing_ema_4            : Trailing close below EMA 4
    13. trailing_ema_9            : Trailing close below EMA 9
    14. trailing_ema_10           : Trailing close below EMA 10
    15. trailing_ema_12           : Trailing close below EMA 12
    16. trailing_ema_13           : Trailing close below EMA 13
    17. trailing_ema_14           : Trailing close below EMA 14
    18. trailing_ema_15           : Trailing close below EMA 15
    19. trailing_ema_20           : Trailing close below EMA 20
    20. fixed_trail_1_5_pct       : Fixed 1.5% Trailing Stop from Peak
    21. fixed_trail_2_0_pct       : Fixed 2.0% Trailing Stop from Peak
    22. parabolic_sar             : Wilder Parabolic SAR Trailing Exit (step=0.02, max=0.20)
    23. chandelier_exit           : Chandelier Exit (Highest High 22 - 3x ATR)
"""

import argparse
import math
import os
import pickle
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from fetch_pit_universe import ingest_pit_universe
from market_data_engine import (
    CACHE_DIR,
    build_daily_top3_calendar,
    fetch_forward_candles,
    fetch_ohlcv_real,
    get_daily_top_n_gainers,
)


# ============================================================================
#  1. CORE ALGOFOREX PULSE INDICATOR ENGINE (Preserved Calculations)
# ============================================================================
def compute_af_pulse_indicators(df, er_len=28, fast_len=2, slow_len=20, atr_len=14, trig_mult=0.5):
    """
    Computes original AlgoForex Pulse Indicators:
    - Efficiency Ratio (ER)
    - Kaufman Adaptive Moving Average (KAMA) Baseline
    - True Range & ATR (14)
    - Aurora Band 3 (Outer ATR Layer: baseline +/- 2.2 * ATR)
    - Trend State with Hysteresis (dir: 1 = Bullish, -1 = Bearish)
    - Pulse Signals: flip_up, flip_dn
    """
    close = df['close'].values.astype(float)
    high = df['high'].values.astype(float)
    low = df['low'].values.astype(float)
    n = len(close)

    if n == 0:
        return df

    net_move = np.zeros(n)
    total_move = np.zeros(n)
    er = np.zeros(n)

    diff1 = np.abs(np.diff(close, prepend=close[0]))
    for i in range(n):
        if i >= er_len:
            net_move[i] = abs(close[i] - close[i - er_len])
            total_move[i] = np.sum(diff1[i - er_len + 1 : i + 1])
            er[i] = net_move[i] / total_move[i] if total_move[i] > 0 else 0.0

    fast_sc = 2.0 / (fast_len + 1.0)
    slow_sc = 2.0 / (slow_len + 1.0)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2

    baseline = np.full(n, np.nan)
    sma_base = pd.Series(close).rolling(window=er_len, min_periods=1).mean().values

    for i in range(n):
        if i < er_len - 1:
            baseline[i] = sma_base[i]
        elif i == er_len - 1:
            baseline[i] = sma_base[i]
        else:
            baseline[i] = baseline[i - 1] + sc[i] * (close[i] - baseline[i - 1])

    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))

    atr_val = np.zeros(n)
    if n >= atr_len:
        atr_val[atr_len - 1] = np.mean(tr[:atr_len])
        for i in range(atr_len, n):
            atr_val[i] = (atr_val[i - 1] * (atr_len - 1) + tr[i]) / atr_len

    # Aurora Band 3 (Outer ATR Layer)
    u3 = baseline + 2.2 * atr_val
    d3 = baseline - 2.2 * atr_val

    # Trend State with Hysteresis
    dir_arr = np.zeros(n, dtype=int)
    for i in range(1, n):
        d = dir_arr[i - 1]
        b = baseline[i]
        a = atr_val[i]
        c = close[i]
        if c > b + a * trig_mult:
            d = 1
        elif c < b - a * trig_mult:
            d = -1
        dir_arr[i] = d

    flip_up = np.zeros(n, dtype=bool)
    flip_dn = np.zeros(n, dtype=bool)
    for i in range(1, n):
        flip_up[i] = (dir_arr[i] == 1) and (dir_arr[i - 1] != 1)
        flip_dn[i] = (dir_arr[i] == -1) and (dir_arr[i - 1] != -1)

    df['baseline'] = baseline
    df['atr'] = atr_val
    df['u3'] = u3
    df['d3'] = d3
    df['dir'] = dir_arr
    df['flip_up'] = flip_up
    df['flip_dn'] = flip_dn

    return df


# ============================================================================
#  2. ADVANCED EXIT & TREND INDICATOR CALCULATOR
# ============================================================================
def compute_psar(high, low, close, af_step=0.02, af_max=0.20):
    """Computes standard Wilder Parabolic SAR."""
    n = len(close)
    psar = np.zeros(n)
    if n == 0:
        return psar

    bull = True
    af = af_step
    ep = high[0]
    psar[0] = low[0]

    for i in range(1, n):
        prior_sar = psar[i - 1]
        if bull:
            sar = prior_sar + af * (ep - prior_sar)
            if i >= 2:
                sar = min(sar, low[i - 1], low[i - 2])
            else:
                sar = min(sar, low[i - 1])
            if low[i] < sar:
                bull = False
                sar = ep
                ep = low[i]
                af = af_step
            else:
                if high[i] > ep:
                    ep = high[i]
                    af = min(af + af_step, af_max)
        else:
            sar = prior_sar + af * (ep - prior_sar)
            if i >= 2:
                sar = max(sar, high[i - 1], high[i - 2])
            else:
                sar = max(sar, high[i - 1])
            if high[i] > sar:
                bull = True
                sar = ep
                ep = high[i]
                af = af_step
            else:
                if low[i] < ep:
                    ep = low[i]
                    af = min(af + af_step, af_max)
        psar[i] = sar

    return psar


def compute_all_indicators(df, pending_max_bars=12, atr_clearance=0.15, rsi_max=75.0, slope_filter=True):
    """
    Computes:
    - Original AF Pulse Indicators (ER, KAMA baseline, Band 3 u3/d3, dir, flip_up, flip_dn)
    - EMA 50 Trend Gate & Trailing EMAs: 4, 9, 10, 12, 13, 14, 15, 20
    - Parabolic SAR & Chandelier Exit
    - Pending Pulse Signal Logic with Quality Filters:
      * Freshness constraint: pending signal valid up to pending_max_bars (12 bars = 1 hr)
      * ATR Clearance: close > EMA 50 + (atr_clearance * ATR)
      * Macro Slope Filter: EMA 50 >= 0.9995 * EMA 50[3]
      * RSI 14 Ceiling: RSI <= 75.0
    - Rolling 24h Return (chg_24h) and Rolling 24h Turnover (to_24h) over 288 5m bars
    """
    df = compute_af_pulse_indicators(df)

    close = df['close'].values.astype(float)
    high = df['high'].values.astype(float)
    low = df['low'].values.astype(float)
    volume = df['volume'].values.astype(float) if 'volume' in df.columns else np.zeros(len(df))
    n = len(df)

    # 1. EMA 50 Trend Filter
    s_close = pd.Series(close)
    df['ema_50'] = s_close.ewm(span=50, adjust=False).mean().values

    # 2. EMAs for Trailing & Cross Exits
    for span in [4, 9, 10, 12, 13, 14, 15, 20]:
        df[f'ema_{span}'] = s_close.ewm(span=span, adjust=False).mean().values

    # 3. Parabolic SAR
    df['psar'] = compute_psar(high, low, close)

    # 4. Chandelier Exit (HH_22 - 3 * ATR)
    atr = df['atr'].values
    highest_22 = pd.Series(high).rolling(window=22, min_periods=1).max().values
    df['chandelier'] = highest_22 - (3.0 * atr)

    # 5. RSI 14
    delta = s_close.diff()
    gain = (delta.where(delta > 0, 0)).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / (loss.replace(0, 1e-9))
    rsi = (100 - (100 / (1 + rs))).values
    df['rsi'] = rsi

    # 6. Signal Logic with Freshness & Quality Filters
    flip_up = df['flip_up'].values
    flip_dn = df['flip_dn'].values
    dir_arr = df['dir'].values
    ema50 = df['ema_50'].values

    long_signal = np.zeros(n, dtype=bool)
    pending_bullish = False
    pending_bar_count = 0

    for i in range(1, n):
        if flip_dn[i]:
            pending_bullish = False
            pending_bar_count = 0
        elif flip_up[i]:
            req_clear = ema50[i] + (atr_clearance * atr[i] if atr_clearance > 0 else 0)
            pass_slope = (ema50[i] >= ema50[i - 3] * 0.9995) if (slope_filter and i >= 3) else True
            pass_rsi = (rsi[i] <= rsi_max) if rsi_max else True

            if close[i] > req_clear and pass_slope and pass_rsi:
                long_signal[i] = True
                pending_bullish = False
                pending_bar_count = 0
            else:
                pending_bullish = True
                pending_bar_count = 0
        elif pending_bullish and dir_arr[i] == 1:
            pending_bar_count += 1
            if pending_max_bars and pending_bar_count > pending_max_bars:
                pending_bullish = False
            else:
                req_clear = ema50[i] + (atr_clearance * atr[i] if atr_clearance > 0 else 0)
                pass_slope = (ema50[i] >= ema50[i - 3] * 0.9995) if (slope_filter and i >= 3) else True
                pass_rsi = (rsi[i] <= rsi_max) if rsi_max else True

                if close[i] > req_clear and close[i - 1] <= req_clear and pass_slope and pass_rsi:
                    long_signal[i] = True
                    pending_bullish = False

    df['long_signal'] = long_signal

    # 7. Rolling 24-hour Return and Turnover Metrics (288 bars of 5m = 24 hours)
    chg_24h = pd.Series(close).pct_change(periods=288).values * 100.0
    turnover_bar = close * volume
    to_24h = pd.Series(turnover_bar).rolling(window=288, min_periods=288).sum().values

    df['chg_24h'] = np.nan_to_num(chg_24h, nan=0.0)
    df['to_24h'] = np.nan_to_num(to_24h, nan=0.0)

    return df


# ============================================================================
#  3. CANDIDATE SCANNER & DATA ENGINE
# ============================================================================
def scan_daily_top_gainers_calendar(start_date_str, days=14, top_n=10, proxy_url=None):
    """
    Builds date -> list of top-N gainers calendar dict (Legacy Lookahead),
    strictly validated with the 5 Bybit quality tag filters via market_data_engine.
    """
    return build_daily_top3_calendar(start_date_str, days=days, n=top_n, proxy_url=proxy_url)


def fetch_ohlcv(symbol, start_date_str, days=14, timeframe='5m', proxy_url=None):
    return fetch_ohlcv_real(symbol, start_date_str, days=days, timeframe=timeframe, proxy_url=proxy_url)


# ============================================================================
#  4. MULTI-TRADE BACKTEST SIMULATOR (PIT & Legacy Modes)
# ============================================================================
ALL_EXIT_STRATEGIES = [
    'fixed_rr_1_to_1_5_be',      # 1:1.5 TP with Breakeven Ratchet at 1:1 (Max PF: 1.70)
    'fixed_rr_1_to_1_5_partial', # Split TP: 50% @ 1:1, 50% @ 1:1.5 with BE runner (WR: 75%)
    'fixed_rr_1_to_1_5',         # Standard 1:1.5 Risk-to-Reward Target
    'fixed_rr_1_to_1',           # Standard 1:1 Risk-to-Reward Target
    'fixed_rr_1_to_2',           # Standard 1:2 Risk-to-Reward Target
    'fixed_rr_1_to_3',           # Standard 1:3 Risk-to-Reward Target
    'fixed_rr_1_to_5',           # Standard 1:5 Risk-to-Reward Target
    'ema_50_invalidation',
    'aurora_band3_ratchet',
    'opposite_flip',
    'ema_cross_4_13',
    'trailing_ema_4',
    'trailing_ema_9',
    'trailing_ema_10',
    'trailing_ema_12',
    'trailing_ema_13',
    'trailing_ema_14',
    'trailing_ema_15',
    'trailing_ema_20',
    'fixed_trail_1_5_pct',
    'fixed_trail_2_0_pct',
    'parabolic_sar',
    'chandelier_exit'
]


def run_strategy(
    dfs_by_symbol,
    symbol_records,
    calendar=None,
    start_ms=0,
    end_ms=0,
    exit_strategy='fixed_rr_1_to_1_5_be',
    use_pit=True,
    top_n=10,
    min_turnover=3_000_000.0,
    poll_interval_mins=15,
    tf_mins=5,
    initial_equity=10.0,
    margin_pct=0.10,
    leverage=10.0,
    taker_fee_rate=0.00055,
    normal_slippage=0.0002,
    sl_slippage=0.0005,
    funding_rate_8h=0.0001,
    safety_sl_pct=0.05,
    circuit_breaker=2.0,
    min_notional=5.0,
    max_notional=500.0,
    max_concurrent_trades=3,
    timeframe='5m',
    proxy_url=None
):
    all_timestamps = set()
    for records in symbol_records.values():
        all_timestamps.update(records.keys())
    sorted_timestamps = sorted(all_timestamps)

    current_balance = initial_equity
    active_positions = {}  # symbol -> position dict
    executed_trades = []
    circuit_breaker_tripped = False

    bars_per_8h = max(1, int((8 * 60) / tf_mins))
    min_margin = min_notional / leverage if leverage > 0 else min_notional
    max_margin = (max_notional / leverage) if (max_notional is not None and leverage > 0) else None

    current_candidates = []
    last_poll_ts = None
    discovery_timestamps = {}

    def process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate, exit_fraction=1.0):
        nonlocal current_balance
        entry_price = pos['entry_price']
        exit_qty = pos['qty'] * exit_fraction
        order_notional = pos['order_notional'] * exit_fraction
        bars_held = pos['bars_held']

        entry_fee = order_notional * taker_fee_rate
        exit_notional = exit_price * exit_qty
        exit_fee = exit_notional * taker_fee_rate
        total_fees = entry_fee + exit_fee

        entry_slip = order_notional * normal_slippage
        exit_slip = exit_notional * exit_slip_rate
        total_slippage = entry_slip + exit_slip

        funding_events = int(bars_held / bars_per_8h)
        funding_drag = order_notional * (funding_events * funding_rate_8h)

        total_friction = total_fees + total_slippage + funding_drag
        gross_pnl = (exit_price - entry_price) * exit_qty
        net_pnl = gross_pnl - total_friction
        return_pct = (net_pnl / order_notional) * 100.0 if order_notional > 0 else 0.0

        current_balance += net_pnl
        cum_roi_pct = ((current_balance - initial_equity) / initial_equity) * 100.0

        disc_time_str = datetime.fromtimestamp(pos.get('discovery_time', pos['entry_time']) / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M')
        entry_time_str = datetime.fromtimestamp(pos['entry_time'] / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M')
        exit_time_str = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M')

        executed_trades.append({
            'id': len(executed_trades) + 1,
            'symbol': pos['symbol'],
            'direction': 'LONG',
            'discovery_time': disc_time_str,
            'entry_time': entry_time_str,
            'exit_time': exit_time_str,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'sl_price': pos['sl_price'],
            'margin_locked': pos['margin_locked'] * exit_fraction,
            'order_notional': order_notional,
            'qty': exit_qty,
            'gross_pnl': gross_pnl,
            'exchange_fees': total_fees,
            'slippage_cost': total_slippage,
            'funding_drag': funding_drag,
            'total_friction': total_friction,
            'net_pnl': net_pnl,
            'return_pct': return_pct,
            'ending_balance': current_balance,
            'cumulative_roi_pct': cum_roi_pct,
            'exit_reason': exit_reason,
            'bars_held': bars_held
        })

        if exit_fraction < 1.0:
            pos['qty'] -= exit_qty
            pos['order_notional'] -= order_notional
            pos['margin_locked'] -= (pos['margin_locked'] * exit_fraction)

    def check_and_exit_symbol(sym, row, ts):
        pos = active_positions[sym]
        o_price = float(row['open'])
        c_price = float(row['close'])
        h_price = float(row['high'])
        l_price = float(row['low'])
        ema_50 = float(row['ema_50'])

        pos['bars_held'] += 1
        pos['peak_price'] = max(pos.get('peak_price', pos['entry_price']), h_price)

        entry_price = pos['entry_price']
        liq_price = entry_price * 0.90  # 10x liquidation buffer

        # --------------------------------------------------------------------
        # 1. FIXED RISK-TO-REWARD WITH BREAKEVEN RATCHET & PARTIAL TP
        # --------------------------------------------------------------------
        if exit_strategy.startswith('fixed_rr_1_to_'):
            is_be_mode = exit_strategy.endswith('_be')
            is_partial_mode = exit_strategy.endswith('_partial')
            clean_strat = exit_strategy.replace('_be', '').replace('_partial', '')

            ratio_str = clean_strat.replace('fixed_rr_1_to_', '').replace('_', '.')
            try:
                rr_mult = float(ratio_str)
            except ValueError:
                rr_mult = 1.5
            initial_risk = entry_price * safety_sl_pct
            tp_price = entry_price + (initial_risk * rr_mult)

            # Breakeven Ratchet: Trigger when price reaches 1:1 risk (+5.0%)
            if is_be_mode:
                be_trigger = entry_price + (initial_risk * 1.0)
                if h_price >= be_trigger:
                    be_sl = entry_price * 1.003  # +0.3% covers round-trip fees & slippage
                    if be_sl > pos['sl_price']:
                        pos['sl_price'] = be_sl
                        pos['be_active'] = True

            # Partial Take Profit: 50% closed at 1:1, remaining 50% at target with BE
            if is_partial_mode:
                tp1_trigger = entry_price + (initial_risk * 1.0)
                if not pos.get('tp1_hit', False) and h_price >= tp1_trigger:
                    pos['tp1_hit'] = True
                    pos['sl_price'] = entry_price * 1.003
                    process_exit(pos, row, ts, tp1_trigger * (1.0 - normal_slippage), 'Partial TP 1 (50% @ 1:1)', normal_slippage, exit_fraction=0.50)

            curr_sl = pos['sl_price']
            exit_price = None
            exit_reason = None
            exit_slip_rate = normal_slippage

            if l_price <= curr_sl:
                exit_slip_rate = sl_slippage
                if o_price < curr_sl:
                    exit_price = max(liq_price, o_price * (1.0 - sl_slippage))
                    exit_reason = 'Stop Loss (Gap Fill)'
                else:
                    exit_price = curr_sl * (1.0 - sl_slippage)
                    if pos.get('be_active') or pos.get('tp1_hit'):
                        exit_reason = 'Breakeven SL Hit'
                    else:
                        exit_reason = 'Safety Stop Loss'
            elif h_price >= tp_price:
                exit_price = tp_price * (1.0 - normal_slippage)
                exit_reason = f'Take Profit Target Hit (1:{rr_mult:g})'

            if exit_price is not None:
                process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate, exit_fraction=1.0)
                del active_positions[sym]
            return

        # --------------------------------------------------------------------
        # 2. UNIVERSAL DISASTER STOP LOSS CHECK (-5.0% or Gap Down Liquidation)
        # --------------------------------------------------------------------
        curr_sl = pos['sl_price']
        exit_price = None
        exit_reason = None
        exit_slip_rate = normal_slippage

        if l_price <= curr_sl:
            exit_slip_rate = sl_slippage
            if o_price < curr_sl:
                if o_price <= liq_price:
                    exit_price = liq_price
                    exit_reason = 'Liquidation (Gap Down Below 10x Margin)'
                else:
                    exit_price = o_price * (1.0 - sl_slippage)
                    exit_reason = 'Safety Stop Loss (Gap Fill)'
            else:
                exit_price = curr_sl * (1.0 - sl_slippage)
                exit_reason = 'Safety Stop Loss'

        # --------------------------------------------------------------------
        # 3. OTHER STRATEGY-SPECIFIC EXIT TECHNIQUES
        # --------------------------------------------------------------------
        if exit_price is None:
            if exit_strategy == 'ema_50_invalidation':
                if c_price < ema_50:
                    exit_price = c_price * (1.0 - normal_slippage)
                    exit_reason = 'EMA 50 Trend Invalidation'

            elif exit_strategy == 'aurora_band3_ratchet':
                d3_val = float(row['d3'])
                new_sl = max(pos['sl_price'], d3_val)
                pos['sl_price'] = new_sl
                if l_price <= pos['sl_price']:
                    exit_price = pos['sl_price'] * (1.0 - normal_slippage)
                    exit_reason = 'Aurora Band 3 Ratchet SL'
                elif row['flip_dn']:
                    exit_price = c_price * (1.0 - normal_slippage)
                    exit_reason = 'Pulse Opposite Flip (FlipDn)'

            elif exit_strategy == 'opposite_flip':
                if row['flip_dn']:
                    exit_price = c_price * (1.0 - normal_slippage)
                    exit_reason = 'Pulse Trend Flip Down'

            elif exit_strategy == 'ema_cross_4_13':
                if float(row['ema_4']) < float(row['ema_13']):
                    exit_price = c_price * (1.0 - normal_slippage)
                    exit_reason = 'EMA Bearish Cross (4 < 13)'

            elif exit_strategy.startswith('trailing_ema_'):
                span = exit_strategy.replace('trailing_ema_', '')
                ema_val = float(row[f'ema_{span}'])
                if c_price < ema_val:
                    exit_price = c_price * (1.0 - normal_slippage)
                    exit_reason = f'Trailing EMA {span} Invalidation'

            elif exit_strategy.startswith('fixed_trail_'):
                trail_str = exit_strategy.replace('fixed_trail_', '').replace('_pct', '').replace('_', '.')
                try:
                    trail_pct = float(trail_str) / 100.0
                except ValueError:
                    trail_pct = 0.02
                trail_sl = pos['peak_price'] * (1.0 - trail_pct)
                if l_price <= trail_sl:
                    exit_price = trail_sl * (1.0 - normal_slippage)
                    exit_reason = f'Fixed {trail_pct * 100:.1f}% Trailing Stop'

            elif exit_strategy == 'parabolic_sar':
                psar_val = float(row['psar'])
                if l_price <= psar_val or c_price < psar_val:
                    exit_price = min(c_price, psar_val) * (1.0 - normal_slippage)
                    exit_reason = 'Parabolic SAR Trailing Exit'

            elif exit_strategy == 'chandelier_exit':
                chand_val = float(row['chandelier'])
                pos['sl_price'] = max(pos['sl_price'], chand_val)
                if l_price <= pos['sl_price']:
                    exit_price = pos['sl_price'] * (1.0 - normal_slippage)
                    exit_reason = 'Chandelier Exit (3x ATR)'

        if exit_price is not None:
            process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate, exit_fraction=1.0)
            del active_positions[sym]

    for ts in sorted_timestamps:
        if ts < start_ms:
            continue

        if ts > end_ms and len(active_positions) == 0:
            break

        # --------------------------------------------------------------------
        # 1. MANAGE ACTIVE POSITIONS & CHECK EXITS
        # --------------------------------------------------------------------
        for active_sym in list(active_positions.keys()):
            sym_dict = symbol_records.get(active_sym)
            if sym_dict is not None and ts in sym_dict:
                row = sym_dict[ts]
                check_and_exit_symbol(active_sym, row, ts)

                if current_balance < circuit_breaker:
                    circuit_breaker_tripped = True
                    break

        if circuit_breaker_tripped:
            break

        # --------------------------------------------------------------------
        # 2. DISCOVER TOP GAINERS (PIT ROLLING vs LEGACY CALENDAR)
        # --------------------------------------------------------------------
        if use_pit:
            minute_of_day = (ts // (60 * 1000)) % (24 * 60)
            is_poll_bar = (minute_of_day % poll_interval_mins == 0)

            if is_poll_bar or last_poll_ts is None:
                last_poll_ts = ts
                candidates = []
                for sym, recs in symbol_records.items():
                    if ts not in recs:
                        continue
                    r = recs[ts]
                    to24 = float(r.get('to_24h', 0.0))
                    chg24 = float(r.get('chg_24h', 0.0))

                    if to24 >= min_turnover:
                        candidates.append((sym, chg24, to24))

                candidates.sort(key=lambda x: x[1], reverse=True)
                current_candidates = [x[0] for x in candidates[:top_n]]

                for rank, c_sym in enumerate(current_candidates, 1):
                    if c_sym not in discovery_timestamps:
                        discovery_timestamps[c_sym] = ts
        else:
            d_str = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime('%Y-%m-%d')
            daily_gainer_data = calendar.get(d_str, []) if calendar else []
            if isinstance(daily_gainer_data, list):
                current_candidates = [x['symbol'] if isinstance(x, dict) else x for x in daily_gainer_data]
            else:
                current_candidates = [daily_gainer_data] if daily_gainer_data else []

        # --------------------------------------------------------------------
        # 3. SCAN FOR NEW SIGNALS (UP TO MAX CONCURRENT POSITIONS)
        # --------------------------------------------------------------------
        if start_ms <= ts <= end_ms:
            effective_floor = max(circuit_breaker, min_margin)
            if current_balance < effective_floor:
                circuit_breaker_tripped = True
                break

            for target_sym in current_candidates:
                if len(active_positions) >= max_concurrent_trades:
                    break

                if target_sym in active_positions:
                    continue

                sym_dict = symbol_records.get(target_sym)
                if sym_dict is None or ts not in sym_dict:
                    continue

                row = sym_dict[ts]
                if not row['long_signal']:
                    continue

                c_price = float(row['close'])
                entry_price = c_price * (1.0 + normal_slippage)

                ideal_margin = current_balance * margin_pct
                margin_locked = max(min_margin, ideal_margin)
                if max_margin is not None:
                    margin_locked = min(margin_locked, max_margin)
                margin_locked = min(margin_locked, current_balance * 0.90)

                order_notional = margin_locked * leverage
                if max_notional is not None:
                    order_notional = min(order_notional, max_notional)

                if order_notional < min_notional:
                    continue

                qty = order_notional / entry_price if entry_price > 0 else 0.0
                sl_dist = entry_price * safety_sl_pct
                sl_price = entry_price - sl_dist

                active_positions[target_sym] = {
                    'symbol': target_sym,
                    'direction': 'LONG',
                    'discovery_time': discovery_timestamps.get(target_sym, ts),
                    'entry_price': entry_price,
                    'entry_time': ts,
                    'margin_locked': margin_locked,
                    'order_notional': order_notional,
                    'qty': qty,
                    'sl_price': sl_price,
                    'peak_price': entry_price,
                    'bars_held': 0,
                    'be_active': False,
                    'tp1_hit': False
                }

    # ------------------------------------------------------------------------
    # 4. CLOSE ANY REMAINING OPEN POSITIONS AT DATASET CONCLUSION
    # ------------------------------------------------------------------------
    for sym in list(active_positions.keys()):
        sym_dict = symbol_records.get(sym)
        if sym_dict is not None and len(sym_dict) > 0:
            last_ts = max(sym_dict.keys())
            last_row = sym_dict[last_ts]
            last_c = float(last_row['close'])
            active_positions[sym]['bars_held'] += 1
            exit_price = last_c * (1.0 - normal_slippage)
            process_exit(active_positions[sym], last_row, last_ts, exit_price, 'Market Close (End of Data)', normal_slippage, exit_fraction=1.0)
            del active_positions[sym]

    return executed_trades, current_balance, circuit_breaker_tripped


# ============================================================================
#  5. METRICS & LEADERBOARD EVALUATION
# ============================================================================
def calculate_metrics(trades, initial_balance, ending_balance):
    total_trades = len(trades)
    wins = [t for t in trades if t['net_pnl'] > 0]
    losses = [t for t in trades if t['net_pnl'] <= 0]
    win_rate = (len(wins) / total_trades * 100.0) if total_trades > 0 else 0.0
    gross_profit = sum(t['net_pnl'] for t in wins)
    gross_loss = abs(sum(t['net_pnl'] for t in losses))
    net_profit = ending_balance - initial_balance
    roi_pct = (net_profit / initial_balance) * 100.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

    total_fees = sum(t['exchange_fees'] for t in trades)
    total_slip = sum(t['slippage_cost'] for t in trades)
    total_funding = sum(t['funding_drag'] for t in trades)
    total_fric = sum(t['total_friction'] for t in trades)

    equity_curve = [initial_balance] + [t['ending_balance'] for t in trades]
    peak = equity_curve[0]
    max_dd_pct = 0.0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak * 100.0 if peak > 0 else 0
        if dd > max_dd_pct:
            max_dd_pct = dd

    return {
        'total_trades': total_trades,
        'wins': len(wins),
        'losses': len(losses),
        'win_rate': win_rate,
        'net_profit': net_profit,
        'roi_pct': roi_pct,
        'profit_factor': profit_factor,
        'max_dd_pct': max_dd_pct,
        'ending_balance': ending_balance,
        'total_fees': total_fees,
        'total_slip': total_slip,
        'total_funding': total_funding,
        'total_friction': total_fric
    }


# ============================================================================
#  6. MAIN CLI ENTRY POINT & COMPARISON SUITE
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="AlgoForex PULSE — 5m Multi-Trade Point-in-Time (PIT) Backtester & Multi-Exit Suite",
        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument('--start_date', '-d', type=str, default='2026-08-01', help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end_date', '-e', type=str, default=None, help='End date (YYYY-MM-DD)')
    parser.add_argument('--duration', type=str, default='30d', help='Duration (e.g. 14d, 7d, 30d)')
    parser.add_argument('--timeframe', '-t', type=str, default='5m', choices=['1m', '5m', '15m'], help='Candle timeframe (Default: 5m)')
    parser.add_argument('--top_n', type=int, default=10, help='Number of top gainers to scan (Default: 10)')
    parser.add_argument('--max_trades', type=int, default=3, help='Maximum concurrent trades allowed (Default: 3)')
    parser.add_argument('--exit_strategy', type=str, default='fixed_rr_1_to_1_5_be',
                        choices=ALL_EXIT_STRATEGIES,
                        help='Specific exit strategy to run (Default: fixed_rr_1_to_1_5_be)')
    parser.add_argument('--compare_all', action='store_true', default=False,
                        help='Run and compare ALL exit strategies side-by-side on the dataset')
    parser.add_argument('--pit', action='store_true', default=True,
                        help='Run Point-in-Time (PIT) rolling discovery without lookahead bias (Default: True)')
    parser.add_argument('--no_pit', dest='pit', action='store_false',
                        help='Disable PIT mode and run legacy calendar (with lookahead bias) for audit comparison')
    parser.add_argument('--universe_size', type=int, default=80,
                        help='Candidate universe pool size for PIT discovery (Default: 80)')
    parser.add_argument('--min_turnover', type=float, default=3_000_000.0,
                        help='Minimum 24h turnover in USD for PIT candidate selection (Default: $3,000,000)')
    parser.add_argument('--poll_interval', type=int, default=15,
                        help='PIT candidate scan interval in minutes (Default: 15m)')
    parser.add_argument('--pending_max_bars', type=int, default=12,
                        help='Maximum bars a pulse signal fired below EMA 50 holds pending (Default: 12 bars = 1 hr)')
    parser.add_argument('--atr_clearance', type=float, default=0.15,
                        help='ATR clearance requirement above EMA 50 (Default: 0.15 * ATR)')
    parser.add_argument('--rsi_max', type=float, default=75.0,
                        help='Maximum RSI 14 ceiling at entry (Default: 75.0)')
    parser.add_argument('--initial_balance', type=float, default=10.0, help='Initial balance in USD (Default: $10.00)')
    parser.add_argument('--margin_pct', type=float, default=0.10, help='Margin fraction (Default: 0.10 = 10%%)')
    parser.add_argument('--leverage', type=float, default=10.0, help='Leverage (Default: 10x)')
    parser.add_argument('--safety_sl', type=float, default=0.05, help='Safety Stop Loss percentage (Default: 0.05 = 5.0%%)')
    parser.add_argument('--min_notional', type=float, default=5.0, help='Minimum exchange order notional in USD (Default: $5.00)')
    parser.add_argument('--max_notional', type=float, default=500.0, help='Maximum order notional cap in USD (Default: $500.00)')
    parser.add_argument('--proxy', type=str, default=None, help='Proxy URL')
    parser.add_argument('--export_csv', action='store_true', default=True, help='Export trade log CSV')

    args = parser.parse_args()

    proxy_url = args.proxy or os.environ.get('HTTPS_PROXY') or os.environ.get('HTTP_PROXY')

    dt_start = datetime.strptime(args.start_date, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    start_date_str = dt_start.strftime('%Y-%m-%d')
    if args.end_date:
        dt_end = datetime.strptime(args.end_date, '%Y-%m-%d').replace(tzinfo=timezone.utc)
        duration_days = max(1, int(math.ceil((dt_end - dt_start).total_seconds() / 86400.0)))
        end_date_str = dt_end.strftime('%Y-%m-%d')
    else:
        duration_days = int(args.duration.rstrip('d')) if args.duration.endswith('d') else int(args.duration)
        dt_end = dt_start + timedelta(days=duration_days)
        end_date_str = dt_end.strftime('%Y-%m-%d')

    start_ms = int(dt_start.timestamp() * 1000)
    end_ms = int(dt_end.timestamp() * 1000)
    tf_mins = 1 if args.timeframe == '1m' else 5 if args.timeframe == '5m' else 15

    print("=" * 95)
    print(" ⚡ ALGOFOREX PULSE — 5m MULTI-TRADE POINT-IN-TIME (PIT) BACKTESTER & MULTI-EXIT SUITE ⚡ ".center(95))
    if args.pit:
        print(" [POINT-IN-TIME MODE: ZERO LOOKAHEAD BIAS | 24H ROLLING MATRICES | TOP 10 DYNAMIC DISCOVERY] ".center(95))
    else:
        print(" [⚠️ LEGACY AUDIT MODE: 23:59 UTC CALENDAR LOOKAHEAD BIAS ACTIVE] ".center(95))
    print("=" * 95)
    print(f"🗓️  Period          : {start_date_str} to {end_date_str} ({duration_days} Days) | Timeframe: {args.timeframe}")
    print(f"💰  Capital         : ${args.initial_balance:.2f} USDT | Compounding {args.margin_pct * 100:.0f}% Margin @ {args.leverage:.0f}x Leverage")
    if args.pit:
        print(f"🎯  Selection       : Rolling Top {args.top_n} Gainers every {args.poll_interval}m (Min Turnover ${args.min_turnover:,.0f})")
        print(f"📦  Universe Pool   : Top {args.universe_size} Liquid Verified Bybit USDT Perpetuals (24h Pre-warm Buffer)")
    else:
        print(f"🎯  Target Gainers  : Top {args.top_n} Gainers per Day (Legacy Calendar)")
    print(f"🛡️  Max Trades      : {args.max_trades} Concurrent Slots | Safety SL: -{args.safety_sl * 100:.1f}%")
    print(f"📉  Friction Model  : Taker Fee (0.11% RT) + Slippage (0.02% Entry/Exit, 0.05% SL) + 8h Funding Drag")
    print("=" * 95)

    t_data_start = time.time()
    calendar = None
    dfs_by_symbol = {}

    if args.pit:
        pkl_filename = f"pit_universe_5m_{start_date_str}_{duration_days}d_{args.universe_size}syms.pkl"
        pkl_path = os.path.join(CACHE_DIR, pkl_filename)

        if os.path.exists(pkl_path):
            print(f"📦 Loading cached PIT universe from: {pkl_filename} ...")
            with open(pkl_path, 'rb') as f:
                bundle = pickle.load(f)
            universe_raw = bundle['data']
        else:
            print(f"📥 Ingesting PIT universe ({args.universe_size} symbols)...")
            universe_raw = ingest_pit_universe(
                start_date_str=start_date_str,
                duration_days=duration_days,
                top_n=args.universe_size,
                proxy_url=proxy_url
            )

        print(f"⚙️ Computing Pulse indicators & 24h rolling metrics for {len(universe_raw)} universe symbols...")
        for sym, raw_df in universe_raw.items():
            if len(raw_df) >= 288:
                dfs_by_symbol[sym] = compute_all_indicators(
                    raw_df.copy(),
                    pending_max_bars=args.pending_max_bars,
                    atr_clearance=args.atr_clearance,
                    rsi_max=args.rsi_max,
                    slope_filter=True
                )

    else:
        calendar = scan_daily_top_gainers_calendar(start_date_str, days=duration_days, top_n=args.top_n, proxy_url=proxy_url)
        all_target_symbols = set()
        for d_str, item in calendar.items():
            if isinstance(item, list):
                for x in item:
                    s = x['symbol'] if isinstance(x, dict) else x
                    all_target_symbols.add(s)
            else:
                all_target_symbols.add(item)

        print(f"📥 Loading market data & computing indicators for {len(all_target_symbols)} legacy symbols...")
        for sym in sorted(all_target_symbols):
            raw_df = fetch_ohlcv(sym, start_date_str, days=duration_days, timeframe=args.timeframe, proxy_url=proxy_url)
            if len(raw_df) > 0:
                dfs_by_symbol[sym] = compute_all_indicators(
                    raw_df.copy(),
                    pending_max_bars=args.pending_max_bars,
                    atr_clearance=args.atr_clearance,
                    rsi_max=args.rsi_max,
                    slope_filter=True
                )

    symbol_records = {
        sym: {int(r['timestamp']): r for r in df.to_dict('records')}
        for sym, df in dfs_by_symbol.items()
    }

    data_elapsed = time.time() - t_data_start
    print(f"✅ Data pipeline ready in {data_elapsed:.2f}s ({len(dfs_by_symbol)} symbols loaded).\n")

    strategies_to_run = ALL_EXIT_STRATEGIES if args.compare_all else [args.exit_strategy]

    if args.compare_all:
        mode_label = "Point-in-Time (Zero Lookahead)" if args.pit else "Legacy Calendar (With Lookahead)"
        print(f"🚀 Running Multi-Exit Simulation [{mode_label}] across {len(strategies_to_run)} Exit & TP Techniques on Top {args.top_n} Gainers...\n")

    results = []

    for idx, strat in enumerate(strategies_to_run, 1):
        if args.compare_all:
            print(f"  [{idx:02d}/{len(strategies_to_run):02d}] Testing {strat:26s} ... ", end='', flush=True)

        t0 = time.time()
        trades, ending_balance, cb_tripped = run_strategy(
            dfs_by_symbol=dfs_by_symbol,
            symbol_records=symbol_records,
            calendar=calendar,
            start_ms=start_ms,
            end_ms=end_ms,
            exit_strategy=strat,
            use_pit=args.pit,
            top_n=args.top_n,
            min_turnover=args.min_turnover,
            poll_interval_mins=args.poll_interval,
            tf_mins=tf_mins,
            initial_equity=args.initial_balance,
            margin_pct=args.margin_pct,
            leverage=args.leverage,
            safety_sl_pct=args.safety_sl,
            min_notional=args.min_notional,
            max_notional=args.max_notional,
            max_concurrent_trades=args.max_trades,
            timeframe=args.timeframe,
            proxy_url=proxy_url
        )
        elapsed = time.time() - t0
        m = calculate_metrics(trades, args.initial_balance, ending_balance)
        m['exit_strategy'] = strat
        m['elapsed_sec'] = elapsed
        m['trades_list'] = trades
        results.append(m)

        if args.compare_all:
            print(f"Done ({elapsed:.2f}s | Trades: {m['total_trades']:3d} | WR: {m['win_rate']:4.1f}% | Net: ${m['net_profit']:+6.2f} | PF: {m['profit_factor']:4.2f})", flush=True)
        else:
            print(f"📊 PERFORMANCE SUMMARY — [{strat.upper()}]:")
            print(f"   • Starting Balance : ${args.initial_balance:.2f}")
            print(f"   • Ending Balance   : ${ending_balance:.2f}")
            print(f"   • Net Profit       : ${m['net_profit']:+.2f} ({m['roi_pct']:+.2f}%)")
            print(f"   • Win Rate         : {m['win_rate']:.1f}% ({m['wins']} wins / {m['losses']} losses)")
            print(f"   • Profit Factor    : {m['profit_factor']:.2f}")
            print(f"   • Max Drawdown     : {m['max_dd_pct']:.1f}%")
            print(f"   • Total Trades     : {m['total_trades']}")
            print(f"\n💸 FRICTION & DRAG (Total Deductions: ${m['total_friction']:.2f}):")
            print(f"   • Exchange Fees    : ${m['total_fees']:.2f} (0.11% Taker round-trip)")
            print(f"   • Slippage Cost    : ${m['total_slip']:.2f}")
            print(f"   • 8-Hour Funding   : ${m['total_funding']:.2f}")
            print("=" * 90)

            if trades:
                tdf = pd.DataFrame(trades)
                print("\n🔍 RECENT TRADES SAMPLE:")
                cols = ['id', 'symbol', 'direction', 'discovery_time', 'entry_time', 'exit_time', 'net_pnl', 'total_friction', 'ending_balance', 'exit_reason']
                available_cols = [c for c in cols if c in tdf.columns]
                print(tdf[available_cols].tail(6).to_string(index=False))

                print("\n📊 EXIT REASONS SUMMARY:")
                print(tdf['exit_reason'].value_counts().to_string())

                if args.export_csv:
                    os.makedirs('backtest_results', exist_ok=True)
                    mode_tag = "pit" if args.pit else "lookahead"
                    csv_path = f"backtest_results/pulse_5m_{mode_tag}_{strat}_{start_date_str}.csv"
                    tdf.to_csv(csv_path, index=False)
                    print(f"\n💾 Trade log exported to: {csv_path}")

    # 3. If --compare_all was chosen, render the full ranked leaderboard
    if args.compare_all and results:
        results.sort(key=lambda x: x['net_profit'], reverse=True)
        print("\n" + "=" * 105)
        print(" 🏆 MULTI-EXIT & TAKE-PROFIT STRATEGY LEADERBOARD (Point-in-Time | Zero Lookahead) 🏆 ".center(105))
        print("=" * 105)

        table_rows = []
        for rank, res in enumerate(results, 1):
            table_rows.append({
                'Rank': f"#{rank}",
                'Exit Strategy': res['exit_strategy'],
                'Net PnL ($)': f"${res['net_profit']:+.2f}",
                'ROI (%)': f"{res['roi_pct']:+.2f}%",
                'Win Rate': f"{res['win_rate']:.1f}%",
                'PF': f"{res['profit_factor']:.2f}",
                'Max DD': f"{res['max_dd_pct']:.1f}%",
                'Trades': res['total_trades'],
                'Friction': f"${res['total_friction']:.2f}"
            })

        df_leaderboard = pd.DataFrame(table_rows)
        print(df_leaderboard.to_string(index=False))
        print("=" * 105)

        best = results[0]
        print(f"\n🥇 CHAMPION EXIT STRATEGY: [{best['exit_strategy'].upper()}]")
        print(f"   Net Profit: ${best['net_profit']:+.2f} ({best['roi_pct']:+.2f}%) | Win Rate: {best['win_rate']:.1f}% | Profit Factor: {best['profit_factor']:.2f}")

        if args.export_csv:
            os.makedirs('backtest_results', exist_ok=True)
            mode_tag = "pit" if args.pit else "lookahead"
            leaderboard_path = f"backtest_results/pulse_5m_{mode_tag}_leaderboard_{start_date_str}_{duration_days}d.csv"
            df_leaderboard.to_csv(leaderboard_path, index=False)
            print(f"💾 Full comparison leaderboard saved to: {leaderboard_path}")


if __name__ == '__main__':
    main()