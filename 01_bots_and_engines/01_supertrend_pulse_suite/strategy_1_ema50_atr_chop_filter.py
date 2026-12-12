#!/usr/bin/env python3
"""
Strategy 1 (ATR Chop Filter): EMA 50 Trend Invalidation + ATR Clearance & Anti-Doji
===================================================================================
Rank: #1 OVERALL CHAMPION (ENHANCED CHOP-REDUCTION VARIANT)
Features:
- ATR Clearance Buffer (Default: 0.15 * ATR above/below EMA 50) to avoid razor-thin line hovering.
- Anti-Doji Volatility Filter (Default: bar range >= 0.30 * ATR) to eliminate dead noise crossovers.
- Full Account Equity Compounding @ 10x leverage with multi-trade concurrency.
- 3-Stage Dynamic Ratchet:
  * Stage 0 (Incubation): Initial -5.0% Safety SL + 5m Close < EMA 50 (breathing room for retest wicks)
  * Stage 1 (Risk Elimination @ +2.5%): Move SL to Entry + 0.3% (Breakeven; trade becomes risk-free)
  * Stage 2 (Parabolic Lock @ +5.0%): Switch exit from EMA 50 to 5m Close < EMA 13 (locks impulse top)
"""

import argparse
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from market_data_engine import (
    CACHE_DIR,
    build_daily_calendar,
    build_daily_top3_calendar,
    fetch_forward_candles,
    fetch_ohlcv_real,
    get_daily_top_n_gainers,
)


# Load environment
def load_env_file(env_path='.env'):
    if os.path.exists(env_path):
        try:
            with open(env_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        k, v = line.split('=', 1)
                        k = k.strip().strip("'").strip('"')
                        v = v.strip().strip("'").strip('"')
                        if k and k not in os.environ:
                            os.environ[k] = v
        except Exception:
            pass


try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    load_env_file()

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

try:
    import ccxt
    HAS_CCXT = True
except ImportError:
    HAS_CCXT = False


def compute_indicators(df, ema_fast=4, ema_mid=13, ema_slow=50, atr_period=14,
                       direction='long_only', filter_weak=True,
                       atr_buffer=0.15, min_bar_atr=0.30):
    close = df['close'].values.astype(float)
    high = df['high'].values.astype(float)
    low = df['low'].values.astype(float)
    n = len(df)

    if n < ema_slow:
        df['ema_fast'] = close
        df['ema_mid'] = close
        df['ema_slow'] = close
        df['atr'] = np.zeros(n)
        df['long_signal'] = False
        df['short_signal'] = False
        return df

    ema4 = pd.Series(close).ewm(span=ema_fast, adjust=False).mean().values
    ema13 = pd.Series(close).ewm(span=ema_mid, adjust=False).mean().values
    ema50 = pd.Series(close).ewm(span=ema_slow, adjust=False).mean().values

    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))

    atr = np.zeros(n)
    if n >= atr_period:
        atr[atr_period - 1] = np.mean(tr[:atr_period])
        for i in range(atr_period, n):
            atr[i] = (atr[i - 1] * (atr_period - 1) + tr[i]) / atr_period

    # RSI (14) for detecting exhausted climax tops and oversold bottoms
    delta = pd.Series(close).diff()
    gain = (delta.where(delta > 0, 0)).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / (loss.replace(0, 1e-9))
    rsi = (100 - (100 / (1 + rs))).values

    # Volume 20-period SMA for institutional continuation filter
    volume = df['volume'].values.astype(float) if 'volume' in df.columns else np.zeros(n)
    vol_sma20 = pd.Series(volume).rolling(window=20, min_periods=1).mean().values

    long_signal = np.zeros(n, dtype=bool)
    short_signal = np.zeros(n, dtype=bool)

    allow_longs = direction in ('long_only', 'both')
    allow_shorts = direction in ('short_only', 'both')

    for i in range(5, n):
        bullish_cross = (ema4[i - 1] <= ema13[i - 1]) and (ema4[i] > ema13[i])
        bearish_cross = (ema4[i - 1] >= ema13[i - 1]) and (ema4[i] < ema13[i])

        bullish_trend = close[i] > ema50[i]
        bearish_trend = close[i] < ema50[i]

        if filter_weak:
            # 1. Candle Body Rule (Upper 60% Close): (close - low) >= 0.40 * (high - low)
            bar_rng = high[i] - low[i]
            upper_40 = ((close[i] - low[i]) >= (0.40 * bar_rng)) if bar_rng > 0 else True

            # 2. Macro Slope Gate: EMA 50 >= 0.9995 * EMA 50[3] (prevents buying active dumps)
            not_dumping = ema50[i] >= (ema50[i - 3] * 0.9995)

            # 3. Smart Climax / Volume Expansion Rule:
            smart_climax = (rsi[i] <= 75.0) or (volume[i] > 2.0 * vol_sma20[i])

            # 4. ATR Clearance Gate (Anti-Chop Line Hovering):
            # Price must push cleanly beyond EMA 50 by atr_buffer * ATR to prevent entering right on the invalidation line
            atr_clear_long = (close[i] >= ema50[i] + (atr_buffer * atr[i])) if atr_buffer > 0 else True
            atr_clear_short = (close[i] <= ema50[i] - (atr_buffer * atr[i])) if atr_buffer > 0 else True

            # 5. Anti-Doji Volatility Energy:
            # Signal candle must have at least min_bar_atr * ATR range to avoid dead noise crossovers
            anti_doji = (bar_rng >= min_bar_atr * atr[i]) if min_bar_atr > 0 else True

            bullish_trend = bullish_trend and not_dumping and smart_climax and upper_40 and atr_clear_long and anti_doji

            # For shorts (if enabled): Only take genuine macro breakdowns
            lower_40 = ((high[i] - close[i]) >= (0.40 * bar_rng)) if bar_rng > 0 else True
            slope_down = ema50[i] < ema50[i - 3]
            not_oversold = rsi[i] >= 25.0
            bearish_trend = bearish_trend and slope_down and not_oversold and lower_40 and atr_clear_short and anti_doji

        if allow_longs and bullish_cross and bullish_trend:
            long_signal[i] = True
        elif allow_shorts and bearish_cross and bearish_trend:
            short_signal[i] = True

    df['ema_fast'] = ema4
    df['ema_mid'] = ema13
    df['ema_slow'] = ema50
    df['atr'] = atr
    df['rsi'] = rsi
    df['long_signal'] = long_signal
    df['short_signal'] = short_signal
    return df


def scan_daily_top_gainers_calendar(start_date_str, days=14, top_n=10, proxy_url=None):
    return build_daily_top3_calendar(start_date_str, days=days, n=top_n, proxy_url=proxy_url)


def fetch_ohlcv(symbol, start_date_str, days=14, timeframe='5m', proxy_url=None):
    return fetch_ohlcv_real(symbol, start_date_str, days=days, timeframe=timeframe, proxy_url=proxy_url)


def run_strategy(dfs_by_symbol, calendar, start_ms, end_ms, tf_mins=5,
                 initial_equity=10.0, margin_pct=0.10, leverage=10.0,
                 taker_fee_rate=0.00055, normal_slippage=0.0002, sl_slippage=0.0005,
                 funding_rate_8h=0.0001, safety_sl_pct=0.05, circuit_breaker=2.0,
                 min_notional=5.0, max_notional=500.0, max_concurrent_trades=3,
                 timeframe='5m', proxy_url=None, direction='long_only', filter_weak=True,
                 atr_buffer=0.15, min_bar_atr=0.30,
                 stage1_gain=0.025, stage2_gain=0.05, be_offset=0.003, use_ratchet=True):
    all_timestamps = set()
    for df in dfs_by_symbol.values():
        all_timestamps.update(df['timestamp'].tolist())
    sorted_timestamps = sorted(all_timestamps)

    row_maps = {sym: df.set_index('timestamp') for sym, df in dfs_by_symbol.items()}
    
    current_balance = initial_equity
    active_positions = {}  # symbol -> position dict
    executed_trades = []
    circuit_breaker_tripped = False

    bars_per_8h = max(1, int((8 * 60) / tf_mins))
    min_margin = min_notional / leverage if leverage > 0 else min_notional
    max_margin = (max_notional / leverage) if (max_notional is not None and leverage > 0) else None

    def process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate):
        nonlocal current_balance
        entry_price = pos['entry_price']
        pos_dir = pos['direction']
        order_notional = pos['order_notional']
        qty = pos['qty']
        bars_held = pos['bars_held']

        entry_fee = order_notional * taker_fee_rate
        exit_notional = exit_price * qty
        exit_fee = exit_notional * taker_fee_rate
        total_fees = entry_fee + exit_fee

        entry_slip = order_notional * normal_slippage
        exit_slip = exit_notional * exit_slip_rate
        total_slippage = entry_slip + exit_slip

        funding_events = int(bars_held / bars_per_8h)
        funding_drag = order_notional * (funding_events * funding_rate_8h)

        total_friction = total_fees + total_slippage + funding_drag
        gross_pnl = (exit_price - entry_price) * qty if pos_dir == 'LONG' else (entry_price - exit_price) * qty
        net_pnl = gross_pnl - total_friction
        return_pct = (net_pnl / order_notional) * 100.0 if order_notional > 0 else 0.0

        current_balance += net_pnl
        cum_roi_pct = ((current_balance - initial_equity) / initial_equity) * 100.0

        executed_trades.append({
            'id': len(executed_trades) + 1,
            'symbol': pos['symbol'],
            'direction': pos_dir,
            'entry_time': datetime.fromtimestamp(pos['entry_time'] / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M'),
            'exit_time': datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M'),
            'entry_price': entry_price,
            'exit_price': exit_price,
            'sl_price': pos['sl_price'],
            'peak_price': pos.get('highest_price', entry_price) if pos_dir == 'LONG' else pos.get('lowest_price', entry_price),
            'stage_reached': pos.get('stage', 0),
            'margin_locked': pos['margin_locked'],
            'order_notional': order_notional,
            'qty': qty,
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

    def check_and_exit_symbol(sym, row, ts):
        pos = active_positions[sym]
        o_price = float(row['open'])
        c_price = float(row['close'])
        h_price = float(row['high'])
        l_price = float(row['low'])
        ema_50 = float(row['ema_slow'])
        ema_13 = float(row['ema_mid'])

        pos['bars_held'] += 1
        pos_dir = pos['direction']
        entry_price = pos['entry_price']
        stage = pos.get('stage', 0)
        curr_sl_start = pos['sl_price']
        liq_price = entry_price * 0.90 if pos_dir == 'LONG' else entry_price * 1.10

        exit_price = None
        exit_reason = None
        exit_slip_rate = normal_slippage

        if pos_dir == 'LONG':
            pos['highest_price'] = max(pos.get('highest_price', entry_price), h_price)

            # 1. Stop Loss / Liquidation check against SL active at bar open
            if l_price <= curr_sl_start:
                exit_slip_rate = sl_slippage
                is_be = stage >= 1 and curr_sl_start >= entry_price
                if o_price < curr_sl_start:
                    if o_price <= liq_price:
                        exit_price = liq_price
                        exit_reason = 'Liquidation (Gap Down Below 10x Margin)'
                    else:
                        exit_price = o_price * (1.0 - sl_slippage)
                        exit_reason = 'Breakeven Stop (Gap Fill)' if is_be else 'Safety Stop Loss (Gap Fill)'
                else:
                    exit_price = curr_sl_start * (1.0 - sl_slippage)
                    exit_reason = f'Breakeven Stop (+{be_offset*100:.1f}%)' if is_be else 'Safety Stop Loss'

            # 2. Dynamic Ratchet Progression (Stage 1 & Stage 2)
            elif use_ratchet:
                # Stage 1: Risk Elimination (+2.5% Gain -> SL to Breakeven +0.3%)
                if h_price >= entry_price * (1.0 + stage1_gain):
                    if pos.get('stage', 0) < 1:
                        pos['stage'] = 1
                    be_sl = entry_price * (1.0 + be_offset)
                    pos['sl_price'] = max(pos['sl_price'], be_sl)

                # Stage 2: Parabolic Lock (+5.0% Gain -> Close < EMA 13 Exit)
                if h_price >= entry_price * (1.0 + stage2_gain):
                    if pos.get('stage', 0) < 2:
                        pos['stage'] = 2
                    be_sl = entry_price * (1.0 + be_offset)
                    pos['sl_price'] = max(pos['sl_price'], be_sl)

                # Intra-bar reversal: Price touched ratchet trigger then dipped to hit new SL
                if pos['sl_price'] > curr_sl_start and l_price <= pos['sl_price']:
                    exit_slip_rate = sl_slippage
                    exit_price = pos['sl_price'] * (1.0 - sl_slippage)
                    exit_reason = f'Breakeven Stop (+{be_offset*100:.1f}%)'

            # 3. Candle Close Exit (if not stopped out)
            if exit_price is None:
                if use_ratchet and pos.get('stage', 0) >= 2:
                    if c_price < ema_13:
                        exit_price = c_price * (1.0 - normal_slippage)
                        exit_reason = 'Parabolic Lock Exit (5m Close < EMA 13)'
                else:
                    if c_price < ema_50:
                        exit_price = c_price * (1.0 - normal_slippage)
                        exit_reason = 'EMA 50 Trend Invalidation'

        else:  # SHORT
            pos['lowest_price'] = min(pos.get('lowest_price', entry_price), l_price)

            # 1. Stop Loss / Liquidation check against SL active at bar open
            if h_price >= curr_sl_start:
                exit_slip_rate = sl_slippage
                is_be = stage >= 1 and curr_sl_start <= entry_price
                if o_price > curr_sl_start:
                    if o_price >= liq_price:
                        exit_price = liq_price
                        exit_reason = 'Liquidation (Gap Up Above 10x Margin)'
                    else:
                        exit_price = o_price * (1.0 + sl_slippage)
                        exit_reason = 'Breakeven Stop (Gap Fill)' if is_be else 'Safety Stop Loss (Gap Fill)'
                else:
                    exit_price = curr_sl_start * (1.0 + sl_slippage)
                    exit_reason = f'Breakeven Stop (+{be_offset*100:.1f}%)' if is_be else 'Safety Stop Loss'

            # 2. Dynamic Ratchet Progression (Stage 1 & Stage 2)
            elif use_ratchet:
                # Stage 1: Risk Elimination (+2.5% Gain -> SL to Breakeven -0.3%)
                if l_price <= entry_price * (1.0 - stage1_gain):
                    if pos.get('stage', 0) < 1:
                        pos['stage'] = 1
                    be_sl = entry_price * (1.0 - be_offset)
                    pos['sl_price'] = min(pos['sl_price'], be_sl)

                # Stage 2: Parabolic Lock (+5.0% Gain -> Close > EMA 13 Exit)
                if l_price <= entry_price * (1.0 - stage2_gain):
                    if pos.get('stage', 0) < 2:
                        pos['stage'] = 2
                    be_sl = entry_price * (1.0 - be_offset)
                    pos['sl_price'] = min(pos['sl_price'], be_sl)

                # Intra-bar reversal: Price touched ratchet trigger then rose to hit new SL
                if pos['sl_price'] < curr_sl_start and h_price >= pos['sl_price']:
                    exit_slip_rate = sl_slippage
                    exit_price = pos['sl_price'] * (1.0 + sl_slippage)
                    exit_reason = f'Breakeven Stop (+{be_offset*100:.1f}%)'

            # 3. Candle Close Exit (if not stopped out)
            if exit_price is None:
                if use_ratchet and pos.get('stage', 0) >= 2:
                    if c_price > ema_13:
                        exit_price = c_price * (1.0 + normal_slippage)
                        exit_reason = 'Parabolic Lock Exit (5m Close > EMA 13)'
                else:
                    if c_price > ema_50:
                        exit_price = c_price * (1.0 + normal_slippage)
                        exit_reason = 'EMA 50 Trend Invalidation'

        if exit_price is not None:
            process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate)
            del active_positions[sym]

    for ts in sorted_timestamps:
        d_str = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime('%Y-%m-%d')
        daily_gainer_data = calendar.get(d_str, [])

        if not daily_gainer_data:
            continue

        # Format candidate symbols for current date
        if isinstance(daily_gainer_data, list):
            gainer_syms = [x['symbol'] if isinstance(x, dict) else x for x in daily_gainer_data]
        else:
            gainer_syms = [daily_gainer_data]

        # Early termination: past backtest window AND no active trades
        if ts > end_ms and len(active_positions) == 0:
            break

        # --------------------------------------------------------------------
        # 1. MANAGE ACTIVE POSITIONS & CHECK EXITS
        # --------------------------------------------------------------------
        for active_sym in list(active_positions.keys()):
            pos_df = row_maps.get(active_sym)
            if pos_df is not None and ts in pos_df.index:
                row = pos_df.loc[ts]
                check_and_exit_symbol(active_sym, row, ts)

                if current_balance < circuit_breaker:
                    circuit_breaker_tripped = True
                    break

        if circuit_breaker_tripped:
            break

        # --------------------------------------------------------------------
        # 2. SCAN FOR NEW TRADE SIGNALS (UP TO MAX CONCURRENT POSITIONS)
        # --------------------------------------------------------------------
        if start_ms <= ts <= end_ms:
            effective_floor = max(circuit_breaker, min_margin)
            if current_balance < effective_floor:
                circuit_breaker_tripped = True
                break

            for target_sym in gainer_syms:
                if len(active_positions) >= max_concurrent_trades:
                    break

                if target_sym in active_positions:
                    continue

                sym_df = row_maps.get(target_sym)
                if sym_df is None or ts not in sym_df.index:
                    continue

                row = sym_df.loc[ts]
                long_sig = row['long_signal']
                short_sig = row['short_signal']

                if not (long_sig or short_sig):
                    continue

                pos_dir = 'LONG' if long_sig else 'SHORT'
                c_price = float(row['close'])
                entry_price = c_price * (1.0 + normal_slippage) if pos_dir == 'LONG' else c_price * (1.0 - normal_slippage)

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
                sl_price = entry_price - sl_dist if pos_dir == 'LONG' else entry_price + sl_dist

                active_positions[target_sym] = {
                    'symbol': target_sym,
                    'direction': pos_dir,
                    'entry_price': entry_price,
                    'entry_time': ts,
                    'margin_locked': margin_locked,
                    'order_notional': order_notional,
                    'qty': qty,
                    'sl_price': sl_price,
                    'initial_sl': sl_price,
                    'highest_price': entry_price,
                    'lowest_price': entry_price,
                    'stage': 0,
                    'bars_held': 0
                }

    # ------------------------------------------------------------------------
    # 3. DYNAMIC FORWARD DATA FETCHING FOR REMAINING OPEN POSITIONS
    # ------------------------------------------------------------------------
    for sym in list(active_positions.keys()):
        active_position = active_positions[sym]
        while active_position is not None:
            pos_sym = active_position['symbol']
            pos_df = dfs_by_symbol.get(pos_sym)
            last_ts = int(pos_df['timestamp'].max()) if (pos_df is not None and len(pos_df) > 0) else active_position['entry_time']
            next_start_ms = last_ts + (tf_mins * 60 * 1000)
            now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

            if next_start_ms >= now_ms:
                break

            fwd_df = fetch_forward_candles(pos_sym, next_start_ms, timeframe=timeframe, limit=1000, proxy_url=proxy_url)
            if fwd_df is None or len(fwd_df) == 0:
                break

            fwd_df = fwd_df[fwd_df['timestamp'] > last_ts].copy()
            if len(fwd_df) == 0:
                break

            full_df = pd.concat([pos_df, fwd_df], ignore_index=True)
            full_df.drop_duplicates(subset=['timestamp'], inplace=True)
            full_df.sort_values(by='timestamp', inplace=True)
            full_df = compute_indicators(
                full_df,
                direction=direction,
                filter_weak=filter_weak,
                atr_buffer=atr_buffer,
                min_bar_atr=min_bar_atr
            )
            row_maps[pos_sym] = full_df.set_index('timestamp')
            pos_df = full_df

            for _, fwd_raw in fwd_df.iterrows():
                fwd_ts = int(fwd_raw['timestamp'])
                if sym in active_positions:
                    fwd_row = row_maps[pos_sym].loc[fwd_ts]
                    check_and_exit_symbol(sym, fwd_row, fwd_ts)
                else:
                    active_position = None
                    break

        if sym in active_positions:
            pos_df = dfs_by_symbol.get(sym)
            last_row = pos_df.iloc[-1]
            last_c = float(last_row['close'])
            last_ts = int(last_row['timestamp'])
            pos_dir = active_positions[sym]['direction']
            active_positions[sym]['bars_held'] += 1
            exit_price = last_c * (1.0 - normal_slippage) if pos_dir == 'LONG' else last_c * (1.0 + normal_slippage)
            process_exit(active_positions[sym], last_row, last_ts, exit_price, 'Market Close (End of Data)', normal_slippage)
            del active_positions[sym]

    return executed_trades, current_balance, circuit_breaker_tripped


def main():
    parser = argparse.ArgumentParser(description="Strategy 1: EMA 50 Trend Invalidation Runner")
    parser.add_argument('--start_date', '-d', type=str, default='2026-08-01', help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end_date', '-e', type=str, default=None, help='End date (YYYY-MM-DD)')
    parser.add_argument('--duration', type=str, default='14d', help='Duration (e.g. 14d, 7d, 30d)')
    parser.add_argument('--timeframe', '-t', type=str, default='5m', choices=['1m', '5m', '15m'], help='Candle timeframe (Default: 5m)')
    parser.add_argument('--top_n', type=int, default=10, help='Number of daily top gainers to scan (Default: 10)')
    parser.add_argument('--max_trades', type=int, default=3, help='Maximum concurrent trades allowed (Default: 3)')
    parser.add_argument('--symbols', '-s', type=str, default=None, help='Target symbol(s), default: Top Gainers')
    parser.add_argument('--initial_balance', type=float, default=10.0, help='Initial balance in USD (Default: $10.00)')
    parser.add_argument('--margin_pct', type=float, default=0.10, help='Margin fraction (Default: 0.10 = 10%%)')
    parser.add_argument('--leverage', type=float, default=10.0, help='Leverage (Default: 10x)')
    parser.add_argument('--safety_sl', type=float, default=0.05, help='Safety Stop Loss percentage (Default: 0.05 = 5.0%%)')
    parser.add_argument('--stage1_gain', type=float, default=0.025, help='Stage 1 trigger gain to move SL to breakeven (Default: 0.025 = 2.5%%)')
    parser.add_argument('--stage2_gain', type=float, default=0.050, help='Stage 2 trigger gain to switch exit to EMA 13 (Default: 0.050 = 5.0%%)')
    parser.add_argument('--be_offset', type=float, default=0.003, help='Breakeven SL offset above/below entry (Default: 0.003 = 0.3%%)')
    parser.add_argument('--disable_ratchet', action='store_true', default=False, help='Disable 3-Stage Dynamic Ratchet and use vanilla EMA 50 exit')
    parser.add_argument('--min_notional', type=float, default=5.0, help='Minimum exchange order notional in USD (Default: $5.00)')
    parser.add_argument('--max_notional', type=float, default=500.0, help='Maximum order notional cap in USD (Default: $500.00)')
    parser.add_argument('--atr_buffer', type=float, default=0.15, help='ATR clearance buffer above/below EMA 50 (Default: 0.15 = 15%% ATR)')
    parser.add_argument('--min_bar_atr', type=float, default=0.30, help='Minimum candle range as fraction of ATR to avoid dead dojis (Default: 0.30 = 30%% ATR)')
    parser.add_argument('--direction', type=str, default='long_only', choices=['long_only', 'both', 'short_only'], help='Trade direction (Default: long_only)')
    parser.add_argument('--no_filter_weak', action='store_true', default=False, help='Disable weak entry filters')
    parser.add_argument('--pit', action='store_true', default=False, help='Run Point-in-Time (PIT) rolling discovery engine (Zero Lookahead Bias)')
    parser.add_argument('--compare_lookahead_vs_pit', action='store_true', default=False, help='Run and compare Lookahead Bias vs. Point-in-Time (PIT) side-by-side')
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
    min_margin_req = args.min_notional / args.leverage if args.leverage > 0 else args.min_notional
    max_margin_req = args.max_notional / args.leverage if (args.max_notional and args.leverage > 0) else None
    max_guard_str = f" | Max: ${args.max_notional:.2f} (${max_margin_req:.2f} Margin)" if args.max_notional else ""
    atr_filter_str = f" + ATR Buffer {args.atr_buffer:.2f}x + Anti-Doji {args.min_bar_atr:.2f}x" if (args.atr_buffer > 0 or args.min_bar_atr > 0) else ""
    filter_status = f"Enabled (Smart Climax + Macro Slope + Body Rule{atr_filter_str})" if not args.no_filter_weak else "Disabled (Raw Crossovers)"

    # ------------------------------------------------------------------------
    # 1. POINT-IN-TIME (PIT) EXECUTION BRANCH (IF --pit SPECIFIED)
    # ------------------------------------------------------------------------
    if args.pit and not args.compare_lookahead_vs_pit:
        from backtest_pit_strategy1 import compute_strategy_1_indicators as pit_compute_ind
        from backtest_pit_strategy1 import run_pit_backtest, calculate_metrics
        from fetch_pit_universe import ingest_pit_universe
        import pickle

        print("=" * 95)
        print(" ⚡ STRATEGY 1 — POINT-IN-TIME (PIT) ROLLING DISCOVERY ENGINE ⚡ ".center(95))
        print(" [ZERO SELECTION LOOKAHEAD BIAS | 24H ROLLING TURNOVER & RETURN | 15m DYNAMIC POLLING] ".center(95))
        print("=" * 95)

        pkl_path = os.path.join(CACHE_DIR, f"pit_universe_5m_{start_date_str}_{duration_days}d_80syms.pkl")
        if os.path.exists(pkl_path):
            with open(pkl_path, 'rb') as f:
                universe_raw = pickle.load(f)['data']
        else:
            universe_raw = ingest_pit_universe(start_date_str=start_date_str, duration_days=duration_days, top_n=80, proxy_url=proxy_url)

        universe_processed = {sym: pit_compute_ind(df.copy()) for sym, df in universe_raw.items() if len(df) >= 288}

        t0 = time.time()
        trades, ending_balance, cb_tripped = run_pit_backtest(
            universe_dfs=universe_processed,
            start_ms=start_ms,
            end_ms=end_ms,
            top_n=args.top_n,
            min_turnover=3_000_000.0,
            poll_interval_mins=15,
            tf_mins=tf_mins,
            initial_equity=args.initial_balance,
            margin_pct=args.margin_pct,
            leverage=args.leverage,
            safety_sl_pct=args.safety_sl,
            min_notional=args.min_notional,
            max_notional=args.max_notional,
            max_concurrent_trades=args.max_trades,
            stage1_gain=args.stage1_gain,
            stage2_gain=args.stage2_gain,
            be_offset=args.be_offset,
            use_ratchet=(not args.disable_ratchet)
        )
        elapsed = time.time() - t0
        m = calculate_metrics(trades, args.initial_balance, ending_balance)

        print(f"\n📊 PIT PERFORMANCE SUMMARY ({elapsed:.2f}s execution):")
        print(f"   • Starting Balance : ${args.initial_balance:.2f}")
        print(f"   • Ending Balance   : ${ending_balance:.2f}")
        print(f"   • Net Profit       : ${m['net_profit']:+.2f} ({m['roi_pct']:+.2f}%)")
        print(f"   • Win Rate         : {m['win_rate']:.1f}% ({m['wins']} wins / {m['losses']} losses)")
        print(f"   • Profit Factor    : {m['profit_factor']:.2f}")
        print(f"   • Max Drawdown     : {m['max_dd_pct']:.1f}%")
        print(f"   • Total Trades     : {m['total_trades']}")
        return

    # ------------------------------------------------------------------------
    # 2. STANDARD / LOOKAHEAD EXECUTION (AND COMPARISON IF REQUESTED)
    # ------------------------------------------------------------------------
    ratchet_status = f"3-Stage Dynamic Ratchet (+{args.stage1_gain*100:.1f}% -> BE +{args.be_offset*100:.1f}%, +{args.stage2_gain*100:.1f}% -> Close < EMA 13 Parabolic Lock)" if not args.disable_ratchet else "Vanilla EMA 50 Close (Ratchet Disabled)"

    print("=" * 85)
    print("🏆 STRATEGY 1 (ATR CHOP FILTER): EMA 50 TREND INVALIDATION (TOP-10 GAINERS)")
    print("=" * 85)
    print(f"🗓️  Period          : {start_date_str} to {end_date_str} ({duration_days} Days) | Timeframe: {args.timeframe}")
    print(f"💰  Capital         : ${args.initial_balance:.2f} USDT | Compounding {args.margin_pct * 100:.0f}% Margin @ {args.leverage:.0f}x Leverage")
    print(f"🛡️  Guardrails      : Order Limits: Min ${args.min_notional:.2f} (${min_margin_req:.2f} Margin){max_guard_str} | Floor: $2.00")
    print(f"🎯  Target Gainers  : Top {args.top_n} Gainers per Day | Max Concurrent Trades: {args.max_trades}")
    print(f"🎯  Symbol Filters  : stTag!=1 | isPreListing=False | status=Trading | deliveryTime=0 | LinearPerpetual")
    print(f"🎯  Entry Filter    : {args.direction.upper()} | Weak Entry Filter: {filter_status}")
    print(f"🎯  Exit Trigger    : {ratchet_status}")
    print(f"🎯  Safety Stop Loss: {args.safety_sl * 100:.1f}% Disaster SL (Gap Fill & Margin Protected)")
    print(f"📉  Friction Model  : Taker Fee (0.11% RT) + Slippage (0.02% Entry/Exit, 0.05% SL) + Funding Drag")
    print("=" * 85)

    calendar = {}
    if args.symbols:
        syms = [s.strip().upper() for s in args.symbols.split(',') if s.strip()]
        for d in range(duration_days):
            d_str = (dt_start + timedelta(days=d)).strftime('%Y-%m-%d')
            calendar[d_str] = syms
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

    dfs_by_symbol = {}
    for sym in sorted(all_target_symbols):
        raw_df = fetch_ohlcv(sym, start_date_str, days=duration_days, timeframe=args.timeframe, proxy_url=proxy_url)
        if len(raw_df) > 0:
            dfs_by_symbol[sym] = compute_indicators(
                raw_df,
                direction=args.direction,
                filter_weak=(not args.no_filter_weak),
                atr_buffer=args.atr_buffer,
                min_bar_atr=args.min_bar_atr
            )

    t0 = time.time()
    trades, ending_balance, cb_tripped = run_strategy(
        dfs_by_symbol=dfs_by_symbol,
        calendar=calendar,
        start_ms=start_ms,
        end_ms=end_ms,
        tf_mins=tf_mins,
        initial_equity=args.initial_balance,
        margin_pct=args.margin_pct,
        leverage=args.leverage,
        safety_sl_pct=args.safety_sl,
        min_notional=args.min_notional,
        max_notional=args.max_notional,
        max_concurrent_trades=args.max_trades,
        timeframe=args.timeframe,
        proxy_url=proxy_url,
        direction=args.direction,
        filter_weak=(not args.no_filter_weak),
        atr_buffer=args.atr_buffer,
        min_bar_atr=args.min_bar_atr,
        stage1_gain=args.stage1_gain,
        stage2_gain=args.stage2_gain,
        be_offset=args.be_offset,
        use_ratchet=(not args.disable_ratchet)
    )
    elapsed = time.time() - t0

    total_trades = len(trades)
    wins = [t for t in trades if t['net_pnl'] > 0]
    losses = [t for t in trades if t['net_pnl'] <= 0]
    win_rate = (len(wins) / total_trades * 100.0) if total_trades > 0 else 0.0
    gross_profit = sum(t['net_pnl'] for t in wins)
    gross_loss = abs(sum(t['net_pnl'] for t in losses))
    net_profit = ending_balance - args.initial_balance
    roi_pct = (net_profit / args.initial_balance) * 100.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

    total_fees = sum(t['exchange_fees'] for t in trades)
    total_slip = sum(t['slippage_cost'] for t in trades)
    total_funding = sum(t['funding_drag'] for t in trades)
    total_fric = sum(t['total_friction'] for t in trades)

    equity_curve = [args.initial_balance] + [t['ending_balance'] for t in trades]
    peak = equity_curve[0]
    max_dd_pct = 0.0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak * 100.0 if peak > 0 else 0
        if dd > max_dd_pct:
            max_dd_pct = dd

    print(f"\n📊 PERFORMANCE SUMMARY ({elapsed:.2f}s execution):")
    print(f"   • Starting Balance : ${args.initial_balance:.2f}")
    print(f"   • Ending Balance   : ${ending_balance:.2f}")
    print(f"   • Net Profit       : ${net_profit:+.2f} ({roi_pct:+.2f}%)")
    print(f"   • Win Rate         : {win_rate:.1f}% ({len(wins)} wins / {len(losses)} losses)")
    print(f"   • Profit Factor    : {profit_factor:.2f}")
    print(f"   • Max Drawdown     : {max_dd_pct:.1f}%")
    print(f"   • Total Trades     : {total_trades}")
    print(f"\n💸 FRICTION & DRAG BREAKDOWN (Total Deductions: ${total_fric:.2f}):")
    print(f"   • Exchange Fees    : ${total_fees:.2f} (0.11% Taker round-trip on all orders)")
    print(f"   • Slippage Cost    : ${total_slip:.2f} (0.02% market / 0.05% stop slippage)")
    print(f"   • 8-Hour Funding   : ${total_funding:.2f} (Overnight/8h perpetual holding cost)")
    print("=" * 85)

    if trades:
        tdf = pd.DataFrame(trades)
        print("\n🔍 RECENT TRADES SAMPLE:")
        cols = ['id', 'symbol', 'direction', 'entry_time', 'exit_time', 'net_pnl', 'total_friction', 'ending_balance', 'exit_reason']
        print(tdf[cols].tail(6).to_string(index=False))

        print("\n📊 EXIT REASONS SUMMARY:")
        print(tdf['exit_reason'].value_counts().to_string())

        if args.export_csv:
            os.makedirs('backtest_results', exist_ok=True)
            csv_path = f"backtest_results/strategy1_ema50_atr_chop_filter_{args.timeframe}_{start_date_str}.csv"
            tdf.to_csv(csv_path, index=False)
            print(f"\n💾 Detailed trade logs exported to: {csv_path}")

    # ------------------------------------------------------------------------
    # 3. SIDE-BY-SIDE AUDIT COMPARISON (LOOKAHEAD VS POINT-IN-TIME)
    # ------------------------------------------------------------------------
    if args.compare_lookahead_vs_pit:
        from backtest_pit_strategy1 import compute_strategy_1_indicators as pit_compute_ind
        from backtest_pit_strategy1 import run_pit_backtest, calculate_metrics
        from fetch_pit_universe import ingest_pit_universe
        import pickle

        print("\n" + "=" * 105)
        print(" 🔍 RUNNING POINT-IN-TIME (PIT) BENCHMARK FOR SIDE-BY-SIDE AUDIT... ".center(105))
        print("=" * 105)

        pkl_path = os.path.join(CACHE_DIR, f"pit_universe_5m_{start_date_str}_{duration_days}d_80syms.pkl")
        if os.path.exists(pkl_path):
            with open(pkl_path, 'rb') as f:
                universe_raw = pickle.load(f)['data']
        else:
            universe_raw = ingest_pit_universe(start_date_str=start_date_str, duration_days=duration_days, top_n=80, proxy_url=proxy_url)

        universe_processed = {sym: pit_compute_ind(df.copy()) for sym, df in universe_raw.items() if len(df) >= 288}

        pit_trades, pit_ending, pit_cb = run_pit_backtest(
            universe_dfs=universe_processed,
            start_ms=start_ms,
            end_ms=end_ms,
            top_n=args.top_n,
            min_turnover=3_000_000.0,
            poll_interval_mins=15,
            tf_mins=tf_mins,
            initial_equity=args.initial_balance,
            margin_pct=args.margin_pct,
            leverage=args.leverage,
            safety_sl_pct=args.safety_sl,
            min_notional=args.min_notional,
            max_notional=args.max_notional,
            max_concurrent_trades=args.max_trades,
            stage1_gain=args.stage1_gain,
            stage2_gain=args.stage2_gain,
            be_offset=args.be_offset,
            use_ratchet=(not args.disable_ratchet)
        )
        pit_m = calculate_metrics(pit_trades, args.initial_balance, pit_ending)

        comparison_data = [
            {
                'Selection Engine': '❌ Lookahead Bias (Daily Calendar 23:59)',
                'Net PnL ($)': f"${net_profit:+.2f}",
                'ROI (%)': f"{roi_pct:+.2f}%",
                'Win Rate': f"{win_rate:.1f}%",
                'PF': f"{profit_factor:.2f}",
                'Max DD': f"{max_dd_pct:.1f}%",
                'Trades': total_trades,
                'Friction': f"${total_fric:.2f}",
                'End Balance': f"${ending_balance:.2f}"
            },
            {
                'Selection Engine': '✅ Point-in-Time (PIT Rolling 24h Ticker)',
                'Net PnL ($)': f"${pit_m['net_profit']:+.2f}",
                'ROI (%)': f"{pit_m['roi_pct']:+.2f}%",
                'Win Rate': f"{pit_m['win_rate']:.1f}%",
                'PF': f"{pit_m['profit_factor']:.2f}",
                'Max DD': f"{pit_m['max_dd_pct']:.1f}%",
                'Trades': pit_m['total_trades'],
                'Friction': f"${pit_m['total_friction']:.2f}",
                'End Balance': f"${pit_ending:.2f}"
            }
        ]

        df_comp = pd.DataFrame(comparison_data)
        print("\n" + "=" * 105)
        print(" ⚖️  SELECTION AUDIT: LOOKAHEAD BIAS vs. POINT-IN-TIME (PIT) REALITY ⚖️ ".center(105))
        print("=" * 105)
        print(df_comp.to_string(index=False))
        print("=" * 105)
        print("💡 CRITICAL INSIGHT:")
        print("   Under Point-in-Time (PIT) reality, coins are discovered dynamically AFTER their initial impulse.")
        print("   This mirrors live Bybit ticker rankings and eliminates unrealistic morning breakout fills.\n")


if __name__ == '__main__':
    main()
