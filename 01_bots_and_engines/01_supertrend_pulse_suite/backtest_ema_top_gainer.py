#!/usr/bin/env python3
"""
Bidirectional EMA 4/13/50 Top-Gainer Strategy Backtester & TP/SL Optimizer
==========================================================================
Strategy Specifications:
- Asset Selection: Dynamically scans and trades the Top Gainer of the day (Bybit linear perpetuals).
- Trend Filter: EMA 50 (Price > EMA 50 = Bullish / Price < EMA 50 = Bearish).
- Entry Trigger: EMA 4 and EMA 13 crossover (Bidirectional: Long on cross above, Short on cross below).
- Timeframes: Multi-timeframe evaluation across 1m, 5m, and 15m intervals.
- Financial Engine: Compounding 10% margin per trade @ 10x leverage from an initial $10.00 balance.
- Exit Strategies Tested:
    * Risk-Reward Ratios (1:1, 1:1.5, 1:2, 1:2.5, 1:3, 1:4, 1:5)
    * ATR-based Fixed TP/SL (1.0x/1.5x, 1.0x/2.0x, 1.5x/3.0x, 1.5x/4.5x, 2.0x/4.0x, 2.0x/6.0x)
    * EMA 4 / EMA 13 Cross Exit (Opposite crossover signal exit)
    * Trailing EMA 13 (Exit when close breaches EMA 13)
    * Trailing EMA 4 (Fast trailing exit on EMA 4 breach)
    * Dynamic Trailing ATR (Ratchet SL: 1.5x, 2.0x, 2.5x, 3.0x ATR)
    * Hybrid Breakeven + Trailing Exit (Move to BE at 1R then trail EMA 13)
    * EMA 50 Trend Invalidation Exit (Exit on EMA 50 breakdown/breakout)
- Optimization: Evaluates and ranks all exit types to find the optimal TP and SL configuration.
"""

import argparse
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from market_data_engine import build_daily_calendar, fetch_ohlcv_real

# Fallback .env loader
def load_env_file(env_path='.env'):
    if os.path.exists(env_path):
        try:
            with open(env_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        k, v = line.split('=', 1)
                        k = k.strip()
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
    import ccxt
    HAS_CCXT = True
except ImportError:
    HAS_CCXT = False

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

CACHE_DIR = os.path.join(os.getcwd(), "data_cache")


# ============================================================================
#  1. INDICATORS & SIGNAL GENERATION
# ============================================================================
def compute_indicators(df, ema_fast=4, ema_mid=13, ema_slow=50, atr_period=14, direction='long_only', filter_weak=True):
    """
    Computes EMA 4, EMA 13, EMA 50, ATR 14, and RSI 14 on OHLCV dataframe.
    Generates clean crossover signals with optional weak-entry filtering.
    """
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

    # Exponential Moving Averages via pandas ewm
    ema4 = pd.Series(close).ewm(span=ema_fast, adjust=False).mean().values
    ema13 = pd.Series(close).ewm(span=ema_mid, adjust=False).mean().values
    ema50 = pd.Series(close).ewm(span=ema_slow, adjust=False).mean().values

    # True Range & ATR (14)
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

    # Swing High and Swing Low over past 5 bars (for structural SL)
    swing_low = pd.Series(low).rolling(window=5, min_periods=1).min().values
    swing_high = pd.Series(high).rolling(window=5, min_periods=1).max().values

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
            #    Allow entry if RSI <= 75.0 OR if volume confirms institutional continuation (volume > 2.0 * SMA(volume, 20))
            smart_climax = (rsi[i] <= 75.0) or (volume[i] > 2.0 * vol_sma20[i])
            bullish_trend = bullish_trend and not_dumping and smart_climax and upper_40

            # For shorts (if enabled): Only take genuine macro breakdowns
            lower_40 = ((high[i] - close[i]) >= (0.40 * bar_rng)) if bar_rng > 0 else True
            slope_down = ema50[i] < ema50[i - 3]
            not_oversold = rsi[i] >= 25.0
            bearish_trend = bearish_trend and slope_down and not_oversold and lower_40

        if allow_longs and bullish_cross and bullish_trend:
            long_signal[i] = True
        elif allow_shorts and bearish_cross and bearish_trend:
            short_signal[i] = True

    df['ema_fast'] = ema4
    df['ema_mid'] = ema13
    df['ema_slow'] = ema50
    df['atr'] = atr
    df['rsi'] = rsi
    df['swing_low'] = swing_low
    df['swing_high'] = swing_high
    df['long_signal'] = long_signal
    df['short_signal'] = short_signal

    return df


# ============================================================================
#  2. DATA FETCHING, TOP-GAINER SCANNING & CACHING
# ============================================================================
def scan_top_gainers(min_turnover=3_000_000, top_n=10, proxy_url=None, ignore_tags=None):
    """
    Fetches 24h ticker data directly from Bybit's Linear Perpetuals API.
    Filters out delisting/ST tokens and illiquid pairs.
    """
    url = "https://api.bybit.com/v5/market/tickers?category=linear"
    if ignore_tags is None:
        ignore_set = {'ST', 'DELIST', 'DELISTING', 'PREMARKET', 'SETTLING'}
    elif isinstance(ignore_tags, str):
        ignore_set = {tag.strip().upper() for tag in ignore_tags.split(',') if tag.strip()}
    else:
        ignore_set = {str(tag).strip().upper() for tag in ignore_tags}

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        "Accept": "application/json",
        "Accept-Encoding": "gzip, deflate"
    }
    proxies = {'http': proxy_url, 'https': proxy_url} if proxy_url else None

    if not HAS_REQUESTS:
        return []

    try:
        resp = requests.get(url, headers=headers, proxies=proxies, timeout=10)
        if resp.status_code != 200:
            return []
        data = resp.json()
        if data.get('retCode') != 0:
            return []

        tickers = data.get('result', {}).get('list', [])
        candidates = []
        for t in tickers:
            symbol = t.get('symbol', '')
            if not symbol.endswith('USDT'):
                continue
            base_coin = symbol[:-4].upper()
            if any(tag in base_coin for tag in ['ST_', '_ST', 'DELIST']):
                continue
            raw_tag = str(t.get('deliveryFeeRate', '')) + str(t.get('tag', ''))
            if any(tag in raw_tag.upper() for tag in ignore_set):
                continue
            try:
                turnover = float(t.get('turnover24h', 0.0))
                change_pct = float(t.get('price24hPcnt', 0.0)) * 100.0
                last_price = float(t.get('lastPrice', 0.0))
            except (ValueError, TypeError):
                continue

            if turnover < min_turnover:
                continue

            candidates.append({
                'symbol': f"{base_coin}/USDT:USDT",
                'raw_symbol': symbol,
                'change_pct': change_pct,
                'turnover': turnover,
                'last_price': last_price
            })

        candidates.sort(key=lambda x: x['change_pct'], reverse=True)
        return candidates[:top_n]
    except Exception as e:
        print(f"⚠️ Top-Gainer scanner error: {e}")
        return []


def scan_daily_top_gainers_calendar(start_date_str, days=14, min_turnover=3_000_000, proxy_url=None):
    return build_daily_calendar(start_date_str, days=days, proxy_url=proxy_url)


def fetch_ohlcv(symbol, start_date_str, days=14, timeframe='15m', proxy_url=None):
    return fetch_ohlcv_real(symbol, start_date_str, days=days, timeframe=timeframe, proxy_url=proxy_url)



# ============================================================================
#  3. BACKTEST SIMULATION ENGINE (COMPOUNDING 10% MARGIN @ 10X LEVERAGE)
# ============================================================================
def run_simulation(dfs_by_symbol, calendar, exit_strategy_config,
                   start_ms, end_ms,
                   initial_equity=10.0, margin_pct=0.10, leverage=10.0,
                   friction_rate=0.0013, circuit_breaker_floor=2.0,
                   min_notional=5.0, max_notional=500.0):
    """
    Executes bar-by-bar backtest simulation with position lock, trade-by-trade compounding,
    and modular exit strategy logic.
    Only enters new trades within the [start_ms, end_ms] test window (excluding warmup).
    """
    all_timestamps = set()
    for df in dfs_by_symbol.values():
        all_timestamps.update(df['timestamp'].tolist())
    sorted_timestamps = sorted(all_timestamps)

    min_margin = min_notional / leverage if leverage > 0 else min_notional
    max_margin = (max_notional / leverage) if (max_notional is not None and leverage > 0) else None

    if not sorted_timestamps:
        return [], initial_equity, False

    row_maps = {sym: df.set_index('timestamp') for sym, df in dfs_by_symbol.items()}
    first_sym = list(calendar.values())[0] if calendar else list(dfs_by_symbol.keys())[0]

    current_balance = initial_equity
    active_position = None
    executed_trades = []
    circuit_breaker_tripped = False

    exit_type = exit_strategy_config.get('type', 'rr')
    rr_ratio = exit_strategy_config.get('rr', 2.0)
    atr_sl_mult = exit_strategy_config.get('atr_sl_mult', 1.5)
    atr_tp_mult = exit_strategy_config.get('atr_tp_mult', 3.0)
    safety_sl_pct = exit_strategy_config.get('safety_sl_pct', 0.03)
    trailing_mult = exit_strategy_config.get('trailing_mult', 2.0)

    for ts in sorted_timestamps:
        d_str = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime('%Y-%m-%d')
        active_symbol = calendar.get(d_str, first_sym)

        # Early termination: past backtest window AND no active trade
        if ts > end_ms and active_position is None:
            break

        # --------------------------------------------------------------------
        # A. MONITOR & EXIT ACTIVE POSITION
        # --------------------------------------------------------------------
        if active_position is not None:
            pos_sym = active_position['symbol']
            pos_df = row_maps.get(pos_sym)

            if pos_df is not None and ts in pos_df.index:
                row = pos_df.loc[ts]
                c_price = row['close']
                h_price = row['high']
                l_price = row['low']
                atr_val = row['atr'] if 'atr' in row and not np.isnan(row['atr']) else (c_price * 0.01)

                active_position['bars_held'] += 1
                pos_dir = active_position['direction']
                entry_price = active_position['entry_price']
                curr_sl = active_position['sl_price']
                curr_tp = active_position['tp_price']
                qty = active_position['qty']
                order_notional = active_position['order_notional']
                bars_held = active_position['bars_held']

                if pos_dir == 'LONG':
                    active_position['highest_price'] = max(active_position.get('highest_price', entry_price), h_price)
                else:
                    active_position['lowest_price'] = min(active_position.get('lowest_price', entry_price), l_price)

                exit_price = None
                exit_reason = None

                liq_price = entry_price * 0.90 if pos_dir == 'LONG' else entry_price * 1.10
                o_price = row['open']
                exit_slip_rate = 0.0002  # 0.02% base slippage

                # 1. Check Stop Loss / Liquidation with proper order of precedence
                if pos_dir == 'LONG' and curr_sl is not None and l_price <= curr_sl:
                    exit_slip_rate = 0.0005  # 0.05% stop slippage
                    if o_price < curr_sl:
                        if o_price <= liq_price:
                            exit_price = liq_price
                            exit_reason = 'Liquidation (Gap Down Below 10x Margin)'
                        else:
                            exit_price = o_price * (1.0 - exit_slip_rate)
                            exit_reason = 'Stop Loss (Gap Fill)'
                    else:
                        exit_price = curr_sl * (1.0 - exit_slip_rate)
                        exit_reason = 'Stop Loss'
                elif pos_dir == 'SHORT' and curr_sl is not None and h_price >= curr_sl:
                    exit_slip_rate = 0.0005  # 0.05% stop slippage
                    if o_price > curr_sl:
                        if o_price >= liq_price:
                            exit_price = liq_price
                            exit_reason = 'Liquidation (Gap Up Above 10x Margin)'
                        else:
                            exit_price = o_price * (1.0 + exit_slip_rate)
                            exit_reason = 'Stop Loss (Gap Fill)'
                    else:
                        exit_price = curr_sl * (1.0 + exit_slip_rate)
                        exit_reason = 'Stop Loss'

                # 2. Strategy Specific Exits
                if exit_price is None:
                    if exit_type in ('rr', 'atr_fixed'):
                        if pos_dir == 'LONG' and curr_tp is not None and h_price >= curr_tp:
                            exit_price = curr_tp * (1.0 - normal_slippage if 'normal_slippage' in locals() else 0.9998)
                            exit_reason = 'Take Profit'
                        elif pos_dir == 'SHORT' and curr_tp is not None and l_price <= curr_tp:
                            exit_price = curr_tp * (1.0 + normal_slippage if 'normal_slippage' in locals() else 1.0002)
                            exit_reason = 'Take Profit'

                    elif exit_type == 'ema_cross':
                        if pos_dir == 'LONG' and row['ema_fast'] < row['ema_mid']:
                            exit_price = c_price
                            exit_reason = 'EMA Cross Exit (4 < 13)'
                        elif pos_dir == 'SHORT' and row['ema_fast'] > row['ema_mid']:
                            exit_price = c_price
                            exit_reason = 'EMA Cross Exit (4 > 13)'

                    elif exit_type == 'trailing_ema13':
                        if pos_dir == 'LONG' and c_price < row['ema_mid']:
                            exit_price = c_price
                            exit_reason = 'Trailing EMA 13 Breach'
                        elif pos_dir == 'SHORT' and c_price > row['ema_mid']:
                            exit_price = c_price
                            exit_reason = 'Trailing EMA 13 Breach'

                    elif exit_type == 'trailing_ema4':
                        if pos_dir == 'LONG' and c_price < row['ema_fast']:
                            exit_price = c_price
                            exit_reason = 'Trailing EMA 4 Breach'
                        elif pos_dir == 'SHORT' and c_price > row['ema_fast']:
                            exit_price = c_price
                            exit_reason = 'Trailing EMA 4 Breach'

                    elif exit_type == 'trailing_atr':
                        if pos_dir == 'LONG':
                            ratchet_sl = max(curr_sl, active_position['highest_price'] - trailing_mult * atr_val)
                            active_position['sl_price'] = ratchet_sl
                            curr_sl = ratchet_sl
                            if l_price <= curr_sl:
                                exit_price = curr_sl
                                exit_reason = f'Trailing ATR ({trailing_mult}x) SL'
                        else:  # SHORT
                            ratchet_sl = min(curr_sl, active_position['lowest_price'] + trailing_mult * atr_val)
                            active_position['sl_price'] = ratchet_sl
                            curr_sl = ratchet_sl
                            if h_price >= curr_sl:
                                exit_price = curr_sl
                                exit_reason = f'Trailing ATR ({trailing_mult}x) SL'

                    elif exit_type == 'be_trail':
                        initial_risk = abs(entry_price - active_position['initial_sl'])
                        if pos_dir == 'LONG':
                            if h_price >= entry_price + initial_risk:
                                active_position['sl_price'] = max(active_position['sl_price'], entry_price)
                                curr_sl = active_position['sl_price']

                            if l_price <= curr_sl:
                                exit_price = curr_sl
                                exit_reason = 'Breakeven / SL Hit'
                            elif c_price < row['ema_mid'] and active_position['sl_price'] >= entry_price:
                                exit_price = c_price
                                exit_reason = 'BE + Trailing EMA 13'
                        else:  # SHORT
                            if l_price <= entry_price - initial_risk:
                                active_position['sl_price'] = min(active_position['sl_price'], entry_price)
                                curr_sl = active_position['sl_price']

                            if h_price >= curr_sl:
                                exit_price = curr_sl
                                exit_reason = 'Breakeven / SL Hit'
                            elif c_price > row['ema_mid'] and active_position['sl_price'] <= entry_price:
                                exit_price = c_price
                                exit_reason = 'BE + Trailing EMA 13'

                    elif exit_type == 'ema50_trend':
                        # Exit on EMA 50 trend breakdown
                        if pos_dir == 'LONG':
                            if l_price <= curr_sl:
                                exit_price = curr_sl
                                exit_reason = 'Safety Stop Loss'
                            elif c_price < row['ema_slow']:
                                exit_price = c_price
                                exit_reason = 'EMA 50 Trend Invalidation'
                        else:
                            if h_price >= curr_sl:
                                exit_price = curr_sl
                                exit_reason = 'Safety Stop Loss'
                            elif c_price > row['ema_slow']:
                                exit_price = c_price
                                exit_reason = 'EMA 50 Trend Invalidation'

                # Process Exit & Update Compounding Balance
                if exit_price is not None:
                    friction = order_notional * friction_rate
                    gross_pnl = (exit_price - entry_price) * qty if pos_dir == 'LONG' else (entry_price - exit_price) * qty
                    net_pnl = gross_pnl - friction
                    return_pct = (net_pnl / order_notional) * 100.0 if order_notional > 0 else 0.0

                    current_balance += net_pnl
                    cum_roi_pct = ((current_balance - initial_equity) / initial_equity) * 100.0

                    executed_trades.append({
                        'id': len(executed_trades) + 1,
                        'symbol': pos_sym,
                        'direction': pos_dir,
                        'entry_time': active_position['entry_time'],
                        'exit_time': ts,
                        'entry_price': entry_price,
                        'exit_price': exit_price,
                        'sl_price': curr_sl,
                        'tp_price': curr_tp,
                        'margin_locked': active_position['margin_locked'],
                        'order_notional': order_notional,
                        'qty': qty,
                        'gross_pnl': gross_pnl,
                        'friction': friction,
                        'net_pnl': net_pnl,
                        'return_pct': return_pct,
                        'ending_balance': current_balance,
                        'cumulative_roi_pct': cum_roi_pct,
                        'exit_reason': exit_reason,
                        'bars_held': bars_held
                    })

                    active_position = None

                    min_margin = min_notional / leverage if leverage > 0 else min_notional
                    effective_floor = max(circuit_breaker_floor, min_margin)
                    if current_balance < effective_floor:
                        circuit_breaker_tripped = True
                        break

        # --------------------------------------------------------------------
        # B. ENTRY EVALUATION (ONLY WITHIN TEST WINDOW)
        # --------------------------------------------------------------------
        if active_position is None and (start_ms <= ts <= end_ms):
            min_margin = min_notional / leverage if leverage > 0 else min_notional
            effective_floor = max(circuit_breaker_floor, min_margin)
            if current_balance < effective_floor:
                circuit_breaker_tripped = True
                break

            sym_df = row_maps.get(active_symbol)
            if sym_df is not None and ts in sym_df.index:
                row = sym_df.loc[ts]
                c_price = row['close']
                atr_val = row['atr'] if 'atr' in row and not np.isnan(row['atr']) else (c_price * 0.01)

                long_sig = row['long_signal']
                short_sig = row['short_signal']

                if long_sig or short_sig:
                    pos_dir = 'LONG' if long_sig else 'SHORT'
                    entry_price = c_price

                    # Compounding 10% Margin @ 10x Leverage with Exchange Guardrails ($5.00 min, $500.00 max notional)
                    ideal_margin = current_balance * margin_pct
                    margin_locked = max(min_margin, ideal_margin)
                    if max_margin is not None:
                        margin_locked = min(margin_locked, max_margin)
                    margin_locked = min(margin_locked, current_balance * 0.90)
                    order_notional = margin_locked * leverage
                    if max_notional is not None:
                        order_notional = min(order_notional, max_notional)
                    qty = order_notional / entry_price if entry_price > 0 else 0.0

                    # Calculate SL and TP based on Exit Strategy
                    if exit_type == 'rr':
                        # Risk base: ATR (1.5x) or Swing structure
                        risk_dist = max(atr_val * 1.5, entry_price * 0.01)
                        risk_dist = min(risk_dist, entry_price * safety_sl_pct)
                        if pos_dir == 'LONG':
                            sl_price = entry_price - risk_dist
                            tp_price = entry_price + (risk_dist * rr_ratio)
                        else:
                            sl_price = entry_price + risk_dist
                            tp_price = entry_price - (risk_dist * rr_ratio)

                    elif exit_type == 'atr_fixed':
                        sl_dist = atr_val * atr_sl_mult
                        tp_dist = atr_val * atr_tp_mult
                        if pos_dir == 'LONG':
                            sl_price = max(entry_price - sl_dist, entry_price * (1.0 - safety_sl_pct))
                            tp_price = entry_price + tp_dist
                        else:
                            sl_price = min(entry_price + sl_dist, entry_price * (1.0 + safety_sl_pct))
                            tp_price = entry_price - tp_dist

                    elif exit_type in ('ema_cross', 'trailing_ema13', 'trailing_ema4', 'trailing_atr', 'be_trail', 'ema50_trend'):
                        sl_dist = max(atr_val * trailing_mult, entry_price * 0.015)
                        sl_dist = min(sl_dist, entry_price * safety_sl_pct)
                        sl_price = entry_price - sl_dist if pos_dir == 'LONG' else entry_price + sl_dist
                        tp_price = None

                    active_position = {
                        'symbol': active_symbol,
                        'direction': pos_dir,
                        'entry_price': entry_price,
                        'entry_time': ts,
                        'margin_locked': margin_locked,
                        'order_notional': order_notional,
                        'qty': qty,
                        'sl_price': sl_price,
                        'initial_sl': sl_price,
                        'tp_price': tp_price,
                        'highest_price': entry_price,
                        'lowest_price': entry_price,
                        'bars_held': 0
                    }

    # If position is still open at the end of data: close at latest available market price
    if active_position is not None:
        pos_sym = active_position['symbol']
        pos_df = row_maps.get(pos_sym)
        last_row = pos_df.iloc[-1]
        last_c = float(last_row['close'])
        last_ts = int(pos_df.index[-1])
        pos_dir = active_position['direction']
        entry_price = active_position['entry_price']
        order_notional = active_position['order_notional']
        qty = active_position['qty']
        bars_held = active_position['bars_held'] + 1

        exit_price = last_c * (1.0 - 0.0002) if pos_dir == 'LONG' else last_c * (1.0 + 0.0002)
        friction = order_notional * friction_rate
        gross_pnl = (exit_price - entry_price) * qty if pos_dir == 'LONG' else (entry_price - exit_price) * qty
        net_pnl = gross_pnl - friction
        return_pct = (net_pnl / order_notional) * 100.0 if order_notional > 0 else 0.0

        current_balance += net_pnl
        cum_roi_pct = ((current_balance - initial_equity) / initial_equity) * 100.0

        executed_trades.append({
            'id': len(executed_trades) + 1,
            'symbol': pos_sym,
            'direction': pos_dir,
            'entry_time': active_position['entry_time'],
            'exit_time': last_ts,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'sl_price': active_position.get('sl_price'),
            'tp_price': active_position.get('tp_price'),
            'margin_locked': active_position['margin_locked'],
            'order_notional': order_notional,
            'qty': qty,
            'gross_pnl': gross_pnl,
            'friction': friction,
            'net_pnl': net_pnl,
            'return_pct': return_pct,
            'ending_balance': current_balance,
            'cumulative_roi_pct': cum_roi_pct,
            'exit_reason': 'Market Close (End of Data)',
            'bars_held': bars_held
        })
        active_position = None

    return executed_trades, current_balance, circuit_breaker_tripped


# ============================================================================
#  4. PERFORMANCE METRICS ENGINE
# ============================================================================
def calculate_metrics(trades, ending_balance, circuit_breaker_tripped, initial_equity=10.0):
    total_trades = len(trades)
    if total_trades == 0:
        return {
            'total_trades': 0, 'wins': 0, 'losses': 0, 'win_rate': 0.0,
            'gross_profit': 0.0, 'gross_loss': 0.0, 'net_profit': 0.0,
            'profit_factor': 0.0, 'max_drawdown_usd': 0.0, 'max_drawdown_pct': 0.0,
            'avg_trade_pnl': 0.0, 'avg_trade_return_pct': 0.0, 'avg_bars_held': 0.0,
            'roi_pct': 0.0, 'ending_equity': initial_equity,
            'circuit_breaker_tripped': circuit_breaker_tripped,
            'expectancy': 0.0
        }

    wins = [t for t in trades if t['net_pnl'] > 0]
    losses = [t for t in trades if t['net_pnl'] <= 0]
    win_count = len(wins)
    loss_count = len(losses)
    win_rate = (win_count / total_trades) * 100.0

    gross_profit = sum(t['net_pnl'] for t in wins)
    gross_loss = abs(sum(t['net_pnl'] for t in losses))
    net_profit = ending_balance - initial_equity
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

    # Max Drawdown
    equity_curve = [initial_equity]
    curr = initial_equity
    for t in trades:
        curr += t['net_pnl']
        equity_curve.append(curr)

    peak = equity_curve[0]
    max_dd_usd = 0.0
    max_dd_pct = 0.0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd_usd = peak - eq
        dd_pct = (dd_usd / peak) * 100.0 if peak > 0 else 0.0
        if dd_usd > max_dd_usd:
            max_dd_usd = dd_usd
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

    avg_pnl = net_profit / total_trades
    avg_return_pct = np.mean([t['return_pct'] for t in trades])
    avg_bars_held = np.mean([t['bars_held'] for t in trades])
    roi_pct = ((ending_balance - initial_equity) / initial_equity) * 100.0

    win_avg = gross_profit / win_count if win_count > 0 else 0.0
    loss_avg = gross_loss / loss_count if loss_count > 0 else 0.0
    expectancy = (win_rate / 100.0 * win_avg) - ((1.0 - win_rate / 100.0) * loss_avg)

    return {
        'total_trades': total_trades,
        'wins': win_count,
        'losses': loss_count,
        'win_rate': win_rate,
        'gross_profit': gross_profit,
        'gross_loss': gross_loss,
        'net_profit': net_profit,
        'profit_factor': profit_factor,
        'max_drawdown_usd': max_dd_usd,
        'max_drawdown_pct': max_dd_pct,
        'avg_trade_pnl': avg_pnl,
        'avg_trade_return_pct': avg_return_pct,
        'avg_bars_held': avg_bars_held,
        'roi_pct': roi_pct,
        'ending_equity': ending_balance,
        'circuit_breaker_tripped': circuit_breaker_tripped,
        'expectancy': expectancy
    }


# ============================================================================
#  5. EXIT STRATEGY PRESETS FOR OPTIMIZATION
# ============================================================================
def get_exit_strategy_presets():
    return [
        # Fixed Risk-to-Reward (RR)
        {'name': 'RR (1:1.0)', 'type': 'rr', 'rr': 1.0, 'category': 'Risk:Reward'},
        {'name': 'RR (1:1.5)', 'type': 'rr', 'rr': 1.5, 'category': 'Risk:Reward'},
        {'name': 'RR (1:2.0)', 'type': 'rr', 'rr': 2.0, 'category': 'Risk:Reward'},
        {'name': 'RR (1:2.5)', 'type': 'rr', 'rr': 2.5, 'category': 'Risk:Reward'},
        {'name': 'RR (1:3.0)', 'type': 'rr', 'rr': 3.0, 'category': 'Risk:Reward'},
        {'name': 'RR (1:4.0)', 'type': 'rr', 'rr': 4.0, 'category': 'Risk:Reward'},
        {'name': 'RR (1:5.0)', 'type': 'rr', 'rr': 5.0, 'category': 'Risk:Reward'},

        # ATR-based Fixed TP/SL
        {'name': 'ATR (1.0x SL / 1.5x TP)', 'type': 'atr_fixed', 'atr_sl_mult': 1.0, 'atr_tp_mult': 1.5, 'category': 'ATR Fixed'},
        {'name': 'ATR (1.0x SL / 2.0x TP)', 'type': 'atr_fixed', 'atr_sl_mult': 1.0, 'atr_tp_mult': 2.0, 'category': 'ATR Fixed'},
        {'name': 'ATR (1.5x SL / 3.0x TP)', 'type': 'atr_fixed', 'atr_sl_mult': 1.5, 'atr_tp_mult': 3.0, 'category': 'ATR Fixed'},
        {'name': 'ATR (1.5x SL / 4.5x TP)', 'type': 'atr_fixed', 'atr_sl_mult': 1.5, 'atr_tp_mult': 4.5, 'category': 'ATR Fixed'},
        {'name': 'ATR (2.0x SL / 4.0x TP)', 'type': 'atr_fixed', 'atr_sl_mult': 2.0, 'atr_tp_mult': 4.0, 'category': 'ATR Fixed'},
        {'name': 'ATR (2.0x SL / 6.0x TP)', 'type': 'atr_fixed', 'atr_sl_mult': 2.0, 'atr_tp_mult': 6.0, 'category': 'ATR Fixed'},

        # EMA Signal & Trailing Exits
        {'name': 'EMA 4/13 Cross Exit', 'type': 'ema_cross', 'safety_sl_pct': 0.03, 'category': 'EMA Cross'},
        {'name': 'Trailing EMA 13', 'type': 'trailing_ema13', 'safety_sl_pct': 0.03, 'category': 'Trailing EMA'},
        {'name': 'Trailing EMA 4', 'type': 'trailing_ema4', 'safety_sl_pct': 0.03, 'category': 'Trailing EMA'},
        {'name': 'EMA 50 Trend Invalidation', 'type': 'ema50_trend', 'safety_sl_pct': 0.03, 'category': 'EMA Trend'},

        # Dynamic Trailing ATR (Ratchet)
        {'name': 'Trailing ATR (1.5x)', 'type': 'trailing_atr', 'trailing_mult': 1.5, 'category': 'Trailing ATR'},
        {'name': 'Trailing ATR (2.0x)', 'type': 'trailing_atr', 'trailing_mult': 2.0, 'category': 'Trailing ATR'},
        {'name': 'Trailing ATR (2.5x)', 'type': 'trailing_atr', 'trailing_mult': 2.5, 'category': 'Trailing ATR'},
        {'name': 'Trailing ATR (3.0x)', 'type': 'trailing_atr', 'trailing_mult': 3.0, 'category': 'Trailing ATR'},

        # Hybrid BE + Trailing
        {'name': '1R Breakeven + Trail EMA13', 'type': 'be_trail', 'safety_sl_pct': 0.03, 'category': 'Hybrid BE'}
    ]


# ============================================================================
#  6. OPTIMIZATION & MULTI-TIMEFRAME ORCHESTRATOR
# ============================================================================
def run_optimization(dfs_by_timeframe_and_symbol, calendar, start_ms, end_ms,
                     initial_equity=10.0, margin_pct=0.10, leverage=10.0,
                     friction_rate=0.0013, circuit_breaker_floor=2.0,
                     min_notional=5.0, max_notional=500.0):
    presets = get_exit_strategy_presets()
    results = {}

    for tf, dfs_by_sym in dfs_by_timeframe_and_symbol.items():
        results[tf] = []
        for preset in presets:
            trades, end_bal, cb_tripped = run_simulation(
                dfs_by_symbol=dfs_by_sym,
                calendar=calendar,
                exit_strategy_config=preset,
                start_ms=start_ms,
                end_ms=end_ms,
                initial_equity=initial_equity,
                margin_pct=margin_pct,
                leverage=leverage,
                friction_rate=friction_rate,
                circuit_breaker_floor=circuit_breaker_floor,
                min_notional=min_notional,
                max_notional=max_notional
            )
            metrics = calculate_metrics(trades, end_bal, cb_tripped, initial_equity=initial_equity)
            results[tf].append({
                'preset': preset,
                'metrics': metrics,
                'trades': trades
            })

    return results


def format_optimization_table(results_for_tf):
    lines = []
    lines.append("| Exit Strategy | Category | Trades | Win Rate | Net Profit | Total ROI | Max DD % | Profit Factor | Expectancy |")
    lines.append("|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")

    sorted_res = sorted(results_for_tf, key=lambda x: x['metrics']['net_profit'], reverse=True)

    for item in sorted_res:
        name = item['preset']['name']
        cat = item['preset'].get('category', '')
        m = item['metrics']
        t_count = m['total_trades']
        wr = f"{m['win_rate']:.1f}%"
        np_str = f"${m['net_profit']:+.2f}"
        roi_str = f"{m['roi_pct']:+.1f}%"
        dd_str = f"{m['max_drawdown_pct']:.1f}%"
        pf_str = f"{m['profit_factor']:.2f}" if m['profit_factor'] < 99 else "∞"
        exp_str = f"${m['expectancy']:+.2f}"

        lines.append(f"| **{name}** | {cat} | {t_count} | {wr} | {np_str} | {roi_str} | {dd_str} | {pf_str} | {exp_str} |")

    return "\n".join(lines), sorted_res[0] if sorted_res else None


# ============================================================================
#  7. CLI ENTRY POINT & RUNNER
# ============================================================================
def normalize_symbol(sym):
    s = sym.strip().upper()
    if s.endswith(':USDT'):
        return s
    if '/' in s:
        base = s.split('/', 1)[0]
        return f"{base}/USDT:USDT"
    if s.endswith('USDT'):
        base = s[:-4]
        return f"{base}/USDT:USDT"
    return f"{s}/USDT:USDT"


def parse_duration_days(duration_str, default=14):
    if not duration_str:
        return default
    s = str(duration_str).strip().lower()
    try:
        return max(1, int(s))
    except ValueError:
        pass
    if s.endswith('d') or s.endswith('days'):
        return max(1, int(float(s.rstrip('days').strip())))
    elif s.endswith('w') or s.endswith('weeks'):
        return max(1, int(float(s.rstrip('weeks').strip()) * 7))
    elif s.endswith('h') or s.endswith('hours'):
        return max(1, int(math.ceil(float(s.rstrip('hours').strip()) / 24.0)))
    return default


def main():
    parser = argparse.ArgumentParser(
        description="Bidirectional EMA 4/13/50 Top-Gainer Backtester & TP/SL Optimizer",
        formatter_class=argparse.RawTextHelpFormatter
    )

    # Date and Duration Arguments
    parser.add_argument('--start_date', '-d', type=str, default='2026-08-01',
                        help='Backtest start date (YYYY-MM-DD, e.g. 2026-08-01). Default: 2026-08-01')
    parser.add_argument('--end_date', '-e', type=str, default=None,
                        help='Backtest end date (YYYY-MM-DD). If omitted, derived from duration.')
    parser.add_argument('--duration', type=str, default='14d',
                        help='Duration (e.g. 7d, 14d, 30d, 48h). Default: 14d')

    # Symbols and Timeframe Arguments
    parser.add_argument('--symbols', '-s', type=str, default=None,
                        help='Specific crypto symbol(s) (e.g. ACE,AKE,BTC or comma-separated list). Default: Scans daily top gainers')
    parser.add_argument('--timeframe', '-t', type=str, default='all',
                        help='Timeframe to test: 1m, 5m, 15m, or all (default: all)')
    parser.add_argument('--all_timeframes', action='store_true', default=False,
                        help='Explicitly evaluate all three timeframes (1m, 5m, 15m)')

    # Financial & Risk Arguments
    parser.add_argument('--initial_balance', type=float, default=10.0,
                        help='Initial capital in USD (default: $10.00)')
    parser.add_argument('--margin_pct', type=float, default=0.10,
                        help='Margin per trade as fraction of balance (default: 0.10 = 10%)')
    parser.add_argument('--leverage', type=float, default=10.0,
                        help='Isolated leverage multiplier (default: 10.0 = 10x)')
    parser.add_argument('--friction', type=float, default=0.0013,
                        help='Round-trip fee + slippage rate (default: 0.0013 = 0.13%)')
    parser.add_argument('--circuit_breaker', type=float, default=2.0,
                        help='Circuit breaker kill-switch floor (default: $2.00)')
    parser.add_argument('--min_notional', type=float, default=5.0,
                        help='Exchange minimum order notional in USD (default: $5.00)')
    parser.add_argument('--max_notional', type=float, default=500.0,
                        help='Maximum order notional cap in USD (default: $500.00, gives $50.00 max margin @ 10x)')
    parser.add_argument('--direction', type=str, default='long_only', choices=['long_only', 'both', 'short_only'],
                        help='Trading direction: long_only (recommended for top gainers), both, or short_only (default: long_only)')
    parser.add_argument('--no_filter_weak', action='store_true', default=False,
                        help='Disable weak entry filters (climax RSI > 75, falling EMA 50, rejection wicks)')
    parser.add_argument('--min_turnover', type=float, default=3_000_000.0,
                        help='Minimum 24h turnover for top-gainer scanner (default: $3,000,000 USDT)')

    # Optimization and Reporting Arguments
    parser.add_argument('--optimize', action='store_true', default=True,
                        help='Run optimization grid search across all exit TP/SL strategies (default: True)')
    parser.add_argument('--export_csv', action='store_true', default=True,
                        help='Export trade logs and summary to CSV in csv_dir (default: True)')
    parser.add_argument('--csv_dir', type=str, default='backtest_results',
                        help='Directory to save exported results (default: backtest_results)')
    parser.add_argument('--proxy', type=str, default=os.getenv('BYBIT_PROXY') or os.getenv('HTTPS_PROXY'),
                        help='Optional HTTP/HTTPS proxy URL')

    args = parser.parse_args()

    # Parse Dates
    dt_start = datetime.strptime(args.start_date, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    start_date_str = dt_start.strftime('%Y-%m-%d')
    if args.end_date:
        dt_end = datetime.strptime(args.end_date, '%Y-%m-%d').replace(tzinfo=timezone.utc)
        duration_days = max(1, int(math.ceil((dt_end - dt_start).total_seconds() / 86400.0)))
        end_date_str = dt_end.strftime('%Y-%m-%d')
    else:
        duration_days = parse_duration_days(args.duration, default=14)
        dt_end = dt_start + timedelta(days=duration_days)
        end_date_str = dt_end.strftime('%Y-%m-%d')

    start_ms = int(dt_start.timestamp() * 1000)
    end_ms = int(dt_end.timestamp() * 1000)

    # Determine Timeframes to evaluate
    if args.all_timeframes or args.timeframe.lower() == 'all':
        timeframes = ['1m', '5m', '15m']
    else:
        timeframes = [t.strip() for t in args.timeframe.split(',') if t.strip()]

    min_margin_req = args.min_notional / args.leverage if args.leverage > 0 else args.min_notional
    max_margin_req = args.max_notional / args.leverage if (args.max_notional and args.leverage > 0) else None
    max_guard_str = f" | Max: ${args.max_notional:.2f} Notional (${max_margin_req:.2f} Margin @ {args.leverage:.0f}x)" if args.max_notional else ""
    filter_status = "Enabled (Smart Climax: RSI<=75 or Vol>2x SMA + Macro Slope + Candle Body Rule)" if not args.no_filter_weak else "Disabled (Raw Crossovers)"
    print("=" * 80)
    print("📈 BIDIRECTIONAL EMA 4/13/50 TOP-GAINER STRATEGY BACKTESTER & OPTIMIZER")
    print("=" * 80)
    print(f"🗓️  Date Range       : {start_date_str} to {end_date_str} ({duration_days} Days)")
    print(f"⏱️  Timeframe(s)     : {', '.join(timeframes)}")
    print(f"💰  Initial Capital  : ${args.initial_balance:.2f} USDT")
    print(f"⚡  Leverage & Sizing: {args.leverage:.0f}x Isolated Leverage | Compounding {args.margin_pct * 100:.0f}% Equity Margin")
    print(f"🛡️  Guardrails      : Min: ${args.min_notional:.2f} Notional (${min_margin_req:.2f} Margin @ {args.leverage:.0f}x){max_guard_str} | Floor: ${args.circuit_breaker:.2f}")
    print(f"🎯  Entry Filter    : {args.direction.upper()} | Weak Entry Filter: {filter_status}")
    print(f"📉  Trading Friction : {args.friction * 100:.2f}% Round-Trip Fee & Slippage")
    print("=" * 80)

    # 1. Build Top-Gainer Calendar or Target Symbols
    calendar = {}
    if args.symbols:
        target_symbols = [normalize_symbol(s) for s in args.symbols.split(',') if s.strip()]
        for d in range(duration_days):
            d_str = (dt_start + timedelta(days=d)).strftime('%Y-%m-%d')
            calendar[d_str] = target_symbols[d % len(target_symbols)]
        print(f"🎯 Target Pair(s) Assigned: {', '.join(target_symbols)}")
    else:
        print(f"🔍 Scanning Top Gainers for {duration_days} days (Turnover Floor: ${args.min_turnover:,.0f} USDT)...")
        calendar = scan_daily_top_gainers_calendar(
            start_date_str,
            days=duration_days,
            min_turnover=args.min_turnover,
            proxy_url=args.proxy
        )
        unique_symbols = list(dict.fromkeys(calendar.values()))
        print(f"🏆 Top Gainers Active ({len(unique_symbols)} assets): {', '.join(unique_symbols[:5])}...")
        for d_str, sym in list(calendar.items())[:7]:
            print(f"   • {d_str}: {sym}")
        if len(calendar) > 7:
            print(f"   • ... and {len(calendar) - 7} more days")

    unique_symbols = list(dict.fromkeys(calendar.values()))

    # 2. Fetch and Precompute Indicators across Timeframes and Symbols
    dfs_by_tf_and_sym = {}
    for tf in timeframes:
        dfs_by_tf_and_sym[tf] = {}
        print(f"\n📥 Loading and Precomputing Indicators for Timeframe [{tf}]...")
        for sym in unique_symbols:
            raw_df = fetch_ohlcv(sym, start_date_str, days=duration_days, timeframe=tf, proxy_url=args.proxy)
            if len(raw_df) > 0:
                ind_df = compute_indicators(raw_df, direction=args.direction, filter_weak=(not args.no_filter_weak))
                dfs_by_tf_and_sym[tf][sym] = ind_df
                test_candles = ind_df[(ind_df['timestamp'] >= start_ms) & (ind_df['timestamp'] <= end_ms)]
                print(f"   ✓ {sym}: {len(test_candles)} active test candles (Signals: Longs={test_candles['long_signal'].sum()}, Shorts={test_candles['short_signal'].sum()})")
            else:
                print(f"   ⚠️ Could not load data for {sym} on {tf}")

    # 3. Run Optimization Across All Exit Strategies
    print(f"\n⚙️  Running Comprehensive TP/SL Optimization Matrix Across {len(timeframes)} Timeframe(s)...")
    t0 = time.time()
    opt_results = run_optimization(
        dfs_by_timeframe_and_symbol=dfs_by_tf_and_sym,
        calendar=calendar,
        start_ms=start_ms,
        end_ms=end_ms,
        initial_equity=args.initial_balance,
        margin_pct=args.margin_pct,
        leverage=args.leverage,
        friction_rate=args.friction,
        circuit_breaker_floor=args.circuit_breaker,
        min_notional=args.min_notional,
        max_notional=args.max_notional
    )
    elapsed = time.time() - t0
    print(f"✅ Optimization complete in {elapsed:.2f} seconds!\n")

    # 4. Display Results & Find Champions
    champions = {}
    summary_rows = []

    for tf in timeframes:
        print("=" * 105)
        print(f"📊 OPTIMIZATION RESULTS FOR TIMEFRAME: [{tf.upper()}] ({duration_days} Days: {start_date_str} to {end_date_str})")
        print("=" * 105)
        md_table, best_item = format_optimization_table(opt_results[tf])
        print(md_table)
        print()

        if best_item:
            bm = best_item['metrics']
            bp = best_item['preset']
            champions[tf] = best_item
            print(f"🏆 Best Strategy for [{tf}]: {bp['name']} ({bp.get('category', '')})")
            print(f"   Ending Equity: ${bm['ending_equity']:.2f} | Net Profit: ${bm['net_profit']:+.2f} ({bm['roi_pct']:+.1f}%) | Win Rate: {bm['win_rate']:.1f}% | Trades: {bm['total_trades']} | Max DD: {bm['max_drawdown_pct']:.1f}%")
            print("-" * 105)

        for res in opt_results[tf]:
            m = res['metrics']
            p = res['preset']
            summary_rows.append({
                'timeframe': tf,
                'exit_strategy': p['name'],
                'category': p.get('category', ''),
                'total_trades': m['total_trades'],
                'win_rate_pct': m['win_rate'],
                'ending_equity_usd': m['ending_equity'],
                'net_profit_usd': m['net_profit'],
                'total_roi_pct': m['roi_pct'],
                'max_drawdown_pct': m['max_drawdown_pct'],
                'profit_factor': m['profit_factor'],
                'expectancy_usd': m['expectancy']
            })

    # Overall Best Across All Timeframes
    overall_best = max(summary_rows, key=lambda x: x['net_profit_usd']) if summary_rows else None

    print("\n" + "=" * 105)
    print("🌟 GRAND CHAMPION SUMMARY: OPTIMAL STRATEGY PER TIMEFRAME")
    print("=" * 105)
    for tf, champ in champions.items():
        cm = champ['metrics']
        cp = champ['preset']
        print(f"• [{tf.upper():3s}] Optimal TP/SL: {cp['name']:<28s} | ROI: {cm['roi_pct']:+7.1f}% | Net Profit: ${cm['net_profit']:+6.2f} | Win Rate: {cm['win_rate']:4.1f}% | Max DD: {cm['max_drawdown_pct']:4.1f}%")

    if overall_best:
        print("\n🏆 OVERALL CHAMPION CONFIGURATION:")
        print(f"   Timeframe     : {overall_best['timeframe']}")
        print(f"   Exit Setup    : {overall_best['exit_strategy']} ({overall_best['category']})")
        print(f"   Ending Balance: ${overall_best['ending_equity_usd']:.2f} (from ${args.initial_balance:.2f})")
        print(f"   Net Return    : {overall_best['total_roi_pct']:+.2f}% (${overall_best['net_profit_usd']:+.2f})")
        print(f"   Win Rate      : {overall_best['win_rate_pct']:.1f}% over {overall_best['total_trades']} trades")
        print(f"   Profit Factor : {overall_best['profit_factor']:.2f}")
        print("=" * 105)

    # 5. Export to CSV
    if args.export_csv and summary_rows:
        os.makedirs(args.csv_dir, exist_ok=True)
        csv_path = os.path.join(args.csv_dir, f"ema_top_gainer_optimization_{start_date_str}_{duration_days}d.csv")
        pd.DataFrame(summary_rows).to_csv(csv_path, index=False)
        print(f"\n💾 Full optimization matrix exported to: {csv_path}")

        for tf, champ in champions.items():
            trade_logs = champ['trades']
            if trade_logs:
                trade_csv = os.path.join(args.csv_dir, f"trades_best_{tf}_{start_date_str}.csv")
                pd.DataFrame(trade_logs).to_csv(trade_csv, index=False)
                print(f"💾 Trade log for best [{tf}] saved to: {trade_csv}")


if __name__ == '__main__':
    main()
